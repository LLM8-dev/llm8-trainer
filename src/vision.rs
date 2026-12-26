// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! Vision prefix front end (`design/llm8-vision-design.md` §4, §5.1).
//!
//! An image is split into `patch x patch` tiles, each flattened to a
//! `patch_dim` vector and linearly projected to `dim` by the vision head.
//! The projected rows become the prefix of the token sequence; the caption
//! follows as ordinary token ids. All pixel work runs on the host.

use std::fs;
use std::path::Path;

use crate::tensor::Mat;
use crate::tokenizer::Tokenizer;

/// Model target id marking an ignored row (no loss, no gradient).
/// Kept out of the vocabulary; the device path sends `-1` for these rows.
pub const IGNORE_TARGET: usize = usize::MAX;

/// Beginning-of-sequence id: the separator between the image prefix and the
/// caption (`design/llm8-vision-design.md` §4.2). Id 0 is the text path's BOS.
pub const BOS_ID: usize = 0;

/// Dataset file magic (`vision.dat`, VIS §4.4).
const MAGIC: &[u8; 8] = b"LLM8VIS1";

/// Image geometry and patch size for the prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionSpec {
    pub img_h: usize,
    pub img_w: usize,
    pub img_c: usize,
    pub patch: usize,
}

impl VisionSpec {
    /// Check that the geometry tiles the image exactly.
    pub fn validate(&self) -> Result<(), String> {
        if self.img_h == 0 || self.img_w == 0 || self.img_c == 0 || self.patch == 0 {
            return Err("vision spec: dimensions and patch must be nonzero".into());
        }
        if self.img_h % self.patch != 0 || self.img_w % self.patch != 0 {
            return Err(format!(
                "vision spec: {}x{} is not divisible by patch {}",
                self.img_h, self.img_w, self.patch
            ));
        }
        Ok(())
    }

    /// Number of prefix rows per image.
    pub fn n_img(&self) -> usize {
        (self.img_h / self.patch) * (self.img_w / self.patch)
    }

    /// Flattened patch length: one row of the vision projection.
    pub fn patch_dim(&self) -> usize {
        self.patch * self.patch * self.img_c
    }

    /// Raw pixel count per image (row-major, `img_h * img_w * img_c`).
    pub fn pixels(&self) -> usize {
        self.img_h * self.img_w * self.img_c
    }
}

/// Split one image into patch rows: `[n_img, patch_dim]`.
///
/// Patch order is `py` ascending then `px` ascending (left-to-right,
/// top-to-bottom); inside a patch the order is `(dy, dx, ch)` (VIS §5.1).
pub fn patchify(spec: &VisionSpec, img: &[f32]) -> Mat {
    let mut out = Vec::with_capacity(spec.n_img() * spec.patch_dim());
    patchify_into(spec, img, &mut out);
    Mat {
        rows: spec.n_img(),
        cols: spec.patch_dim(),
        data: out,
    }
}

/// Append the patch rows of one image to `out`.
pub fn patchify_into(spec: &VisionSpec, img: &[f32], out: &mut Vec<f32>) {
    debug_assert_eq!(img.len(), spec.pixels(), "patchify: pixel count");
    let gh = spec.img_h / spec.patch;
    let gw = spec.img_w / spec.patch;
    for py in 0..gh {
        for px in 0..gw {
            for dy in 0..spec.patch {
                for dx in 0..spec.patch {
                    let iy = py * spec.patch + dy;
                    let ix = px * spec.patch + dx;
                    for ch in 0..spec.img_c {
                        out.push(img[(iy * spec.img_w + ix) * spec.img_c + ch]);
                    }
                }
            }
        }
    }
}

/// One dataset record: raw pixels plus its caption text.
#[derive(Debug, Clone)]
pub struct VisionSample {
    pub caption: String,
    pub pixels: Vec<f32>,
}

/// Write `vision.dat`: length-delimited records, pixels as little-endian f32
/// (VIS §4.4). Binary pixels never pass through the UTF-8 text path.
pub fn write_dataset(
    path: &Path,
    spec: &VisionSpec,
    samples: &[VisionSample],
) -> Result<(), String> {
    spec.validate()?;
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    for s in samples {
        if s.pixels.len() != spec.pixels() {
            return Err(format!(
                "vision dataset: pixel count {} != {}",
                s.pixels.len(),
                spec.pixels()
            ));
        }
        buf.extend_from_slice(&(spec.img_h as u32).to_le_bytes());
        buf.extend_from_slice(&(spec.img_w as u32).to_le_bytes());
        buf.extend_from_slice(&(spec.img_c as u32).to_le_bytes());
        buf.extend_from_slice(&(spec.patch as u32).to_le_bytes());
        let cb = s.caption.as_bytes();
        buf.extend_from_slice(&(cb.len() as u32).to_le_bytes());
        buf.extend_from_slice(cb);
        for &p in &s.pixels {
            buf.extend_from_slice(&p.to_le_bytes());
        }
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    fs::write(path, buf).map_err(|e| format!("write {}: {e}", path.display()))
}

/// Read `vision.dat`; every record must share one geometry.
pub fn read_dataset(path: &Path) -> Result<(VisionSpec, Vec<VisionSample>), String> {
    let buf = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if buf.len() < 12 || &buf[..8] != MAGIC {
        return Err(format!("{}: bad magic (expected LLM8VIS1)", path.display()));
    }
    let mut off = 8usize;
    let rd_u32 = |off: &mut usize| -> Result<u32, String> {
        if *off + 4 > buf.len() {
            return Err("vision dataset: truncated header".into());
        }
        let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
        *off += 4;
        Ok(v)
    };
    let n = rd_u32(&mut off)? as usize;
    let mut spec: Option<VisionSpec> = None;
    let mut samples = Vec::with_capacity(n);
    for _ in 0..n {
        let rec = VisionSpec {
            img_h: rd_u32(&mut off)? as usize,
            img_w: rd_u32(&mut off)? as usize,
            img_c: rd_u32(&mut off)? as usize,
            patch: rd_u32(&mut off)? as usize,
        };
        rec.validate()?;
        match spec {
            None => spec = Some(rec),
            Some(s) if s != rec => {
                return Err("vision dataset: records disagree on geometry".into());
            }
            Some(_) => {}
        }
        let clen = rd_u32(&mut off)? as usize;
        if off + clen > buf.len() {
            return Err("vision dataset: truncated caption".into());
        }
        let caption = String::from_utf8_lossy(&buf[off..off + clen]).into_owned();
        off += clen;
        let npix = rec.pixels();
        if off + npix * 4 > buf.len() {
            return Err("vision dataset: truncated pixels".into());
        }
        let mut pixels = Vec::with_capacity(npix);
        for _ in 0..npix {
            pixels.push(f32::from_le_bytes(buf[off..off + 4].try_into().unwrap()));
            off += 4;
        }
        samples.push(VisionSample { caption, pixels });
    }
    let spec = spec.ok_or_else(|| "vision dataset: no records".to_string())?;
    Ok((spec, samples))
}

/// One training batch: prefix patches plus padded token rows.
#[derive(Debug, Clone)]
pub struct ImageBatch {
    /// Patch rows for every sample: `[batch * n_img, patch_dim]`.
    pub patches: Mat,
    /// Raw pixels for every sample: `[batch * img_h * img_w * img_c]`,
    /// concatenated in sample order (VIS V-6 device patchify input).
    pub pixels: Vec<f32>,
    /// Token ids per row: `[batch * max_seq]` (image rows carry `img_id`).
    pub ids: Vec<usize>,
    /// Targets per row; `IGNORE_TARGET` for image and padding rows.
    pub targets: Vec<usize>,
    /// Number of counted (non-ignored) target rows.
    pub count: usize,
}

/// Pack samples into one batch (VIS §4.2): image rows first, caption next,
/// padding last. The last caption token has no next token and is ignored.
pub fn make_batch(
    spec: &VisionSpec,
    tok: &Tokenizer,
    samples: &[VisionSample],
    img_id: usize,
    pad_id: usize,
    max_seq: usize,
) -> Result<ImageBatch, String> {
    spec.validate()?;
    let n_img = spec.n_img();
    let pd = spec.patch_dim();
    if max_seq < n_img + 3 {
        return Err(format!(
            "max_seq {max_seq} too small for {n_img} image rows, a BOS row and a caption"
        ));
    }
    let mut patch_data = Vec::with_capacity(samples.len() * n_img * pd);
    let mut pixel_data = Vec::with_capacity(samples.len() * spec.pixels());
    let mut ids = Vec::with_capacity(samples.len() * max_seq);
    let mut targets = Vec::with_capacity(samples.len() * max_seq);
    let mut count = 0usize;
    for s in samples {
        if s.pixels.len() != spec.pixels() {
            return Err(format!(
                "batch: pixel count {} != {}",
                s.pixels.len(),
                spec.pixels()
            ));
        }
        patchify_into(spec, &s.pixels, &mut patch_data);
        pixel_data.extend_from_slice(&s.pixels);
        let cap = tok.encode(&s.caption);
        if cap.len() < 2 {
            return Err(format!(
                "batch: caption {:?} encodes to {} token(s); need at least 2 for a next-token target (lower --vocab or add caption text)",
                s.caption,
                cap.len()
            ));
        }
        if n_img + cap.len() > max_seq {
            return Err(format!(
                "batch: caption of {} tokens does not fit {} rows (n_img {n_img}, max_seq {max_seq})",
                cap.len(),
                max_seq - n_img
            ));
        }
        for _ in 0..n_img {
            ids.push(img_id);
            targets.push(IGNORE_TARGET);
        }
        // BOS separator: the caption tokens are not the first counted targets
        // otherwise, so a BOS row sits between the prefix and the caption
        // (same convention as the text path, where every document starts with
        // token 0).
        //
        // The last caption row's target is PAD so the model learns when to
        // stop; generation ends on the first PAD. Padding rows after it are
        // ignored.
        let cap_seq: Vec<usize> = std::iter::once(BOS_ID).chain(cap.iter().copied()).collect();
        let cap_rows = cap_seq.len();
        for i in 0..cap_rows {
            ids.push(cap_seq[i]);
            if i + 1 < cap_rows {
                targets.push(cap_seq[i + 1]);
            } else {
                targets.push(pad_id);
            }
            count += 1;
        }
        for _ in (n_img + cap_rows)..max_seq {
            ids.push(pad_id);
            targets.push(IGNORE_TARGET);
        }
    }
    if count == 0 {
        return Err("batch: no counted target rows".into());
    }
    Ok(ImageBatch {
        patches: Mat {
            rows: samples.len() * n_img,
            cols: pd,
            data: patch_data,
        },
        pixels: pixel_data,
        ids,
        targets,
        count,
    })
}

/// Read a PGM (P5) or PPM (P6) file with maxval 255 into normalized pixels
/// in [-1, 1] (`design/llm8-vision-design.md` §7.2).
pub fn read_pnm(path: &Path) -> Result<(usize, usize, usize, Vec<f32>), String> {
    let data = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let p5 = data.starts_with(b"P5");
    let p6 = data.starts_with(b"P6");
    if !p5 && !p6 {
        return Err(format!("{}: expected P5 or P6", path.display()));
    }
    let channels = if p5 { 1 } else { 3 };
    let mut tokens: Vec<usize> = Vec::with_capacity(3);
    let mut i = 2usize;
    while tokens.len() < 3 {
        while i < data.len() && matches!(data[i], b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        }
        if i < data.len() && data[i] == b'#' {
            while i < data.len() && data[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < data.len() && !matches!(data[i], b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        }
        let tok = std::str::from_utf8(&data[start..i])
            .map_err(|_| format!("{}: bad header token", path.display()))?;
        tokens.push(
            tok.parse::<usize>()
                .map_err(|_| format!("{}: bad header number", path.display()))?,
        );
    }
    // exactly one whitespace byte separates maxval from the binary payload
    i += 1;
    let (w, h, maxval) = (tokens[0], tokens[1], tokens[2]);
    if maxval != 255 {
        return Err(format!(
            "{}: maxval {maxval} unsupported (need 255)",
            path.display()
        ));
    }
    let need = h * w * channels;
    if data.len() < i + need {
        return Err(format!(
            "{}: truncated payload ({} < {need})",
            path.display(),
            data.len() - i
        ));
    }
    let pixels = data[i..i + need]
        .iter()
        .map(|&b| b as f32 / 127.5 - 1.0)
        .collect();
    Ok((h, w, channels, pixels))
}

/// Precompute the prefix rows for one image: `[n_img, patch_dim]`.
pub fn image_prefix(spec: &VisionSpec, pixels: &[f32]) -> Mat {
    patchify(spec, pixels)
}

/// Projected prefix embeddings: `patchify(image) @ w_img`, `[n_img, dim]`.
pub fn project_prefix(spec: &VisionSpec, w_img: &Mat, pixels: &[f32]) -> Mat {
    let patches = patchify(spec, pixels);
    Mat::matmul(&patches, w_img)
}

/// `trainer caption --model <dir> --image <file> [--tokens N] [--expect "..."]`
/// (`design/llm8-vision-design.md` §7.2).
///
/// Reads the image geometry from the checkpoint `config.txt`, computes the
/// prefix through `w_img`, and samples caption tokens with
/// `Model::logits_last_prefix` until `PAD` or the token limit.
pub fn caption(args: &[String]) {
    use crate::infer::{load_model, read_tokenizer};
    use std::path::Path as P;

    let mut model_dir = String::from("models/vision");
    let mut image_path = String::new();
    let mut from_data = String::new();
    let mut record = 0usize;
    let mut max_tokens = 24usize;
    let mut expect = String::new();
    let mut temperature = 0.05f32;
    let mut top_k = 4usize;
    let mut seed = 1234u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = args[i].clone();
            }
            "--image" => {
                i += 1;
                image_path = args[i].clone();
            }
            "--from-data" => {
                i += 1;
                from_data = args[i].clone();
            }
            "--record" => {
                i += 1;
                record = args[i].parse().unwrap();
            }
            "--tokens" => {
                i += 1;
                max_tokens = args[i].parse().unwrap();
            }
            "--expect" => {
                i += 1;
                expect = args[i].clone();
            }
            "--temperature" => {
                i += 1;
                temperature = args[i].parse().unwrap();
            }
            "--top-k" => {
                i += 1;
                top_k = args[i].parse().unwrap();
            }
            "--seed" => {
                i += 1;
                seed = args[i].parse().unwrap();
            }
            other => {
                eprintln!("caption: unknown flag {other}");
                return;
            }
        }
        i += 1;
    }

    let dir = P::new(&model_dir);
    let model = match load_model(dir) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("cannot load model from {model_dir}: {e}");
            std::process::exit(1);
        }
    };
    let tok = match read_tokenizer(dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("cannot load tokenizer from {model_dir}: {e}");
            std::process::exit(1);
        }
    };
    let Some(head) = model.vision.as_ref() else {
        eprintln!("caption: {model_dir} has no vision head (train with --vision)");
        std::process::exit(1);
    };
    let spec = head.spec;

    let pixels: Vec<f32> = if !from_data.is_empty() {
        match read_dataset(P::new(&from_data)) {
            Ok((ds_spec, samples)) => {
                if ds_spec != spec {
                    eprintln!("caption: dataset geometry {ds_spec:?} != model {spec:?}");
                    std::process::exit(1);
                }
                let Some(s) = samples.get(record) else {
                    eprintln!("caption: record {record} out of range");
                    std::process::exit(1);
                };
                if !expect.is_empty() {
                    eprintln!("dataset caption: {}", s.caption);
                } else {
                    eprintln!("dataset caption: {}", s.caption);
                }
                s.pixels.clone()
            }
            Err(e) => {
                eprintln!("caption: {e}");
                std::process::exit(1);
            }
        }
    } else if !image_path.is_empty() {
        match read_pnm(P::new(&image_path)) {
            Ok((h, w, c, px)) => {
                if (h, w, c) != (spec.img_h, spec.img_w, spec.img_c) {
                    eprintln!(
                        "caption: image {w}x{h}x{c} != model {}x{}x{}",
                        spec.img_w, spec.img_h, spec.img_c
                    );
                    std::process::exit(1);
                }
                px
            }
            Err(e) => {
                eprintln!("caption: {e}");
                std::process::exit(1);
            }
        }
    } else {
        eprintln!("caption: pass --image <file> or --from-data <vision.dat>");
        std::process::exit(1);
    };

    let prefix = project_prefix(&spec, &head.w_img, &pixels);
    // Start from the BOS separator row, exactly as training packs the caption
    // (VIS §4.2); sampling runs until PAD or the token limit.
    let pad_id = spec_vocab_pad(&model, &tok);
    let mut ctx: Vec<usize> = vec![BOS_ID];
    let mut out: Vec<usize> = Vec::new();
    let mut rng = crate::infer::XorShift::new(seed);
    for _ in 0..max_tokens {
        let logits = model.logits_last_prefix(&prefix, &ctx);
        // Never sample the image placeholder id.
        let img_id = tok.vocab_size;
        let mut logits = logits;
        if img_id < logits.len() {
            logits[img_id] = f32::NEG_INFINITY;
        }
        let next = crate::infer::sample_pub(&logits, temperature, top_k, &mut rng);
        if Some(next) == pad_id {
            break;
        }
        out.push(next);
        ctx.push(next);
    }
    let text = tok.decode(&out);
    println!("{text}");
    if !expect.is_empty() {
        let got = text.trim();
        let want = expect.trim();
        let pass = got == want;
        println!("expected: {want}");
        println!("match: {}", if pass { "PASS" } else { "FAIL" });
    }
}

/// The PAD id appended after the tokenizer vocabulary in vision training.
fn spec_vocab_pad(model: &crate::model::Model, tok: &Tokenizer) -> Option<usize> {
    let pad = tok.vocab_size + 1;
    if pad < model.cfg.vocab {
        Some(pad)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> VisionSpec {
        VisionSpec {
            img_h: 4,
            img_w: 4,
            img_c: 1,
            patch: 2,
        }
    }

    #[test]
    fn spec_derives_counts() {
        let s = spec();
        assert_eq!(s.n_img(), 4);
        assert_eq!(s.patch_dim(), 4);
        assert_eq!(s.pixels(), 16);
        assert!(s.validate().is_ok());
    }

    #[test]
    fn patchify_orders_left_to_right_top_to_bottom() {
        let s = spec();
        // 4x4 image whose pixel value is its row-major index.
        let img: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let m = patchify(&s, &img);
        assert_eq!(m.rows, 4);
        assert_eq!(m.cols, 4);
        // patch (0,0): rows 0..2, cols 0..2 -> [0,1,4,5]
        assert_eq!(m.data[0..4], [0.0, 1.0, 4.0, 5.0]);
        // patch (0,1): cols 2..4 -> [2,3,6,7]
        assert_eq!(m.data[4..8], [2.0, 3.0, 6.0, 7.0]);
        // patch (1,0): rows 2..4 -> [8,9,12,13]
        assert_eq!(m.data[8..12], [8.0, 9.0, 12.0, 13.0]);
        // patch (1,1): [10,11,14,15]
        assert_eq!(m.data[12..16], [10.0, 11.0, 14.0, 15.0]);
    }

    #[test]
    fn dataset_round_trips_binary_pixels() {
        let s = VisionSpec {
            img_h: 4,
            img_w: 4,
            img_c: 3,
            patch: 2,
        };
        let samples = vec![
            VisionSample {
                caption: "line one\nline two".into(),
                pixels: (0..s.pixels()).map(|i| (i as f32 - 24.0) / 24.0).collect(),
            },
            VisionSample {
                caption: "second".into(),
                pixels: vec![0.5; s.pixels()],
            },
        ];
        let dir = std::env::temp_dir().join(format!("llm8_vision_ds_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("vision.dat");
        write_dataset(&p, &s, &samples).unwrap();
        let (rs, back) = read_dataset(&p).unwrap();
        assert_eq!(rs, s);
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].caption, samples[0].caption);
        assert_eq!(back[0].pixels, samples[0].pixels);
        assert_eq!(back[1].pixels, samples[1].pixels);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn batch_marks_image_and_padding_ignored() {
        let s = spec();
        let tok = Tokenizer::from_parts(
            (0..256u32)
                .map(|b| char::from_u32(b).unwrap().to_string())
                .collect(),
            vec![],
        );
        let samples = vec![VisionSample {
            caption: "ab".into(),
            pixels: vec![0.0; 16],
        }];
        let img_id = tok.vocab_size;
        let pad_id = tok.vocab_size + 1;
        let b = make_batch(&s, &tok, &samples, img_id, pad_id, 8).unwrap();
        assert_eq!(b.ids.len(), 8);
        assert_eq!(b.patches.rows, 4);
        assert_eq!(b.patches.cols, 4);
        // rows 0..4 image, 4 BOS, 5 'a', 6 'b' -> PAD, 7 padding
        for r in 0..4 {
            assert_eq!(b.targets[r], IGNORE_TARGET);
        }
        assert_eq!(b.count, 3);
        assert_eq!(b.idx_caption_check(4), (BOS_ID, b'a' as usize));
        assert_eq!(b.idx_caption_check(5), (b'a' as usize, b'b' as usize));
        assert_eq!(b.idx_caption_check(6), (b'b' as usize, pad_id));
        assert_eq!(b.targets[7], IGNORE_TARGET);
    }

    impl ImageBatch {
        fn idx_caption_check(&self, row: usize) -> (usize, usize) {
            (self.ids[row], self.targets[row])
        }
    }
}
