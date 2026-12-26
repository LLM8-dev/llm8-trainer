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
    if max_seq < n_img + 2 {
        return Err(format!(
            "max_seq {max_seq} too small for {n_img} image rows plus a caption"
        ));
    }
    let mut patch_data = Vec::with_capacity(samples.len() * n_img * pd);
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
        let cap = tok.encode(&s.caption);
        if cap.is_empty() {
            return Err("batch: empty caption".into());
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
        for (i, &c) in cap.iter().enumerate() {
            ids.push(c);
            if i + 1 < cap.len() {
                targets.push(cap[i + 1]);
                count += 1;
            } else {
                targets.push(IGNORE_TARGET);
            }
        }
        for _ in (n_img + cap.len())..max_seq {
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
        ids,
        targets,
        count,
    })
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
        // rows 0..4 image, 4..6 caption, 6..8 padding
        for r in 0..4 {
            assert_eq!(b.targets[r], IGNORE_TARGET);
        }
        assert_eq!(b.count, 1);
        assert_eq!(b.idx_caption_check(4), (b'a' as usize, b'b' as usize));
    }

    impl ImageBatch {
        fn idx_caption_check(&self, row: usize) -> (usize, usize) {
            (self.ids[row], self.targets[row])
        }
    }
}
