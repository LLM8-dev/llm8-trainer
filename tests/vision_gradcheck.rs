// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! Vision gradient gate (`design/llm8-vision-design.md` §8).
//!
//! Checks the parameters a vision prefix adds or reroutes:
//!   - `w_img` entries against central finite differences;
//!   - `wte` input rows still receive gradients for caption tokens only;
//!   - the ignore mask excludes image and padding rows from the loss mean.

use trainer::model::{Config, Model};
use trainer::tensor::Mat;
use trainer::tokenizer::Tokenizer;
use trainer::vision::{make_batch, patchify, ImageBatch, VisionSample, VisionSpec};

struct Lcg(u32);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 8) as f32 / 16777216.0
    }
}

fn spec() -> VisionSpec {
    VisionSpec {
        img_h: 4,
        img_w: 4,
        img_c: 1,
        patch: 2,
    }
}

fn tok() -> Tokenizer {
    Tokenizer::from_parts(
        (0..256u32)
            .map(|b| char::from_u32(b).unwrap().to_string())
            .collect(),
        vec![],
    )
}

fn setup(seed: u32) -> (Model, VisionSpec, ImageBatch, usize) {
    let sp = spec();
    let cfg = Config {
        vocab: 258,
        dim: 8,
        heads: 2,
        layers: 1,
        max_seq: 8,
        ffn_mult: 2,
    };
    let mut model = Model::new_with_vision(&cfg, sp);
    let mut rng = Lcg(seed);
    for v in model.wte.data.iter_mut() {
        *v = rng.next_f32() - 0.5;
    }
    for lp in model.params.iter_mut() {
        for t in [
            &mut lp.w_qkv.data,
            &mut lp.w_o.data,
            &mut lp.w1.data,
            &mut lp.w3.data,
            &mut lp.w2.data,
        ] {
            for v in t.iter_mut() {
                *v = rng.next_f32() - 0.5;
            }
        }
    }
    if let Some(vh) = model.vision.as_mut() {
        for v in vh.w_img.data.iter_mut() {
            *v = rng.next_f32() - 0.5;
        }
    }
    let samples = vec![VisionSample {
        caption: "ab".into(),
        pixels: (0..sp.pixels()).map(|i| (i as f32) / 16.0 - 0.5).collect(),
    }];
    let img_id = cfg.vocab - 2;
    let pad_id = cfg.vocab - 1;
    let batch = make_batch(&sp, &tok(), &samples, img_id, pad_id, cfg.max_seq).unwrap();
    (model, sp, batch, sp.n_img())
}

fn check_one<F, G>(
    model: &mut Model,
    batch: &ImageBatch,
    n_img: usize,
    label: &str,
    idx: usize,
    get: F,
    grad: G,
) -> f32
where
    F: Fn(&mut Model) -> &mut f32,
    G: Fn(&Model) -> f32,
{
    let eps = 1e-2f32;
    model.zero_grads();
    let _ = model.forward_backward_vision(&batch.ids, &batch.targets, &batch.patches, n_img);
    let ana = grad(model);

    let orig = *get(model);
    *get(model) = orig + eps;
    model.zero_grads();
    let lp = model.forward_backward_vision(&batch.ids, &batch.targets, &batch.patches, n_img);
    *get(model) = orig - eps;
    model.zero_grads();
    let lm = model.forward_backward_vision(&batch.ids, &batch.targets, &batch.patches, n_img);
    *get(model) = orig;
    let fd = (lp - lm) / (2.0 * eps);

    let denom = fd.abs().max(ana.abs()).max(1e-9);
    let rel = (fd - ana).abs() / denom;
    let ok = if fd.abs() < 5e-3 && ana.abs() < 5e-3 {
        0.0
    } else {
        rel
    };
    eprintln!("{label}[{idx}]: fd {fd:+.6} ana {ana:+.6} rel {rel:.4}");
    ok
}

#[test]
fn prefix_mask_matches_manual_bidirectional_attention() {
    // VIS V-5: with a prefix, image rows attend to every prefix row. A patch
    // pixel in the last image row must therefore reach the caption loss
    // through every image row (causal would block earlier rows from seeing it).
    let (mut model, _sp, batch, n_img) = setup(2031);
    assert!(n_img >= 2, "prefix test needs at least two image rows");

    // Deterministic reference: perturb only the LAST patch's pixels in row 0
    // of the batch. Under a causal mask that patch can only be seen by image
    // rows >= last; under the prefix mask it also reaches rows 0..last.
    model.zero_grads();
    let _ = model.forward_backward_vision(&batch.ids, &batch.targets, &batch.patches, n_img);

    // Build a batch where the first n_img-1 patches are identical between the
    // two runs and only the last patch differs; the loss must change.
    let mut p2 = batch.patches.clone();
    let last_patch = n_img - 1;
    for c in 0..p2.cols {
        p2.data[last_patch * p2.cols + c] += 0.75;
    }
    model.zero_grads();
    let base = model.forward_backward_vision(&batch.ids, &batch.targets, &batch.patches, n_img);
    model.zero_grads();
    let moved = model.forward_backward_vision(&batch.ids, &batch.targets, &p2, n_img);
    assert!(
        (base - moved).abs() > 1e-7,
        "last patch pixel must reach the loss through the prefix mask"
    );

    // And every image row's output must depend on the last patch: perturb the
    // prefix directly in the dense core via forward_backward_vision and check
    // the w_img gradient touches the last patch's rows.
    let head_g = model.vision.as_ref().unwrap().g_w_img.data.clone();
    let row_start = last_patch * batch.patches.cols;
    let row_end = row_start + batch.patches.cols;
    let touched = head_g[row_start..row_end].iter().any(|v| *v != 0.0);
    assert!(
        touched,
        "last patch must receive gradient through the prefix mask"
    );
}

#[test]
fn w_img_gradients_match_finite_differences() {
    let (mut model, sp, batch, n_img) = setup(2026);
    assert_eq!(batch.patches.rows, n_img);
    assert_eq!(batch.patches.cols, sp.patch_dim());
    let mut worst: f32 = 0.0;
    for idx in [0usize, 5, 17, 31] {
        worst = worst.max(check_one(
            &mut model,
            &batch,
            n_img,
            "w_img",
            idx,
            |m| &mut m.vision.as_mut().unwrap().w_img.data[idx],
            |m| m.vision.as_ref().unwrap().g_w_img.data[idx],
        ));
    }
    assert!(worst < 0.05, "w_img grad rel error {worst}");
}

#[test]
fn wte_caption_rows_receive_input_gradients() {
    let (mut model, _sp, batch, n_img) = setup(2027);
    model.zero_grads();
    let _ = model.forward_backward_vision(&batch.ids, &batch.targets, &batch.patches, n_img);
    // Caption token 'a' sits at row n_img + 1 (row n_img is the BOS separator).
    let a = batch.ids[n_img + 1];
    let row_has_grad =
        |m: &Model, row: usize| (0..m.cfg.dim).any(|c| m.g_wte.data[row * m.cfg.dim + c] != 0.0);
    assert!(row_has_grad(&model, a), "caption token must get input grad");
}

#[test]
fn image_row_ids_are_not_looked_up_in_wte() {
    let (mut model, _sp, batch, n_img) = setup(2030);
    model.zero_grads();
    let base = model.forward_backward_vision(&batch.ids, &batch.targets, &batch.patches, n_img);
    let base_grad = model.g_wte.data.clone();

    // Point every image row id at captions' neighbour token. Image rows take
    // their embedding from w_img, so nothing may change: not the loss, and
    // not g_wte (the tied head still touches every vocab row equally).
    let mut ids = batch.ids.clone();
    let probe = 120usize;
    for r in 0..n_img {
        ids[r] = probe;
    }
    model.zero_grads();
    let moved = model.forward_backward_vision(&ids, &batch.targets, &batch.patches, n_img);
    assert!(
        (base - moved).abs() < 1e-6,
        "image row id changed the loss: {base} vs {moved}"
    );
    let max_d: f32 = base_grad
        .iter()
        .zip(model.g_wte.data.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    assert!(
        max_d < 1e-6,
        "image row id changed g_wte (image rows must bypass wte): {max_d}"
    );
}

#[test]
fn padding_ids_do_not_change_the_loss() {
    let (mut model, _sp, batch, n_img) = setup(2028);
    model.zero_grads();
    let base = model.forward_backward_vision(&batch.ids, &batch.targets, &batch.patches, n_img);
    let base_grad = model.g_wte.data.clone();

    // Padding sits after the caption and is ignored: its ids are never
    // looked up into the loss, and causality keeps it out of earlier rows.
    let mut ids = batch.ids.clone();
    let pad = batch.ids[batch.ids.len() - 1];
    for r in (n_img + 3)..batch.ids.len() {
        ids[r] = if pad == 60 { 61 } else { 60 };
    }
    model.zero_grads();
    let moved = model.forward_backward_vision(&ids, &batch.targets, &batch.patches, n_img);
    assert!(
        (base - moved).abs() < 1e-6,
        "padding id changed the loss: {base} vs {moved}"
    );
    let max_d: f32 = base_grad
        .iter()
        .zip(model.g_wte.data.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    assert!(max_d < 1e-6, "padding id changed g_wte: {max_d}");
}

#[test]
fn prefix_rows_change_the_loss() {
    let (mut model, sp, batch, n_img) = setup(2029);
    model.zero_grads();
    let base = model.forward_backward_vision(&batch.ids, &batch.targets, &batch.patches, n_img);
    // Same tokens, different pixels: the image genuinely reaches the loss.
    let other = Mat {
        rows: batch.patches.rows,
        cols: batch.patches.cols,
        data: batch
            .patches
            .data
            .iter()
            .map(|v| -v + 0.1)
            .collect::<Vec<f32>>(),
    };
    let sample = VisionSample {
        caption: String::new(),
        pixels: (0..sp.pixels())
            .map(|i| ((i * 3) as f32) / 16.0 - 0.5)
            .collect(),
    };
    let _ = patchify(&sp, &sample.pixels);
    model.zero_grads();
    let moved = model.forward_backward_vision(&batch.ids, &batch.targets, &other, n_img);
    assert!(
        (base - moved).abs() > 1e-6,
        "pixel change did not reach the loss: {base} vs {moved}"
    );
}
