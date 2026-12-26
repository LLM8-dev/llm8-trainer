// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! Vision loop gate (`design/llm8-vision-design.md` §8): a tiny model must
//! reduce loss on a memorizable image/caption set and reproduce the caption
//! from the pixels alone.

use trainer::model::{Config, Model};
use trainer::optimizer::AdamW;
use trainer::tokenizer::Tokenizer;
use trainer::vision::{make_batch, VisionSample, VisionSpec};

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

fn square_pixels(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| if i % 2 == 0 { 0.9 } else { -0.4 })
        .collect()
}

fn cross_pixels(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| if i % 3 == 0 { 0.9 } else { -0.4 })
        .collect()
}

#[test]
fn overfits_two_image_captions() {
    let sp = spec();
    let t = tok();
    let img_id = t.vocab_size;
    let pad_id = t.vocab_size + 1;
    let cfg = Config {
        vocab: t.vocab_size + 2,
        dim: 32,
        heads: 2,
        layers: 1,
        max_seq: 12,
        ffn_mult: 2,
    };
    let samples = vec![
        VisionSample {
            caption: "sq".into(),
            pixels: square_pixels(sp.pixels()),
        },
        VisionSample {
            caption: "cr".into(),
            pixels: cross_pixels(sp.pixels()),
        },
    ];
    let b = make_batch(&sp, &t, &samples, img_id, pad_id, cfg.max_seq).unwrap();
    let n_img = sp.n_img();

    let mut model = Model::new_with_vision(&cfg, sp);
    let mut opt = AdamW::new(3e-3, 0.0);
    let mut first = 0.0f32;
    let mut last = 0.0f32;

    for step in 0..300 {
        model.zero_grads();
        let loss = model.forward_backward_vision(&b.ids, &b.targets, &b.patches, n_img);
        if step == 0 {
            first = loss;
        }
        last = loss;
        opt.begin_step();
        opt.step_vec("wte", &mut model.wte.data, &model.g_wte.data);
        opt.step_vec("final_norm", &mut model.final_norm, &model.g_final_norm);
        for (li, (lp, lg)) in model
            .params
            .iter_mut()
            .zip(model.layer_grads.iter())
            .enumerate()
        {
            opt.step_vec(&format!("l{li}.w_qkv"), &mut lp.w_qkv.data, &lg.w_qkv.data);
            opt.step_vec(&format!("l{li}.w_o"), &mut lp.w_o.data, &lg.w_o.data);
            opt.step_vec(&format!("l{li}.norm1"), &mut lp.norm1, &lg.norm1);
            opt.step_vec(&format!("l{li}.w1"), &mut lp.w1.data, &lg.w1.data);
            opt.step_vec(&format!("l{li}.w3"), &mut lp.w3.data, &lg.w3.data);
            opt.step_vec(&format!("l{li}.w2"), &mut lp.w2.data, &lg.w2.data);
            opt.step_vec(&format!("l{li}.norm2"), &mut lp.norm2, &lg.norm2);
        }
        if let Some(v) = model.vision.as_mut() {
            opt.step_vec("w_img", &mut v.w_img.data, &v.g_w_img.data);
        }
    }
    eprintln!("loss {first:.4} -> {last:.4}");
    assert!(
        last < first * 0.2,
        "vision loss did not fall: {first} -> {last}"
    );

    // Greedy generation from the pixels alone must reproduce each caption.
    let head = model.vision.as_ref().unwrap();
    for (idx, s) in samples.iter().enumerate() {
        let prefix = trainer::vision::project_prefix(&sp, &head.w_img, &s.pixels);
        let mut ctx = vec![trainer::vision::BOS_ID];
        let mut out = Vec::new();
        let mut rng = trainer::infer::XorShift::new(7);
        for _ in 0..cfg.max_seq {
            let logits = model.logits_last_prefix(&prefix, &ctx);
            let next = trainer::infer::sample_pub(&logits, 0.02, 1, &mut rng);
            if next == pad_id {
                break;
            }
            out.push(next);
            ctx.push(next);
        }
        let got = t.decode(&out);
        eprintln!("sample {idx}: want {:?} got {:?}", s.caption, got);
        assert_eq!(got, s.caption, "greedy caption mismatch");
    }
}
