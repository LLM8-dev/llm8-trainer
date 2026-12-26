// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! Vision device gate (`design/llm8-vision-design.md` §8): a GPU step with
//! an image prefix must match the CPU model at identical weights.
//!
//! Compares loss, `g_w_img`, `g_wte` and a layer gradient. Skips cleanly when
//! no CUDA device is present.

use trainer::device_model::DeviceModel;
use trainer::model::{Config, Model};
use trainer::tensor::Mat;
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

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    let den: f32 = a.iter().map(|x| x.abs()).fold(0.0, f32::max).max(1e-9);
    num / den
}

#[test]
fn gpu_vision_step_matches_cpu() {
    let sp = spec();
    let cfg = Config {
        vocab: 258,
        dim: 16,
        heads: 2,
        layers: 2,
        max_seq: 8,
        ffn_mult: 2,
    };
    let mut cpu = Model::new_with_vision(&cfg, sp);
    let mut s = 98765u64;
    let mut nxt = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    };
    for v in cpu.wte.data.iter_mut() {
        *v = nxt() * 0.3;
    }
    for lp in cpu.params.iter_mut() {
        for t in [
            &mut lp.w_qkv.data,
            &mut lp.w_o.data,
            &mut lp.w1.data,
            &mut lp.w3.data,
            &mut lp.w2.data,
        ] {
            for v in t.iter_mut() {
                *v = nxt() * 0.3;
            }
        }
    }
    if let Some(vh) = cpu.vision.as_mut() {
        for v in vh.w_img.data.iter_mut() {
            *v = nxt() * 0.3;
        }
    }

    let mut gpu = match DeviceModel::from_cpu(&cpu) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    eprintln!("device: {}", gpu.dev.name());

    let img_id = cfg.vocab - 2;
    let pad_id = cfg.vocab - 1;
    let samples = vec![
        VisionSample {
            caption: "ab".into(),
            pixels: (0..sp.pixels())
                .map(|i| ((i * 5) % 17) as f32 / 8.0 - 1.0)
                .collect(),
        },
        VisionSample {
            caption: "cd".into(),
            pixels: (0..sp.pixels())
                .map(|i| ((i * 3) % 11) as f32 / 5.0 - 1.0)
                .collect(),
        },
    ];
    let batch = make_batch(&sp, &tok(), &samples, img_id, pad_id, cfg.max_seq).unwrap();
    let n_img = sp.n_img();

    cpu.zero_grads();
    let cpu_loss = cpu.forward_backward_vision(&batch.ids, &batch.targets, &batch.patches, n_img);
    let cpu_g_wte = cpu.g_wte.data.clone();
    let cpu_g_qkv = cpu.layer_grads[0].w_qkv.data.clone();
    let cpu_g_w_img = cpu.vision.as_ref().unwrap().g_w_img.data.clone();

    let gpu_loss = gpu
        .forward_backward_vision(&batch.ids, &batch.targets, &batch.patches)
        .expect("gpu vision step");
    eprintln!("loss: cpu {cpu_loss:.6}  gpu {gpu_loss:.6}");
    let loss_rel = (cpu_loss - gpu_loss).abs() / cpu_loss.abs().max(1e-8);
    assert!(
        loss_rel < 1e-4,
        "loss mismatch: cpu {cpu_loss} gpu {gpu_loss} rel {loss_rel}"
    );

    let gpu_g_wte = gpu.g_wte.to_vec(&gpu.dev).unwrap();
    let gpu_g_qkv = gpu.layers[0].g_qkv.to_vec(&gpu.dev).unwrap();
    let gpu_g_w_img = gpu
        .vision
        .as_ref()
        .unwrap()
        .g_w_img
        .to_vec(&gpu.dev)
        .unwrap();

    let r_wte = rel(&cpu_g_wte, &gpu_g_wte);
    let r_qkv = rel(&cpu_g_qkv, &gpu_g_qkv);
    let r_w_img = rel(&cpu_g_w_img, &gpu_g_w_img);
    eprintln!("rel: g_wte {r_wte:.2e}  g_qkv {r_qkv:.2e}  g_w_img {r_w_img:.2e}");
    assert!(r_wte < 1e-3, "g_wte rel {r_wte}");
    assert!(r_qkv < 1e-3, "g_qkv rel {r_qkv}");
    assert!(r_w_img < 1e-3, "g_w_img rel {r_w_img}");

    // Prefix rows really changed the step: dropping the patches must move the loss.
    let flat = Mat {
        rows: batch.patches.rows,
        cols: batch.patches.cols,
        data: vec![0.0; batch.patches.data.len()],
    };
    cpu.zero_grads();
    let zero_loss = cpu.forward_backward_vision(&batch.ids, &batch.targets, &flat, n_img);
    assert!(
        (cpu_loss - zero_loss).abs() > 1e-6,
        "patch data did not reach the loss: {cpu_loss} vs {zero_loss}"
    );
}

#[test]
fn gpu_vision_pixels_step_matches_cpu() {
    // VIS V-6: the device patchify path must produce the same step as the
    // host patchify path at identical weights.
    let sp = spec();
    let cfg = Config {
        vocab: 258,
        dim: 16,
        heads: 2,
        layers: 2,
        max_seq: 8,
        ffn_mult: 2,
    };
    let mut cpu_model = Model::new_with_vision(&cfg, sp);
    let mut s = 4242u64;
    let mut nxt = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    };
    for v in cpu_model.wte.data.iter_mut() {
        *v = nxt() * 0.3;
    }
    for lp in cpu_model.params.iter_mut() {
        for t in [
            &mut lp.w_qkv.data,
            &mut lp.w_o.data,
            &mut lp.w1.data,
            &mut lp.w3.data,
            &mut lp.w2.data,
        ] {
            for v in t.iter_mut() {
                *v = nxt() * 0.3;
            }
        }
    }
    if let Some(vh) = cpu_model.vision.as_mut() {
        for v in vh.w_img.data.iter_mut() {
            *v = nxt() * 0.3;
        }
    }
    let mut gpu = match DeviceModel::from_cpu(&cpu_model) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };

    let img_id = cfg.vocab - 2;
    let pad_id = cfg.vocab - 1;
    let samples = vec![VisionSample {
        caption: "ab".into(),
        pixels: (0..sp.pixels())
            .map(|i| ((i * 7) % 19) as f32 / 9.0 - 1.0)
            .collect(),
    }];
    let batch = make_batch(&sp, &tok(), &samples, img_id, pad_id, cfg.max_seq).unwrap();
    let n_img = sp.n_img();

    cpu_model.zero_grads();
    let cpu_loss =
        cpu_model.forward_backward_vision(&batch.ids, &batch.targets, &batch.patches, n_img);
    let gpu_loss = gpu
        .forward_backward_vision_pixels(&batch.ids, &batch.targets, &batch.pixels)
        .expect("gpu vision pixel step");
    let rel_loss = (cpu_loss - gpu_loss).abs() / cpu_loss.abs().max(1e-8);
    eprintln!("pixel-path loss: cpu {cpu_loss:.6} gpu {gpu_loss:.6} rel {rel_loss:.2e}");
    assert!(rel_loss < 1e-4, "pixel-path loss mismatch: {rel_loss}");

    let cpu_w = cpu_model.vision.as_ref().unwrap().g_w_img.data.clone();
    let gpu_w = gpu
        .vision
        .as_ref()
        .unwrap()
        .g_w_img
        .to_vec(&gpu.dev)
        .unwrap();
    let rw = rel(&cpu_w, &gpu_w);
    eprintln!("pixel-path g_w_img rel {rw:.2e}");
    assert!(rw < 1e-3, "pixel-path g_w_img rel {rw}");
}
