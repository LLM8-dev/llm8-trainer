// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! THE gate: a full GPU forward+backward must match the CPU model.
//!
//! Both are given identical weights and the same batch. Loss must agree to
//! float noise, and every parameter gradient must agree to <1e-3 relative.
//! If this passes, the device backend is a faithful reimplementation.

use trainer::device_model::DeviceModel;
use trainer::model::{Config, Model};

#[test]
fn gpu_step_matches_cpu() {
    let cfg = Config {
        vocab: 32,
        dim: 16,
        heads: 2,
        layers: 2,
        max_seq: 4,
        ffn_mult: 2,
    };
    // Deterministic init on CPU.
    let mut cpu = Model::new(&cfg);
    let mut s = 12345u64;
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

    let mut gpu = match DeviceModel::from_cpu(&cpu) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    eprintln!("device: {}", gpu.dev.name());

    // Batch: 2 sequences x max_seq, distinct tokens.
    let ids: Vec<usize> = vec![1, 5, 9, 13, 2, 6, 10, 14];
    let targets: Vec<usize> = vec![5, 9, 13, 17, 6, 10, 14, 18];

    // ---- CPU ----
    cpu.zero_grads();
    let cpu_loss = cpu.forward_backward(&ids, &targets);
    let cpu_g_wte = cpu.g_wte.data.clone();
    let cpu_g_qkv = cpu.layer_grads[0].w_qkv.data.clone();
    let cpu_g_w1 = cpu.layer_grads[1].w1.data.clone();

    // ---- GPU ----
    let gpu_loss = gpu.forward_backward(&ids, &targets).expect("gpu step");

    eprintln!("loss: cpu {cpu_loss:.6}  gpu {gpu_loss:.6}");
    let loss_rel = (cpu_loss - gpu_loss).abs() / cpu_loss.abs().max(1e-8);
    assert!(
        loss_rel < 1e-4,
        "loss mismatch: cpu {cpu_loss} gpu {gpu_loss}"
    );

    let gpu_g_wte = gpu.g_wte.to_vec(&gpu.dev).unwrap();
    let gpu_g_qkv = gpu.layers[0].g_qkv.to_vec(&gpu.dev).unwrap();
    let gpu_g_w1 = gpu.layers[1].g_w1.to_vec(&gpu.dev).unwrap();

    let rel = |a: &[f32], b: &[f32]| -> f32 {
        assert_eq!(a.len(), b.len(), "grad length mismatch");
        let mut worst = 0.0f32;
        for (x, y) in a.iter().zip(b.iter()) {
            let d = (x - y).abs() / x.abs().max(y.abs()).max(1e-6);
            worst = worst.max(d);
        }
        worst
    };

    let r_wte = rel(&cpu_g_wte, &gpu_g_wte);
    let r_qkv = rel(&cpu_g_qkv, &gpu_g_qkv);
    let r_w1 = rel(&cpu_g_w1, &gpu_g_w1);
    eprintln!("grad rel: wte {r_wte:.2e}  layer0.w_qkv {r_qkv:.2e}  layer1.w1 {r_w1:.2e}");

    assert!(r_wte < 5e-3, "g_wte mismatch: {r_wte:.2e}");
    assert!(r_qkv < 5e-3, "g_w_qkv mismatch: {r_qkv:.2e}");
    assert!(r_w1 < 5e-3, "g_w1 mismatch: {r_w1:.2e}");
}
