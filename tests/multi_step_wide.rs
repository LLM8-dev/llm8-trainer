// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! Multi-step regression test: state that leaks between steps is invisible to a
//! single-step comparison.
//!
//! A real bug did leak: `g_final_norm` was a persistent buffer that
//! `rmsnorm_backward` atomicAdds into, so it grew every step and validation
//! loss started oscillating upward after a few hundred updates. This test runs
//! several steps and requires the GPU loss trajectory and final weights to
//! match the CPU model.

use trainer::device_model::{DeviceModel, OptParams};
use trainer::model::{Config, Model};
use trainer::optimizer::AdamW;

#[test]
fn gpu_multi_step_matches_cpu_wide() {
    let cfg = Config {
        vocab: 64,
        dim: 48,
        heads: 6,
        layers: 3,
        max_seq: 8,
        ffn_mult: 4,
    };
    let mut cpu = Model::new(&cfg);
    let mut s = 42u64;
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
    for v in cpu.final_norm.iter_mut() {
        *v = 1.0 + nxt() * 0.05;
    }

    let mut gpu = match DeviceModel::from_cpu(&cpu) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };

    // Same fixed batch every step, so any loss divergence is a pure state leak.
    let ids: Vec<usize> = (0..32).map(|i| (i * 7 + 3) % 64).collect();
    let targets: Vec<usize> = (0..32).map(|i| (i * 7 + 4) % 64).collect();

    let mut copt = AdamW::new(3e-3, 0.01);
    let mut gopt = OptParams {
        lr: 3e-3,
        weight_decay: 0.01,
        ..Default::default()
    };

    let steps = 12;
    for i in 0..steps {
        cpu.zero_grads();
        let cl = cpu.forward_backward(&ids, &targets);
        copt.begin_step();
        copt.step_vec("wte", &mut cpu.wte.data, &cpu.g_wte.data);
        copt.step_vec("final_norm", &mut cpu.final_norm, &cpu.g_final_norm);
        for (li, (lp, lg)) in cpu
            .params
            .iter_mut()
            .zip(cpu.layer_grads.iter())
            .enumerate()
        {
            copt.step_vec(&format!("l{li}.w_qkv"), &mut lp.w_qkv.data, &lg.w_qkv.data);
            copt.step_vec(&format!("l{li}.w_o"), &mut lp.w_o.data, &lg.w_o.data);
            copt.step_vec(&format!("l{li}.norm1"), &mut lp.norm1, &lg.norm1);
            copt.step_vec(&format!("l{li}.w1"), &mut lp.w1.data, &lg.w1.data);
            copt.step_vec(&format!("l{li}.w3"), &mut lp.w3.data, &lg.w3.data);
            copt.step_vec(&format!("l{li}.w2"), &mut lp.w2.data, &lg.w2.data);
            copt.step_vec(&format!("l{li}.norm2"), &mut lp.norm2, &lg.norm2);
        }

        let gl = gpu.train_step(&ids, &targets, &mut gopt).expect("gpu step");
        let rel = (cl - gl).abs() / cl.abs().max(1e-6);
        eprintln!("step {i}: cpu {cl:.6} gpu {gl:.6} rel {rel:.2e}");
        assert!(
            rel < 2e-2,
            "step {i}: loss diverged between CPU and GPU (cpu {cl}, gpu {gl})"
        );
    }

    let gpu_cpu = gpu.to_cpu().expect("to_cpu");
    let rel_max = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()).max(1e-6))
            .fold(0.0f32, f32::max)
    };
    let wdiff = rel_max(&gpu_cpu.wte.data, &cpu.wte.data);
    let ndiff = rel_max(&gpu_cpu.final_norm, &cpu.final_norm);
    eprintln!("after {steps} steps: wte rel {wdiff:.2e}, final_norm rel {ndiff:.2e}");
    assert!(wdiff < 1e-2, "wte drifted: {wdiff:.2e}");
    assert!(ndiff < 1e-2, "final_norm drifted: {ndiff:.2e}");
}
