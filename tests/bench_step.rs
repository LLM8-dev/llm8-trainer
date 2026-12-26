// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! GPU training speed: full forward+backward+AdamW step vs the CPU step.
//! Run with: cargo test -p trainer --release --test bench_step -- --nocapture

use std::time::Instant;
use trainer::device_model::{DeviceModel, OptParams};
use trainer::model::{Config, Model};
use trainer::optimizer::AdamW;

fn build(cfg: &Config) -> Model {
    let mut m = Model::new(cfg);
    let mut s = 999u64;
    let mut nxt = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    };
    for v in m.wte.data.iter_mut() {
        *v = nxt() * 0.05;
    }
    for lp in m.params.iter_mut() {
        for t in [
            &mut lp.w_qkv.data,
            &mut lp.w_o.data,
            &mut lp.w1.data,
            &mut lp.w3.data,
            &mut lp.w2.data,
        ] {
            for v in t.iter_mut() {
                *v = nxt() * 0.05;
            }
        }
    }
    m
}

#[test]
fn bench_full_step() {
    // A config small enough to run on CPU for comparison, but shaped like a
    // real model (multi-layer, multi-head, full FFN).
    let cfg = Config {
        vocab: 512,
        dim: 128,
        heads: 4,
        layers: 4,
        max_seq: 64,
        ffn_mult: 4,
    };
    let cpu_model = build(&cfg);
    let mut gpu = match DeviceModel::from_cpu(&cpu_model) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping GPU benchmark: {e}");
            return;
        }
    };
    eprintln!("device: {}", gpu.dev.name());

    let t = cfg.max_seq;
    let batch = 4;
    let ids: Vec<usize> = (0..batch * t).map(|i| (i * 7 + 3) % cfg.vocab).collect();
    let targets: Vec<usize> = (0..batch * t).map(|i| (i * 7 + 4) % cfg.vocab).collect();

    // ---- CPU ----
    let mut cpu = cpu_model;
    let mut copt = AdamW::new(3e-4, 0.01);
    let cpu_warm = 1;
    let cpu_reps = 3;
    let mut cpu_loss = 0.0;
    let mut t0 = Instant::now();
    for i in 0..(cpu_warm + cpu_reps) {
        cpu.zero_grads();
        cpu_loss = cpu.forward_backward(&ids, &targets);
        copt.begin_step();
        copt.step_vec("wte", &mut cpu.wte.data, &cpu.g_wte.data);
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
        if i == 0 {
            t0 = Instant::now();
        }
    }
    let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / cpu_reps as f64;

    // ---- GPU ----
    let mut gopt = OptParams::default();
    gopt.lr = 3e-4;
    let gpu_reps = 20;
    let mut gpu_loss = 0.0;
    let _ = gpu.train_step(&ids, &targets, &mut gopt).unwrap(); // warm
    gpu.dev.ctx.synchronize().unwrap();
    let t0 = Instant::now();
    for _ in 0..gpu_reps {
        gpu_loss = gpu.train_step(&ids, &targets, &mut gopt).unwrap();
    }
    gpu.dev.ctx.synchronize().unwrap();
    let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / gpu_reps as f64;

    eprintln!(
        "cfg vocab={} d={} L={} seq={} batch={}",
        cfg.vocab, cfg.dim, cfg.layers, cfg.max_seq, batch
    );
    eprintln!("cpu step: {cpu_ms:8.1} ms  (loss {cpu_loss:.4})");
    eprintln!("gpu step: {gpu_ms:8.1} ms  (loss {gpu_loss:.4})");
    eprintln!("speedup: {:.1}x", cpu_ms / gpu_ms);
}
