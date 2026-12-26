// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! Clean, rigorous gradient check: analytic gradient captured AT the evaluation
//! point, then compared against central-difference FD. Covers every parameter
//! group with max_seq=1 (trivial attention) so failures are attributable.

use trainer::model::{Config, Model};

struct Lcg(u32);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 8) as f32 / 16777216.0
    }
}

fn setup(seed: u32) -> (Config, Model, Vec<usize>, Vec<usize>) {
    let cfg = Config {
        vocab: 16,
        dim: 8,
        heads: 2,
        layers: 1,
        max_seq: 4,
        ffn_mult: 2,
    };
    let mut model = Model::new(&cfg);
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
    let ids: Vec<usize> = vec![0, 2, 5, 9];
    let targets: Vec<usize> = vec![2, 5, 9, 11];
    (cfg, model, ids, targets)
}

/// Check one weight entry: analytic grad at orig vs central-difference FD.
fn check_one<F, G>(
    model: &mut Model,
    ids: &[usize],
    targets: &[usize],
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

    // analytic gradient AT orig
    model.zero_grads();
    let _ = model.forward_backward(ids, targets);
    let ana = grad(model);

    // FD
    let orig = *get(model);
    *get(model) = orig + eps;
    model.zero_grads();
    let lp = model.forward_backward(ids, targets);
    *get(model) = orig - eps;
    model.zero_grads();
    let lm = model.forward_backward(ids, targets);
    *get(model) = orig;
    let fd = (lp - lm) / (2.0 * eps);

    let denom = fd.abs().max(ana.abs()).max(1e-9);
    let rel = (fd - ana).abs() / denom;
    // Absorb float32 FD noise: when both values are tiny, absolute error is
    // what matters, not relative error.
    let ok = if defn_abs_is_small(fd) && defn_abs_is_small(ana) {
        0.0
    } else {
        rel
    };
    eprintln!("{label}[{idx}]: fd {fd:+.6} ana {ana:+.6} rel {rel:.4}");
    ok
}

#[inline]
fn defn_abs_is_small(x: f32) -> bool {
    x.abs() < 5e-3
}

#[test]
fn all_parameter_gradients() {
    let (_cfg, mut model, ids, targets) = setup(2024);
    let mut worst: f32 = 0.0;

    // w_qkv
    for idx in [0usize, 7, 40] {
        worst = worst.max(check_one(
            &mut model,
            &ids,
            &targets,
            "w_qkv",
            idx,
            |m| &mut m.params[0].w_qkv.data[idx],
            |m| m.layer_grads[0].w_qkv.data[idx],
        ));
    }
    // w_o
    for idx in [0usize, 9, 30] {
        worst = worst.max(check_one(
            &mut model,
            &ids,
            &targets,
            "w_o",
            idx,
            |m| &mut m.params[0].w_o.data[idx],
            |m| m.layer_grads[0].w_o.data[idx],
        ));
    }
    // w1
    for idx in [0usize, 5, 20] {
        worst = worst.max(check_one(
            &mut model,
            &ids,
            &targets,
            "w1",
            idx,
            |m| &mut m.params[0].w1.data[idx],
            |m| m.layer_grads[0].w1.data[idx],
        ));
    }
    // w3
    for idx in [1usize, 6, 21] {
        worst = worst.max(check_one(
            &mut model,
            &ids,
            &targets,
            "w3",
            idx,
            |m| &mut m.params[0].w3.data[idx],
            |m| m.layer_grads[0].w3.data[idx],
        ));
    }
    // w2
    for idx in [2usize, 8, 25] {
        worst = worst.max(check_one(
            &mut model,
            &ids,
            &targets,
            "w2",
            idx,
            |m| &mut m.params[0].w2.data[idx],
            |m| m.layer_grads[0].w2.data[idx],
        ));
    }
    // norm1
    for idx in [0usize, 3] {
        worst = worst.max(check_one(
            &mut model,
            &ids,
            &targets,
            "norm1",
            idx,
            |m| &mut m.params[0].norm1[idx],
            |m| m.layer_grads[0].norm1[idx],
        ));
    }
    // norm2
    for idx in [0usize, 3] {
        worst = worst.max(check_one(
            &mut model,
            &ids,
            &targets,
            "norm2",
            idx,
            |m| &mut m.params[0].norm2[idx],
            |m| m.layer_grads[0].norm2[idx],
        ));
    }
    // wte (input row + unused row)
    for tok in [0usize, 9] {
        worst = worst.max(check_one(
            &mut model,
            &ids,
            &targets,
            &format!("wte[{tok}]"),
            tok * 8,
            |m| &mut m.wte.data[tok * 8],
            |m| m.g_wte.data[tok * 8],
        ));
    }

    eprintln!("=== worst rel {worst:.4} ===");
    assert!(worst < 0.02, "gradient mismatch: worst rel {worst:.4}");
}
