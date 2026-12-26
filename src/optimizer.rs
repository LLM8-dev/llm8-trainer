// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! AdamW optimizer, hand-written.

use std::collections::HashMap;

/// First and second moments for one parameter group.
struct Moments {
    m: Vec<f32>,
    v: Vec<f32>,
}

pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub step: u64,
    /// Per-group moments, keyed by a stable group name.
    ///
    /// These used to be two Vecs on the optimizer, reallocated whenever the
    /// parameter length changed. Because `step_vec` is called once per tensor
    /// (wte, final_norm, then every layer's 7 tensors), the moments were wiped
    /// and shared between unrelated tensors — AdamW state never persisted.
    groups: HashMap<String, Moments>,
}

impl AdamW {
    pub fn new(lr: f32, weight_decay: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            step: 0,
            groups: HashMap::new(),
        }
    }

    /// Advance the optimizer by one step. Call once per training step, before
    /// any `step_vec` calls.
    ///
    /// `step` used to be incremented inside `step_vec`, so a single training
    /// step bumped it ~30 times (once per tensor), corrupting the bias
    /// correction for everything after the first tensor.
    pub fn begin_step(&mut self) {
        self.step += 1;
    }

    /// Update `params[i]` in place using grad `grads[i]` (both flat, same len).
    /// `group` must be a stable, unique name per parameter tensor.
    pub fn step_vec(&mut self, group: &str, params: &mut [f32], grads: &[f32]) {
        let moments = self
            .groups
            .entry(group.to_string())
            .or_insert_with(|| Moments {
                m: vec![0.0; params.len()],
                v: vec![0.0; params.len()],
            });
        assert_eq!(
            moments.m.len(),
            params.len(),
            "AdamW group {group:?} changed shape"
        );

        let bc1 = 1.0 - self.beta1.powi(self.step as i32);
        let bc2 = 1.0 - self.beta2.powi(self.step as i32);
        for i in 0..params.len() {
            let g = grads[i];
            moments.m[i] = self.beta1 * moments.m[i] + (1.0 - self.beta1) * g;
            moments.v[i] = self.beta2 * moments.v[i] + (1.0 - self.beta2) * g * g;
            let mhat = moments.m[i] / bc1;
            let vhat = moments.v[i] / bc2;
            let update = mhat / (vhat.sqrt() + self.eps);
            params[i] -= self.lr * (update + self.weight_decay * params[i]);
        }
    }
}
