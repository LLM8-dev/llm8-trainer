// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! AdamW unit tests: the two bugs that shipped silently.
//!
//! 1. `step` was incremented inside `step_vec`, which is called once per
//!    parameter tensor (~30x per training step) - so bias correction was wrong
//!    for every tensor after the first.
//! 2. m/v moments were two Vecs on the optimizer, reallocated whenever the
//!    parameter length changed - so state never persisted per tensor.

use trainer::optimizer::AdamW;

#[test]
fn step_counter_advances_once_per_training_step() {
    let mut opt = AdamW::new(0.1, 0.0);
    let mut p1 = vec![1.0f32; 4];
    let mut p2 = vec![1.0f32; 8];
    let g1 = vec![1.0f32; 4];
    let g2 = vec![1.0f32; 8];

    opt.begin_step();
    opt.step_vec("a", &mut p1, &g1);
    opt.step_vec("b", &mut p2, &g2);
    assert_eq!(opt.step, 1, "step must advance once per training step");

    // Second training step: both tensors must see the SAME bias correction.
    let before_a = p1[0];
    let before_b = p2[0];
    opt.begin_step();
    opt.step_vec("a", &mut p1, &g1);
    opt.step_vec("b", &mut p2, &g2);
    assert_eq!(opt.step, 2);
    // Same gradient magnitude, same first-step update -> same delta sign/size
    // (AdamW is scale-invariant per-element, so both should move identically).
    let da = (before_a - p1[0]).abs();
    let db = (before_b - p2[0]).abs();
    assert!(
        (da - db).abs() / da.max(db) < 1e-4,
        "both tensors should get identical AdamW updates: {da} vs {db}"
    );
}

#[test]
fn moments_are_per_group() {
    // Two groups with *different lengths* must each keep their own moments.
    let mut opt = AdamW::new(0.1, 0.0);
    let mut a = vec![0.0f32; 2];
    let mut b = vec![0.0f32; 3];
    let ga = vec![1.0f32; 2];
    let gb = vec![1.0f32; 3];

    for _ in 0..3 {
        opt.begin_step();
        opt.step_vec("a", &mut a, &ga);
        opt.step_vec("b", &mut b, &gb);
    }
    // With persistent moments over 3 identical steps, AdamW's update is a
    // steady step; if moments were being reset every call the values would
    // differ between the two groups despite identical inputs.
    let da = (0.0 - a[0]).abs();
    let db = (0.0 - b[0]).abs();
    assert!(
        (da - db).abs() / da.max(db) < 1e-4,
        "groups with identical gradients must track identically: {da} vs {db}"
    );

    // A fresh group must start with zero moments, not inherit another group's.
    // Compare its update at this global step against a separate optimizer that
    // has advanced the same number of steps but never touched this group.
    let mut c = vec![0.0f32; 2];
    opt.begin_step(); // global step 4
    opt.step_vec("c", &mut c, &ga);
    let c_move = (0.0 - c[0]).abs();

    let mut reference = AdamW::new(opt.lr, 0.0);
    for _ in 0..4 {
        reference.begin_step();
    }
    let mut ref_c = vec![0.0f32; 2];
    reference.step_vec("c", &mut ref_c, &ga);
    let ref_move = (0.0 - ref_c[0]).abs();

    assert!(
        (c_move - ref_move).abs() / ref_move < 1e-4,
        "new group must start with fresh moments: {c_move} vs reference {ref_move}"
    );

    // And a warm group (a) must move differently from a fresh one at the same
    // step, proving its moments were retained rather than reset.
    let mut warm = vec![0.0f32; 2];
    let mut reset_check = vec![0.0f32; 2];
    opt.begin_step(); // global step 5
    opt.step_vec("a", &mut warm, &ga);
    opt.step_vec("fresh_at_step_5", &mut reset_check, &ga);
    let warm_move = (0.0 - warm[0]).abs();
    let fresh_move = (0.0 - reset_check[0]).abs();
    assert!(
        (warm_move - fresh_move).abs() / warm_move.max(fresh_move) > 0.05,
        "warm moments must persist: warm {warm_move} vs fresh {fresh_move}"
    );
}

#[test]
fn bias_correction_matches_reference() {
    // First step of AdamW: mhat = g, vhat = g^2, so update = g/(|g|+eps) = 1
    // for positive g. The parameter must move by exactly lr (plus weight decay).
    let lr = 0.1f32;
    let mut opt = AdamW::new(lr, 0.0);
    let mut p = vec![5.0f32];
    let g = vec![2.0f32];
    opt.begin_step();
    opt.step_vec("x", &mut p, &g);
    let moved = 5.0 - p[0];
    assert!(
        (moved - lr).abs() < 1e-4,
        "first AdamW step should move by ~lr: moved {moved}"
    );
}
