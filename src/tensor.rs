// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! Minimal hand-written dense tensor: row-major f32 buffer.
//! No ML crates - just vec![f32] and loops, per Path 2.

/// Dense 2-D tensor, row-major.
#[derive(Debug, Clone)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

#[derive(Debug, Clone, Copy)]
pub struct Shape(pub usize, pub usize);

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn randn(rows: usize, cols: usize, std: f32) -> Self {
        use rand::Rng;
        let mut rng = rand::thread_rng();
        let data = (0..rows * cols)
            .map(|_| {
                // Box-Muller.
                let u1: f32 = rng.gen::<f32>().max(1e-7);
                let u2: f32 = rng.gen();
                (-u1.ln() * 2.0).sqrt() * (std::f32::consts::TAU * u2).cos() * std
            })
            .collect();
        Self { rows, cols, data }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f32) {
        self.data[r * self.cols + c] = v;
    }

    /// out = a @ b   (a: m x k, b: k x n)
    pub fn matmul(a: &Mat, b: &Mat) -> Mat {
        debug_assert_eq!(a.cols, b.rows);
        let (m, k, n) = (a.rows, a.cols, b.cols);
        let mut out = Mat::zeros(m, n);
        for i in 0..m {
            for p in 0..k {
                let av = a.data[i * k + p];
                if av == 0.0 {
                    continue;
                }
                let b_row = &b.data[p * n..(p + 1) * n];
                let out_row = &mut out.data[i * n..(i + 1) * n];
                for (o, &bv) in out_row.iter_mut().zip(b_row.iter()) {
                    *o += av * bv;
                }
            }
        }
        out
    }

    /// Add matrix `b` into self in place.
    pub fn add_inplace(&mut self, b: &Mat) {
        for (o, x) in self.data.iter_mut().zip(b.data.iter()) {
            *o += x;
        }
    }

    /// Transpose: out has shape `[cols, rows]`.
    pub fn transpose(&self) -> Mat {
        let mut out = Mat::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.data[c * self.rows + r] = self.data[r * self.cols + c];
            }
        }
        out
    }
}

/// Gradient accumulator for a weight matrix: same shape, zero-init.
#[derive(Debug, Clone)]
pub struct Grad {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Grad {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn zero(&mut self) {
        self.data.iter_mut().for_each(|v| *v = 0.0);
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn add(&mut self, r: usize, c: usize, v: f32) {
        self.data[r * self.cols + c] += v;
    }

    /// Accumulate a dense gradient matrix into self: `self += m`.
    pub fn add_mat(&mut self, m: &Mat) {
        debug_assert_eq!(self.rows, m.rows);
        debug_assert_eq!(self.cols, m.cols);
        for (o, x) in self.data.iter_mut().zip(m.data.iter()) {
            *o += x;
        }
    }
}
