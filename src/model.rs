// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! Llama-style decoder, hand-written: RMSNorm, RoPE, SwiGLU, tied embeddings.
//! Forward caches activations; backward is manual reverse-mode over the cache.
//! Pure f32, no ML crates (Path 2).

use crate::tensor::{Grad, Mat};
use crate::vision::{VisionSpec, IGNORE_TARGET};

#[derive(Debug, Clone)]
pub struct Config {
    pub vocab: usize,
    pub dim: usize,
    pub heads: usize,
    pub layers: usize,
    pub max_seq: usize,
    pub ffn_mult: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            vocab: 16384,
            dim: 256,
            heads: 4,
            layers: 4,
            max_seq: 256,
            ffn_mult: 4,
        }
    }
}

/// Rotary table: cos/sin per (position, half-dim).
pub struct RoPE {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub max_seq: usize,
    pub head_dim: usize,
    pub half: usize,
}

impl RoPE {
    pub fn new(max_seq: usize, head_dim: usize) -> Self {
        let half = head_dim / 2;
        let mut cos = vec![0.0; max_seq * half];
        let mut sin = vec![0.0; max_seq * half];
        for pos in 0..max_seq {
            for i in 0..half {
                let freq = 1.0 / 10000f32.powf(i as f32 / half as f32);
                let a = pos as f32 * freq;
                cos[pos * half + i] = a.cos();
                sin[pos * half + i] = a.sin();
            }
        }
        Self {
            cos,
            sin,
            max_seq,
            head_dim,
            half,
        }
    }

    fn rotate(&self, v: &mut [f32], pos: usize, sign: f32) {
        debug_assert_eq!(v.len(), self.head_dim);
        let mut out = v.to_vec();
        for i in 0..self.half {
            let c = self.cos[pos * self.half + i];
            let s = sign * self.sin[pos * self.half + i];
            let x = v[2 * i];
            let y = v[2 * i + 1];
            out[2 * i] = x * c - y * s;
            out[2 * i + 1] = x * s + y * c;
        }
        v.copy_from_slice(&out);
    }

    pub fn apply(&self, v: &mut [f32], pos: usize) {
        self.rotate(v, pos, 1.0);
    }

    /// Rotation transpose = rotate by -angle.
    pub fn apply_inv(&self, v: &mut [f32], pos: usize) {
        self.rotate(v, pos, -1.0);
    }
}

#[derive(Debug, Clone)]
pub struct LayerParams {
    pub w_qkv: Mat, // [D, 3D]
    pub w_o: Mat,   // [D, D]
    pub norm1: Vec<f32>,
    pub w1: Mat, // [D, F] gate
    pub w3: Mat, // [D, F] up
    pub w2: Mat, // [F, D] down
    pub norm2: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct LayerGrads {
    pub w_qkv: Grad,
    pub w_o: Grad,
    pub norm1: Vec<f32>,
    pub w1: Grad,
    pub w3: Grad,
    pub w2: Grad,
    pub norm2: Vec<f32>,
}

impl LayerGrads {
    fn new(d: usize, f: usize) -> Self {
        Self {
            w_qkv: Grad::zeros(d, 3 * d),
            w_o: Grad::zeros(d, d),
            norm1: vec![0.0; d],
            w1: Grad::zeros(d, f),
            w3: Grad::zeros(d, f),
            w2: Grad::zeros(f, d),
            norm2: vec![0.0; d],
        }
    }

    fn zero(&mut self) {
        self.w_qkv.zero();
        self.w_o.zero();
        self.norm1.iter_mut().for_each(|v| *v = 0.0);
        self.w1.zero();
        self.w3.zero();
        self.w2.zero();
        self.norm2.iter_mut().for_each(|v| *v = 0.0);
    }
}

/// Cached activations for one layer (backward reads these).
struct LayerCache {
    x_in: Mat,      // [N, D] residual input to norm1
    normed1: Mat,   // [N, D]
    qkv: Mat,       // [N, 3D] post-RoPE (q,k rotated; v raw)
    inv1: Vec<f32>, // [N] per-row rms inverse
    attn_out: Mat,  // [N, D] attention output before w_o
    post_attn: Mat, // [N, D] residual after attention
    normed2: Mat,   // [N, D] FFN input
    inv2: Vec<f32>,
    gate: Mat, // [N, F]
    up: Mat,   // [N, F]
    act: Mat,  // [N, F] silu(gate) * up
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// d/dx [x*sigmoid(x)] = s * (1 + x*(1-s)), s = sigmoid(x)
fn silu_deriv(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

fn init_params(d: usize, f: usize) -> LayerParams {
    let s = (1.0 / d as f32).sqrt();
    LayerParams {
        w_qkv: Mat::randn(d, 3 * d, s),
        w_o: Mat::randn(d, d, s),
        norm1: vec![1.0; d],
        w1: Mat::randn(d, f, s),
        w3: Mat::randn(d, f, s),
        w2: Mat::randn(f, d, s),
        norm2: vec![1.0; d],
    }
}

/// Vision prefix projection: `[patch_dim, dim]` plus its gradient.
/// See `design/llm8-vision-design.md` §5.2.
pub struct VisionHead {
    pub spec: VisionSpec,
    pub w_img: Mat,
    pub g_w_img: Grad,
}

/// How the bottom embedding gradient is routed back to its parameters
/// (VIS §5.5).
pub(crate) enum EmbedRoute<'a> {
    /// Every row came from `wte`.
    Text,
    /// Rows with `row % t < n_img` came from the patch projection.
    Mixed {
        n_img: usize,
        t: usize,
        patches: &'a Mat,
    },
}

pub struct Model {
    pub cfg: Config,
    pub rope: RoPE,
    pub wte: Mat, // [V, D] tied embedding/output
    pub params: Vec<LayerParams>,
    pub final_norm: Vec<f32>,
    pub g_wte: Grad,
    pub g_final_norm: Vec<f32>,
    pub layer_grads: Vec<LayerGrads>,
    /// Present only for models built with `new_with_vision`.
    pub vision: Option<VisionHead>,
}

impl Model {
    pub fn new(cfg: &Config) -> Self {
        let d = cfg.dim;
        let f = d * cfg.ffn_mult;
        Self {
            cfg: cfg.clone(),
            rope: RoPE::new(cfg.max_seq, d / cfg.heads),
            wte: Mat::randn(cfg.vocab, d, 0.02),
            params: (0..cfg.layers).map(|_| init_params(d, f)).collect(),
            final_norm: vec![1.0; d],
            g_wte: Grad::zeros(cfg.vocab, d),
            g_final_norm: vec![0.0; d],
            layer_grads: (0..cfg.layers).map(|_| LayerGrads::new(d, f)).collect(),
            vision: None,
        }
    }

    /// A model with a vision prefix projection (VIS §3.2, §5.2).
    pub fn new_with_vision(cfg: &Config, spec: VisionSpec) -> Self {
        let d = cfg.dim;
        let mut m = Self::new(cfg);
        let s = (1.0 / d as f32).sqrt();
        let pd = spec.patch_dim();
        m.vision = Some(VisionHead {
            spec,
            w_img: Mat::randn(pd, d, s),
            g_w_img: Grad::zeros(pd, d),
        });
        m
    }

    pub fn zero_grads(&mut self) {
        self.g_wte.zero();
        self.g_final_norm.iter_mut().for_each(|v| *v = 0.0);
        for lg in &mut self.layer_grads {
            lg.zero();
        }
        if let Some(v) = self.vision.as_mut() {
            v.g_w_img.zero();
        }
    }

    #[cfg(test)]
    fn probe_mag(name: &str, v: &[f32]) {
        if std::env::var("FD_PROBE").is_ok() {
            let mag: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            eprintln!("PROBE {name}: {mag:.6}");
        }
    }

    /// RMSNorm forward on one row in place; returns inv-rms.
    pub(crate) fn rmsnorm_row(x: &mut [f32], g: &[f32], eps: f32) -> f32 {
        let n = x.len();
        let ss: f32 = x.iter().map(|v| v * v).sum();
        let inv = 1.0 / ((ss / n as f32 + eps).sqrt());
        for (xi, &gi) in x.iter_mut().zip(g.iter()) {
            *xi *= inv * gi;
        }
        inv
    }

    /// RMSNorm backward for one row.
    /// fwd: y_i = g_i * inv * x_i ; inv = (mean(x^2)+eps)^-1/2
    /// dL/dx_i = g_i*inv*dy_i - x_i * inv^3 * (sum_j g_j*dy_j*x_j)/n
    /// dL/dg_i = dy_i * inv * x_i
    fn rmsnorm_row_bwd(
        raw_x: &[f32],
        g: &[f32],
        dy: &[f32],
        inv: f32,
        n: usize,
        dx_out: &mut [f32],
        dg_out: &mut [f32],
    ) {
        let dot: f32 = (0..n).map(|i| g[i] * dy[i] * raw_x[i]).sum();
        let coef = dot * inv.powi(3) / n as f32;
        for i in 0..n {
            dx_out[i] = g[i] * inv * dy[i] - raw_x[i] * coef;
            dg_out[i] += dy[i] * inv * raw_x[i];
        }
    }

    /// Forward+backward over one batch of `l` sequences of `max_seq` tokens
    /// (flat row-major `ids`; `targets[row]` is next-token for `ids[row]`).
    /// Gradients accumulate into grads. Returns mean CE loss.
    pub fn forward_backward(&mut self, ids: &[usize], targets: &[usize]) -> f32 {
        let d = self.cfg.dim;
        let n = ids.len();
        let mut x_emb = Mat::zeros(n, d);
        for (row, &id) in ids.iter().enumerate() {
            for c in 0..d {
                x_emb.data[row * d + c] = self.wte.get(id, c);
            }
        }
        self.forward_backward_dense(&x_emb, ids, targets, EmbedRoute::Text)
    }

    /// Forward+backward for an image prefix batch (VIS §5.2, §5.5).
    ///
    /// `patches` is `[batch * n_img, patch_dim]`; rows with `row % max_seq <
    /// n_img` are projected patches, all other rows are `wte` lookups.
    pub fn forward_backward_vision(
        &mut self,
        ids: &[usize],
        targets: &[usize],
        patches: &Mat,
        n_img: usize,
    ) -> f32 {
        let d = self.cfg.dim;
        let t = self.cfg.max_seq;
        let n = ids.len();
        let batch = n / t;
        let w_img = match self.vision.as_ref() {
            Some(v) => v.w_img.clone(),
            None => panic!("forward_backward_vision: model has no vision head"),
        };
        assert_eq!(patches.rows, batch * n_img, "vision: patch rows");
        assert_eq!(patches.cols, w_img.rows, "vision: patch_dim mismatch");
        let prefix = Mat::matmul(patches, &w_img); // [batch*n_img, d]
        let mut x_emb = Mat::zeros(n, d);
        for row in 0..n {
            let seq = row / t;
            let pos = row % t;
            if pos < n_img {
                let src = seq * n_img + pos;
                for c in 0..d {
                    x_emb.data[row * d + c] = prefix.data[src * d + c];
                }
            } else {
                let id = ids[row];
                for c in 0..d {
                    x_emb.data[row * d + c] = self.wte.get(id, c);
                }
            }
        }
        self.forward_backward_dense(
            &x_emb,
            ids,
            targets,
            EmbedRoute::Mixed { n_img, t, patches },
        )
    }

    /// Dense transformer core: forward and backward over precomputed row
    /// embeddings. `IGNORE_TARGET` rows are excluded from the loss mean and
    /// get zero gradient (VIS §5.4, §5.6).
    fn forward_backward_dense(
        &mut self,
        x_emb: &Mat,
        ids: &[usize],
        targets: &[usize],
        route: EmbedRoute<'_>,
    ) -> f32 {
        let d = self.cfg.dim;
        let h = self.cfg.heads;
        let hd = d / h;
        let t = self.cfg.max_seq;
        let l = ids.len() / t;
        let n = l * t;
        let f = d * self.cfg.ffn_mult;
        let scale = 1.0 / (hd as f32).sqrt();
        let eps = 1e-5;
        let vocab = self.cfg.vocab;
        let count = targets.iter().filter(|&&v| v != IGNORE_TARGET).count();
        assert!(count > 0, "forward_backward: no counted target rows");
        let inv_n = 1.0 / count as f32;
        // Prefix mask (VIS V-5): rows before n_img attend to every prefix
        // row; n_img == 0 is the plain causal mask.
        let n_img = match &route {
            EmbedRoute::Mixed { n_img, .. } => *n_img,
            EmbedRoute::Text => 0,
        };

        // ---- forward, caching per layer ----
        let mut caches: Vec<LayerCache> = Vec::with_capacity(self.cfg.layers);
        let mut x = x_emb.clone();

        for li in 0..self.cfg.layers {
            let lay = &self.params[li];

            let mut normed1 = Mat::zeros(n, d);
            let mut inv1 = vec![0.0f32; n];
            for row in 0..n {
                let mut v: Vec<f32> = x.data[row * d..(row + 1) * d].to_vec();
                inv1[row] = Self::rmsnorm_row(&mut v, &lay.norm1, eps);
                normed1.data[row * d..(row + 1) * d].copy_from_slice(&v);
            }

            let mut qkv = Mat::matmul(&normed1, &lay.w_qkv); // [N, 3D]
            for seq in 0..l {
                for pos in 0..t {
                    let row = seq * t + pos;
                    for head in 0..h {
                        let base = head * hd;
                        let mut qv: Vec<f32> =
                            qkv.data[row * 3 * d + base..row * 3 * d + base + hd].to_vec();
                        self.rope.apply(&mut qv, pos);
                        let mut kv: Vec<f32> =
                            qkv.data[row * 3 * d + d + base..row * 3 * d + d + base + hd].to_vec();
                        self.rope.apply(&mut kv, pos);
                        qkv.data[row * 3 * d + base..row * 3 * d + base + hd].copy_from_slice(&qv);
                        qkv.data[row * 3 * d + d + base..row * 3 * d + d + base + hd]
                            .copy_from_slice(&kv);
                    }
                }
            }

            // causal attention per (seq, head)
            let mut attn_out = Mat::zeros(n, d);
            for seq in 0..l {
                for head in 0..h {
                    let base = head * hd;
                    for i in 0..t {
                        let qi = (seq * t + i) * 3 * d;
                        // prefix mask (VIS V-5): image rows see every prefix
                        // row, all later rows stay causal.
                        let lim = if n_img > 0 && i < n_img { n_img - 1 } else { i };
                        let mut logits = vec![0.0f32; t];
                        for j in 0..=lim {
                            let mut dot = 0.0;
                            for c in 0..hd {
                                dot += qkv.data[qi + base + c]
                                    * qkv.data[(seq * t + j) * 3 * d + d + base + c];
                            }
                            logits[j] = dot * scale;
                        }
                        // softmax (we recompute identical values in backward)
                        let mx = logits[..=lim]
                            .iter()
                            .cloned()
                            .fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0;
                        for j in 0..=lim {
                            logits[j] = (logits[j] - mx).exp();
                            sum += logits[j];
                        }
                        let inv_sum = 1.0 / sum;
                        for j in 0..=lim {
                            logits[j] *= inv_sum;
                        }
                        // weighted sum of v
                        for c in 0..hd {
                            let mut acc = 0.0;
                            for j in 0..=lim {
                                acc +=
                                    logits[j] * qkv.data[(seq * t + j) * 3 * d + 2 * d + base + c];
                            }
                            attn_out.data[(seq * t + i) * d + base + c] = acc;
                        }
                    }
                }
            }

            let proj = Mat::matmul(&attn_out, &lay.w_o);
            let mut post_attn = Mat::zeros(n, d);
            for row in 0..n {
                for c in 0..d {
                    post_attn.data[row * d + c] = x.data[row * d + c] + proj.data[row * d + c];
                }
            }

            let mut normed2 = Mat::zeros(n, d);
            let mut inv2 = vec![0.0f32; n];
            for row in 0..n {
                let mut v: Vec<f32> = post_attn.data[row * d..(row + 1) * d].to_vec();
                inv2[row] = Self::rmsnorm_row(&mut v, &lay.norm2, eps);
                normed2.data[row * d..(row + 1) * d].copy_from_slice(&v);
            }
            let gate = Mat::matmul(&normed2, &lay.w1);
            let up = Mat::matmul(&normed2, &lay.w3);
            let mut act = Mat::zeros(n, f);
            for k in 0..gate.data.len() {
                act.data[k] = silu(gate.data[k]) * up.data[k];
            }
            let down = Mat::matmul(&act, &lay.w2);
            let mut x_next = Mat::zeros(n, d);
            for row in 0..n {
                for c in 0..d {
                    x_next.data[row * d + c] = post_attn.data[row * d + c] + down.data[row * d + c];
                }
            }

            caches.push(LayerCache {
                x_in: x.clone(),
                normed1: normed1.clone(),
                qkv: qkv.clone(),
                inv1: inv1.clone(),
                attn_out: attn_out.clone(),
                post_attn: post_attn.clone(),
                normed2: normed2.clone(),
                inv2: inv2.clone(),
                gate: gate.clone(),
                up: up.clone(),
                act: act.clone(),
            });
            x = x_next;
        }

        // ---- final norm ----
        let mut h_normed = Mat::zeros(n, d);
        for row in 0..n {
            let mut v: Vec<f32> = x.data[row * d..(row + 1) * d].to_vec();
            Self::rmsnorm_row(&mut v, &self.final_norm, eps);
            h_normed.data[row * d..(row + 1) * d].copy_from_slice(&v);
        }

        // ---- loss + d_logits (scaled by 1/count) ----
        let mut loss = 0.0f32;
        let mut d_logits = Mat::zeros(n, vocab);
        for row in 0..n {
            let tgt = targets[row];
            if tgt == IGNORE_TARGET {
                continue;
            }
            let mut mx = f32::NEG_INFINITY;
            let mut logits_row = vec![0.0f32; vocab];
            for v in 0..vocab {
                let mut dot = 0.0;
                for c in 0..d {
                    dot += h_normed.data[row * d + c] * self.wte.get(v, c);
                }
                logits_row[v] = dot;
                mx = mx.max(dot);
            }
            let mut sum = 0.0;
            for &lv in logits_row.iter() {
                sum += (lv - mx).exp();
            }
            let lse = sum.ln() + mx;
            loss += -(logits_row[tgt] - lse);
            for v in 0..vocab {
                let p = (logits_row[v] - lse).exp();
                let g = if v == tgt { p - 1.0 } else { p };
                d_logits.set(row, v, g * inv_n);
            }
        }
        loss *= inv_n;

        // ---- backward: final norm ----
        // d_logits is dL/d(logits), shape [n, vocab]. The gradient wrt the
        // normalised hidden state is dL/dh = d_logits @ wte, shape [n, d]:
        //   dh[row, c] = sum_v d_logits[row, v] * wte[v, c]
        let mut dh = Mat::zeros(n, d);
        for row in 0..n {
            for v in 0..vocab {
                let dl = d_logits.data[row * vocab + v];
                if dl == 0.0 {
                    continue;
                }
                for c in 0..d {
                    dh.data[row * d + c] += dl * self.wte.get(v, c);
                }
            }
        }

        let mut dx = Mat::zeros(n, d);
        for row in 0..n {
            let dy: Vec<f32> = (0..d).map(|c| dh.data[row * d + c]).collect();
            let raw: Vec<f32> = x.data[row * d..(row + 1) * d].to_vec();
            let ss: f32 = raw.iter().map(|v| v * v).sum();
            let inv = 1.0 / ((ss / d as f32 + eps).sqrt());
            let mut dx_row = vec![0.0f32; d];
            Self::rmsnorm_row_bwd(
                &raw,
                &self.final_norm,
                &dy,
                inv,
                d,
                &mut dx_row,
                &mut self.g_final_norm,
            );
            dx.data[row * d..(row + 1) * d].copy_from_slice(&dx_row);
        }

        // ---- backward: layers in reverse ----
        for li in (0..self.cfg.layers).rev() {
            let lay = &self.params[li];
            let lg = &mut self.layer_grads[li];
            let cache = &caches[li];

            // FFN backward. dx = grad wrt block output (= grad wrt post_attn + down).
            // 1) g_w2 and d_act:
            let mut d_act = vec![0.0f32; n * f];
            for row in 0..n {
                for col in 0..f {
                    let av = cache.act.data[row * f + col];
                    for c in 0..d {
                        let dv = dx.data[row * d + c];
                        lg.w2.add(col, c, av * dv);
                        d_act[row * f + col] += dv * lay.w2.get(col, c);
                    }
                }
            }
            // 2) silu backward -> d_gate, d_up ; accumulate w1/w3 grads ; d_normed2
            let mut d_normed2 = Mat::zeros(n, d);
            for row in 0..n {
                for col in 0..f {
                    let gval = cache.gate.data[row * f + col];
                    let uval = cache.up.data[row * f + col];
                    let d_gate = d_act[row * f + col] * uval * silu_deriv(gval);
                    let d_up = d_act[row * f + col] * silu(gval);
                    let x2 = &cache.normed2.data[row * d..(row + 1) * d];
                    for c in 0..d {
                        let xv = x2[c];
                        lg.w1.add(c, col, xv * d_gate);
                        lg.w3.add(c, col, xv * d_up);
                        d_normed2.data[row * d + c] +=
                            d_gate * lay.w1.get(c, col) + d_up * lay.w3.get(c, col);
                    }
                }
            }

            // 3) norm2 backward -> d_post_attn and g_norm2
            let mut d_post_attn = Mat::zeros(n, d);
            for row in 0..n {
                let inv = cache.inv2[row];
                let dy: Vec<f32> = (0..d).map(|c| d_normed2.data[row * d + c]).collect();
                let raw: Vec<f32> = cache.post_attn.data[row * d..(row + 1) * d].to_vec();
                let mut dx_row = vec![0.0f32; d];
                Self::rmsnorm_row_bwd(&raw, &lay.norm2, &dy, inv, d, &mut dx_row, &mut lg.norm2);
                // Residual: post_attn = x_in + attn_out@w_o, so grad wrt
                // post_attn = block-output grad (dx) + norm2-path grad.
                for c in 0..d {
                    d_post_attn.data[row * d + c] = dx.data[row * d + c] + dx_row[c];
                }
            }

            // 4) attention output projection backward:
            // post_attn = x_in + attn_out @ w_o
            // d_attn_out = d_post_attn @ w_o^T ; g_w_o += attn_out^T @ d_post_attn
            let mut d_attn_out = Mat::zeros(n, d);
            for row in 0..n {
                for c_in in 0..d {
                    // d_attn_out[row, c_in] = sum_out dv * w_o[c_in, out]
                    let mut acc = 0.0;
                    for c_out in 0..d {
                        let dv = d_post_attn.data[row * d + c_out];
                        let av = cache.attn_out.data[row * d + c_in];
                        lg.w_o.add(c_in, c_out, av * dv);
                        acc += dv * lay.w_o.get(c_in, c_out);
                    }
                    d_attn_out.data[row * d + c_in] = acc;
                }
            }

            // 5) attention core backward -> d_qkv.

            // Recompute softmax probs identically to forward (deterministic).
            let mut d_qkv = Mat::zeros(n, 3 * d);
            for seq in 0..l {
                for head in 0..h {
                    let base = head * hd;
                    for i in 0..t {
                        // prefix mask (VIS V-5), same as forward
                        let lim = if n_img > 0 && i < n_img { n_img - 1 } else { i };
                        // recompute probs p[j] for j<=lim
                        let mut logits = vec![0.0f32; t];
                        for j in 0..=lim {
                            let mut dot = 0.0;
                            for c in 0..hd {
                                dot += cache.qkv.data[(seq * t + i) * 3 * d + base + c]
                                    * cache.qkv.data[(seq * t + j) * 3 * d + d + base + c];
                            }
                            logits[j] = dot * scale;
                        }
                        let mx = logits[..=lim]
                            .iter()
                            .cloned()
                            .fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0;
                        for j in 0..=lim {
                            logits[j] = (logits[j] - mx).exp();
                            sum += logits[j];
                        }
                        let inv_sum = 1.0 / sum;
                        let p: Vec<f32> = logits[..=lim].iter().map(|&v| v * inv_sum).collect();
                        // d_scores[j] = sum_c d_attn_out[i,c] * v[j,c]
                        let mut d_scores = vec![0.0f32; t];
                        for j in 0..=lim {
                            let mut acc = 0.0;
                            for c in 0..hd {
                                acc += d_attn_out.data[(seq * t + i) * d + base + c]
                                    * cache.qkv.data[(seq * t + j) * 3 * d + 2 * d + base + c];
                            }
                            d_scores[j] = acc;
                        }
                        // softmax backward: d_pre[j] = p_j * (d_scores_j - sum_k p_k d_scores_k)
                        let rowsum: f32 = (0..=lim).map(|j| p[j] * d_scores[j]).sum();
                        let mut d_pre = vec![0.0f32; t];
                        for j in 0..=lim {
                            d_pre[j] = p[j] * (d_scores[j] - rowsum);
                        }
                        // d_q_i = sum_j d_pre[j] * k_j * scale
                        // d_k_j = sum_i d_pre[j] * q_i * scale  (accumulate into row j)
                        for j in 0..=lim {
                            let dps = d_pre[j] * scale;
                            for c in 0..hd {
                                let qv = cache.qkv.data[(seq * t + i) * 3 * d + base + c];
                                let kv = cache.qkv.data[(seq * t + j) * 3 * d + d + base + c];
                                d_qkv.data[(seq * t + i) * 3 * d + base + c] += dps * kv;
                                d_qkv.data[(seq * t + j) * 3 * d + d + base + c] += dps * qv;
                            }
                        }
                        // d_v_j = sum_i p[i][j] * d_attn_out[i]
                        // (v is at offset 2*d; no scaling, no softmax backward)
                        for j in 0..=lim {
                            let pij = p[j];
                            for c in 0..hd {
                                d_qkv.data[(seq * t + j) * 3 * d + 2 * d + base + c] +=
                                    pij * d_attn_out.data[(seq * t + i) * d + base + c];
                            }
                        }
                    }
                }
            }

            // 6) RoPE backward on q,k grads
            for seq in 0..l {
                for pos in 0..t {
                    let row = seq * t + pos;
                    for head in 0..h {
                        let base = head * hd;
                        let mut qv: Vec<f32> =
                            d_qkv.data[row * 3 * d + base..row * 3 * d + base + hd].to_vec();
                        self.rope.apply_inv(&mut qv, pos);
                        let mut kv: Vec<f32> = d_qkv.data
                            [row * 3 * d + d + base..row * 3 * d + d + base + hd]
                            .to_vec();
                        self.rope.apply_inv(&mut kv, pos);
                        d_qkv.data[row * 3 * d + base..row * 3 * d + base + hd]
                            .copy_from_slice(&qv);
                        d_qkv.data[row * 3 * d + d + base..row * 3 * d + d + base + hd]
                            .copy_from_slice(&kv);
                    }
                }
            }

            // 7) qkv projection backward: g_w_qkv += normed1^T @ d_qkv ;
            //    d_x_in (pre-norm1) = d_qkv @ w_qkv^T
            for row in 0..n {
                for col in 0..3 * d {
                    let dv = d_qkv.data[row * 3 * d + col];
                    for c in 0..d {
                        let xv = cache.normed1.data[row * d + c];
                        lg.w_qkv.add(c, col, xv * dv);
                    }
                }
            }
            let mut d_x_in = Mat::zeros(n, d);
            for row in 0..n {
                for c in 0..d {
                    let mut acc = 0.0;
                    for col in 0..3 * d {
                        acc += d_qkv.data[row * 3 * d + col] * lay.w_qkv.get(c, col);
                    }
                    d_x_in.data[row * d + c] = acc;
                }
            }

            // 8) norm1 backward -> new dx (grad wrt embedding output) and g_norm1

            for row in 0..n {
                let inv = cache.inv1[row];
                let dy: Vec<f32> = (0..d).map(|c| d_x_in.data[row * d + c]).collect();
                let raw: Vec<f32> = cache.x_in.data[row * d..(row + 1) * d].to_vec();
                let mut dx_row = vec![0.0f32; d];
                Self::rmsnorm_row_bwd(&raw, &lay.norm1, &dy, inv, d, &mut dx_row, &mut lg.norm1);
                // Residual: grad wrt block input = grad wrt post_attn (identity
                // residual) + norm1-path grad.
                for c in 0..d {
                    dx.data[row * d + c] = d_post_attn.data[row * d + c] + dx_row[c];
                }
            }
        }

        // ---- embedding grads ----
        // wte is TIED: used as both input embedding and output softmax head.
        // Two gradient paths contribute to g_wte:
        //   1. input path:  g_wte[id] += dx[row]          (for each token row)
        //   2. output path: g_wte[v]   += d_logits[row,v] * h_normed[row]
        // The output path was previously missing, so tied-embedding rows not
        // present in the batch got no gradient.
        //
        // Vision (VIS §5.5): image rows route to g_w_img instead of g_wte.
        match route {
            EmbedRoute::Text => {
                for (row, &id) in ids.iter().enumerate() {
                    for c in 0..d {
                        self.g_wte.add(id, c, dx.data[row * d + c]);
                    }
                }
            }
            EmbedRoute::Mixed { n_img, t, patches } => {
                let mut dx_img = Mat::zeros(l * n_img, d);
                for row in 0..n {
                    let seq = row / t;
                    let pos = row % t;
                    if pos < n_img {
                        let dst = seq * n_img + pos;
                        for c in 0..d {
                            dx_img.data[dst * d + c] = dx.data[row * d + c];
                        }
                    } else {
                        let id = ids[row];
                        for c in 0..d {
                            self.g_wte.add(id, c, dx.data[row * d + c]);
                        }
                    }
                }
                // dW_img += patches^T @ dx_img
                let dw = Mat::matmul(&patches.transpose(), &dx_img);
                if let Some(v) = self.vision.as_mut() {
                    v.g_w_img.add_mat(&dw);
                }
            }
        }
        for row in 0..n {
            for v in 0..vocab {
                let dl = d_logits.data[row * vocab + v];
                if dl == 0.0 {
                    continue;
                }
                for c in 0..d {
                    self.g_wte.add(v, c, dl * h_normed.data[row * d + c]);
                }
            }
        }

        loss
    }
}
#[cfg(test)]
mod tests {
    use super::{Config, Model};
    use crate::optimizer::AdamW;

    /// Gradient sanity: the model must be able to overfit a single sequence.
    /// If forward/backward math is correct, loss drops substantially within
    /// a few hundred AdamW steps.
    #[test]
    fn overfits_single_sequence() {
        let cfg = Config {
            vocab: 64,
            dim: 32,
            heads: 2,
            layers: 1,
            max_seq: 16,
            ffn_mult: 2,
        };
        let mut model = Model::new(&cfg);
        let mut opt = AdamW::new(3e-3, 0.0);

        let pattern: Vec<usize> = (0..16).map(|i| (i * 7 + 3) % 64).collect();
        let ids = pattern.clone();
        let mut targets = pattern.clone();
        targets.push(pattern[15]);

        let first = model.forward_backward(&ids, &targets);
        let mut last = first;
        for step in 0..1500 {
            model.zero_grads();
            last = model.forward_backward(&ids, &targets);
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
            if step % 100 == 0 {
                eprintln!("step {step}: loss {last:.4}");
            }
        }
        eprintln!("first {first:.4} -> last {last:.4}");
        // Gradient correctness check: loss must decrease substantially.
        // (Not a tight threshold - this validates the backward pass, not
        // convergence quality.)
        assert!(
            last < first - 1.0,
            "loss did not drop enough: {first} -> {last}"
        );
    }
}
