// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! Inference: load a checkpoint, run forward-only, sample tokens.
//!
//! This mirrors the forward half of `Model::forward_backward` exactly (RMSNorm,
//! RoPE, causal attention, SwiGLU, tied head) but keeps no caches and takes a
//! single token of context at a time, which is all generation needs.

use std::fs;
use std::path::Path;

use crate::model::{Config, Model};
use crate::tensor::Mat;
use crate::tokenizer::Tokenizer;
use crate::vision::VisionSpec;

/// Read the `config.txt` written at train time.
pub fn read_config(dir: &Path) -> std::io::Result<Config> {
    let text = fs::read_to_string(dir.join("config.txt"))?;
    let mut cfg = Config::default();
    for line in text.lines() {
        for kv in line.split_whitespace() {
            let Some((k, v)) = kv.split_once('=') else {
                continue;
            };
            let n: usize = v.parse().unwrap_or(0);
            match k {
                "vocab" => cfg.vocab = n,
                "dim" => cfg.dim = n,
                "heads" => cfg.heads = n,
                "layers" => cfg.layers = n,
                "max_seq" => cfg.max_seq = n,
                "ffn_mult" => cfg.ffn_mult = n,
                _ => {}
            }
        }
    }
    Ok(cfg)
}

/// Read the vision geometry from `config.txt` when the run was a vision run
/// (`design/llm8-vision-design.md` §4.5).
pub fn read_vision_spec(dir: &Path) -> std::io::Result<Option<VisionSpec>> {
    let text = fs::read_to_string(dir.join("config.txt"))?;
    let mut on = 0usize;
    let (mut h, mut w, mut c, mut p) = (0usize, 0usize, 0usize, 0usize);
    for line in text.lines() {
        for kv in line.split_whitespace() {
            let Some((k, v)) = kv.split_once('=') else {
                continue;
            };
            let n: usize = v.parse().unwrap_or(0);
            match k {
                "vision" => on = n,
                "img_h" => h = n,
                "img_w" => w = n,
                "img_c" => c = n,
                "patch" => p = n,
                _ => {}
            }
        }
    }
    if on == 1 {
        let spec = VisionSpec {
            img_h: h,
            img_w: w,
            img_c: c,
            patch: p,
        };
        spec.validate()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        Ok(Some(spec))
    } else {
        Ok(None)
    }
}

/// Rebuild the tokenizer from the binary `tokenizer.bin` written at train time.
pub fn read_tokenizer(dir: &Path) -> std::io::Result<Tokenizer> {
    Tokenizer::load(dir)
}

/// Read back the weights saved by `save_model` in train.rs.
pub fn load_model(dir: &Path) -> std::io::Result<Model> {
    let cfg = read_config(dir)?;
    let buf = fs::read(dir.join("weights.bin"))?;
    let mut off = 0usize;
    let mut cur = match read_vision_spec(dir)? {
        Some(spec) => Model::new_with_vision(&cfg, spec),
        None => Model::new(&cfg),
    };

    // header: read the w_img presence flag instead of blindly skipping
    off += 4 * 3;
    let w_img_present = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) != 0;
    off += 4;
    if w_img_present && cur.vision.is_none() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "weights.bin carries w_img but config.txt has no vision geometry",
        ));
    }

    cur.wte.data = read_f32s(&buf, &mut off);
    for lp in cur.params.iter_mut() {
        lp.w_qkv.data = read_f32s(&buf, &mut off);
        lp.w_o.data = read_f32s(&buf, &mut off);
        lp.norm1 = read_f32s(&buf, &mut off);
        lp.w1.data = read_f32s(&buf, &mut off);
        lp.w3.data = read_f32s(&buf, &mut off);
        lp.w2.data = read_f32s(&buf, &mut off);
        lp.norm2 = read_f32s(&buf, &mut off);
    }
    cur.final_norm = read_f32s(&buf, &mut off);
    if w_img_present {
        if let Some(v) = cur.vision.as_mut() {
            v.w_img.data = read_f32s(&buf, &mut off);
        }
    }
    Ok(cur)
}

fn read_f32s(buf: &[u8], off: &mut usize) -> Vec<f32> {
    let len = u64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap()) as usize;
    *off += 8;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let b = &buf[*off + i * 4..*off + i * 4 + 4];
        out.push(f32::from_le_bytes(b.try_into().unwrap()));
    }
    *off += len * 4;
    out
}

impl Model {
    /// Forward one full sequence of token ids and return the logits
    /// **for the last position only** (`[vocab]`).
    ///
    /// `ids` must be non-empty and at most `cfg.max_seq` long; if it is longer
    /// the tail window is used so generation can continue indefinitely.
    pub fn logits_last(&self, ids: &[usize]) -> Vec<f32> {
        let d = self.cfg.dim;
        let t = self.cfg.max_seq;
        let start = ids.len().saturating_sub(t);
        let ids = &ids[start..];
        assert!(!ids.is_empty(), "logits_last: empty context");
        let mut x = Mat::zeros(ids.len(), d);
        for (row, &id) in ids.iter().enumerate() {
            for c in 0..d {
                x.data[row * d + c] = self.wte.get(id, c);
            }
        }
        self.logits_last_emb(&x, 0)
    }

    /// Vision prefix inference (VIS §5.6): `prefix` is `[n_img, dim]` and is
    /// placed at positions `0..n_img`; `ids` follow. If the combined length
    /// exceeds `max_seq`, the tail window is used, same as `logits_last`.
    pub fn logits_last_prefix(&self, prefix: &Mat, ids: &[usize]) -> Vec<f32> {
        let d = self.cfg.dim;
        let t = self.cfg.max_seq;
        let total = prefix.rows + ids.len();
        assert!(total > 0, "logits_last_prefix: empty context");
        assert_eq!(prefix.cols, d, "logits_last_prefix: prefix cols");
        let start = total.saturating_sub(t);
        let n = total - start;
        let mut x = Mat::zeros(n, d);
        let mut n_img = 0usize;
        for row in start..total {
            if row < prefix.rows {
                // Prefix rows visible in the window keep the prefix mask;
                // once the window has cropped past them there is no prefix.
                n_img += 1;
                for c in 0..d {
                    x.data[(row - start) * d + c] = prefix.data[row * d + c];
                }
            } else {
                let id = ids[row - prefix.rows];
                for c in 0..d {
                    x.data[(row - start) * d + c] = self.wte.get(id, c);
                }
            }
        }
        self.logits_last_emb(&x, n_img)
    }

    /// Dense forward from precomputed row embeddings, logits for the last row.
    /// `n_img` is the number of prefix rows at the start of the window
    /// (VIS V-5); 0 is plain causal attention.
    pub fn logits_last_emb(&self, x_emb: &Mat, n_img: usize) -> Vec<f32> {
        let d = self.cfg.dim;
        let h = self.cfg.heads;
        let hd = d / h;
        let f = d * self.cfg.ffn_mult;
        let eps = 1e-5;
        let scale = 1.0 / (hd as f32).sqrt();
        let n = x_emb.rows;
        assert!(n > 0, "logits_last_emb: empty context");
        let mut x = x_emb.clone();

        // ---- transformer blocks ----
        for li in 0..self.cfg.layers {
            let lay = &self.params[li];

            // norm1
            let mut normed1 = Mat::zeros(n, d);
            for row in 0..n {
                let mut v: Vec<f32> = x.data[row * d..(row + 1) * d].to_vec();
                Self::rmsnorm_row(&mut v, &lay.norm1, eps);
                normed1.data[row * d..(row + 1) * d].copy_from_slice(&v);
            }

            // qkv + rope
            let mut qkv = Mat::matmul(&normed1, &lay.w_qkv);
            for pos in 0..n {
                for head in 0..h {
                    let base = head * hd;
                    let mut qv: Vec<f32> =
                        qkv.data[pos * 3 * d + base..pos * 3 * d + base + hd].to_vec();
                    self.rope.apply(&mut qv, pos);
                    let mut kv: Vec<f32> =
                        qkv.data[pos * 3 * d + d + base..pos * 3 * d + d + base + hd].to_vec();
                    self.rope.apply(&mut kv, pos);
                    qkv.data[pos * 3 * d + base..pos * 3 * d + base + hd].copy_from_slice(&qv);
                    qkv.data[pos * 3 * d + d + base..pos * 3 * d + d + base + hd]
                        .copy_from_slice(&kv);
                }
            }

            // causal attention
            let mut attn_out = Mat::zeros(n, d);
            for head in 0..h {
                let base = head * hd;
                for i in 0..n {
                    // prefix mask (VIS V-5): image rows see every prefix row
                    let lim = if n_img > 0 && i < n_img { n_img - 1 } else { i };
                    let mut logits = vec![0.0f32; n];
                    for j in 0..=lim {
                        let mut dot = 0.0;
                        for c in 0..hd {
                            dot +=
                                qkv.data[i * 3 * d + base + c] * qkv.data[j * 3 * d + d + base + c];
                        }
                        logits[j] = dot * scale;
                    }
                    let mx = logits[..=lim]
                        .iter()
                        .cloned()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0;
                    for v in logits[..=lim].iter_mut() {
                        *v = (*v - mx).exp();
                        sum += *v;
                    }
                    let inv = 1.0 / sum;
                    for c in 0..hd {
                        let mut acc = 0.0;
                        for j in 0..=lim {
                            acc += logits[j] * qkv.data[j * 3 * d + 2 * d + base + c];
                        }
                        attn_out.data[i * d + base + c] = acc * inv;
                    }
                }
            }

            // out proj + residual
            let proj = Mat::matmul(&attn_out, &lay.w_o);
            let mut post_attn = Mat::zeros(n, d);
            for row in 0..n {
                for c in 0..d {
                    post_attn.data[row * d + c] = x.data[row * d + c] + proj.data[row * d + c];
                }
            }

            // norm2 + swiglu ffn + residual
            let mut normed2 = Mat::zeros(n, d);
            for row in 0..n {
                let mut v: Vec<f32> = post_attn.data[row * d..(row + 1) * d].to_vec();
                Self::rmsnorm_row(&mut v, &lay.norm2, eps);
                normed2.data[row * d..(row + 1) * d].copy_from_slice(&v);
            }
            let gate = Mat::matmul(&normed2, &lay.w1);
            let up = Mat::matmul(&normed2, &lay.w3);
            let mut act = Mat::zeros(n, f);
            for k in 0..gate.data.len() {
                act.data[k] = silu(gate.data[k]) * up.data[k];
            }
            let down = Mat::matmul(&act, &lay.w2);
            for row in 0..n {
                for c in 0..d {
                    x.data[row * d + c] = post_attn.data[row * d + c] + down.data[row * d + c];
                }
            }
        }

        // ---- final norm on last row ----
        let last = n - 1;
        let mut hvec: Vec<f32> = x.data[last * d..(last + 1) * d].to_vec();
        Self::rmsnorm_row(&mut hvec, &self.final_norm, eps);

        // ---- tied head: logits = h @ wte^T ----
        let mut logits = vec![0.0f32; self.cfg.vocab];
        for v in 0..self.cfg.vocab {
            let mut dot = 0.0;
            for c in 0..d {
                dot += hvec[c] * self.wte.get(v, c);
            }
            logits[v] = dot;
        }
        logits
    }

    /// Generate `max_new` tokens after `prompt_ids`, sampling from the
    /// temperature/top-k filtered distribution. Returns only the new ids.
    pub fn generate(
        &self,
        prompt_ids: &[usize],
        max_new: usize,
        temperature: f32,
        top_k: usize,
        repetition_penalty: f32,
        seed: u64,
    ) -> Vec<usize> {
        let mut ctx: Vec<usize> = if prompt_ids.is_empty() {
            vec![0] // BOS
        } else {
            prompt_ids.to_vec()
        };
        let mut out = Vec::with_capacity(max_new);
        let mut rng = XorShift::new(seed);

        for _ in 0..max_new {
            let mut logits = self.logits_last(&ctx);
            // Repetition penalty over the last 64 generated tokens: divide the
            // logits of already-seen tokens. Without this the model loops on
            // one field (`pub span: Span, pub span: Span, ...`).
            if repetition_penalty > 1.0 && !out.is_empty() {
                let start = out.len().saturating_sub(64);
                for &tok in &out[start..] {
                    if tok < logits.len() {
                        let l = logits[tok];
                        logits[tok] = if l > 0.0 {
                            l / repetition_penalty
                        } else {
                            l * repetition_penalty
                        };
                    }
                }
            }
            let next = sample(&logits, temperature, top_k, &mut rng);
            out.push(next);
            ctx.push(next);
            // keep the context window bounded
            if ctx.len() > self.cfg.max_seq {
                let drop = ctx.len() - self.cfg.max_seq;
                ctx.drain(0..drop);
            }
        }
        out
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Temperature + top-k sampling with a deterministic RNG (no external deps).
pub fn sample_pub(logits: &[f32], temperature: f32, top_k: usize, rng: &mut XorShift) -> usize {
    sample(logits, temperature, top_k, rng)
}

fn sample(logits: &[f32], temperature: f32, top_k: usize, rng: &mut XorShift) -> usize {
    let temp = temperature.max(1e-4);

    // top-k: keep the k largest by logit
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let k = top_k.clamp(1, logits.len());
    idx.truncate(k);

    // softmax over the kept set
    let mx = idx
        .iter()
        .map(|&i| logits[i])
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = idx
        .iter()
        .map(|&i| ((logits[i] - mx) / temp).exp())
        .collect();
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() {
        *p /= sum;
    }

    // sample
    let r: f32 = rng.next_f32();
    let mut acc = 0.0;
    for (n, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            return idx[n];
        }
    }
    *idx.last().unwrap()
}

/// Tiny deterministic RNG (xorshift64*) so generation is reproducible.
pub struct XorShift {
    state: u64,
}

impl XorShift {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E3779B97F4A7C15 } else { seed },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 11) as f32 / (1u64 << 53) as f32
    }
}
