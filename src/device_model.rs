// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! GPU training step: all parameters resident on device, whole forward and
//! backward chained through the verified kernels in `cuda::kernels`.
//!
//! Mirrors `Model::forward_backward` in model.rs exactly - same math, layout,
//! and scaling (loss divided by n rows). The CPU implementation remains the
//! oracle; `tests/gpu_step.rs` compares the two on tiny configs.

use cuda::kernels::{AdamW, Attention, MatmulEx, RmsNorm, Rope, Softmax, Support, SwiGlu};
use cuda::{Device, GpuBuffer};

use crate::model::{Config, Model};
use crate::tensor::Mat;
use crate::vision::VisionSpec;

/// AdamW hyper-parameters (host side; the update itself runs on device).
#[derive(Debug, Clone, Copy)]
pub struct OptParams {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub step: u32,
    /// Total training steps (for the lr schedule). 0 = constant lr.
    pub total_steps: u32,
    /// Linear warmup steps from 0 -> lr.
    pub warmup_steps: u32,
}

impl Default for OptParams {
    fn default() -> Self {
        Self {
            lr: 3e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 0,
            total_steps: 0,
            warmup_steps: 0,
        }
    }
}

impl OptParams {
    /// Learning rate at the current step: linear warmup then cosine decay.
    ///
    /// A constant lr diverged in long runs: a d384/L6 run on 40 MB of Rust
    /// reached train loss 0.32 and val 4.71 by step 4500, then train loss
    /// spiked to 4.98 and validation degraded. The same instability shows up
    /// in any transformer past its sweet spot; warmup + decay is the standard
    /// fix and needs no extra kernel.
    fn lr_at(&self) -> f32 {
        let s = self.step as f32;
        if self.warmup_steps > 0 && s < self.warmup_steps as f32 {
            return self.lr * (s / self.warmup_steps as f32).max(0.05);
        }
        if self.total_steps > 0 {
            let span = (self.total_steps as f32 - self.warmup_steps as f32).max(1.0);
            let t = ((s - self.warmup_steps as f32) / span).clamp(0.0, 1.0);
            // cosine from 1.0 down to 0.1 (keep a small floor to keep learning)
            let frac = 0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
            return self.lr * frac;
        }
        self.lr
    }

    fn bias_corrections(&self) -> (f32, f32) {
        let bc1 = 1.0 - self.beta1.powi(self.step as i32);
        let bc2 = 1.0 - self.beta2.powi(self.step as i32);
        (bc1, bc2)
    }
}

/// One layer's parameters, gradients and AdamW moments (all on device).
pub struct DeviceLayer {
    pub w_qkv: GpuBuffer,
    pub w_o: GpuBuffer,
    pub norm1: GpuBuffer,
    pub w1: GpuBuffer,
    pub w3: GpuBuffer,
    pub w2: GpuBuffer,
    pub norm2: GpuBuffer,
    // gradients
    pub g_qkv: GpuBuffer,
    pub g_o: GpuBuffer,
    pub g_n1: GpuBuffer,
    pub g_w1: GpuBuffer,
    pub g_w3: GpuBuffer,
    pub g_w2: GpuBuffer,
    pub g_n2: GpuBuffer,
    // AdamW moments
    m_qkv: GpuBuffer,
    v_qkv: GpuBuffer,
    m_o: GpuBuffer,
    v_o: GpuBuffer,
    m_n1: GpuBuffer,
    v_n1: GpuBuffer,
    m_w1: GpuBuffer,
    v_w1: GpuBuffer,
    m_w3: GpuBuffer,
    v_w3: GpuBuffer,
    m_w2: GpuBuffer,
    v_w2: GpuBuffer,
    m_n2: GpuBuffer,
    v_n2: GpuBuffer,
}

/// Device-resident vision prefix projection (`design/llm8-vision-design.md` §6.2).
pub struct DeviceVision {
    pub spec: VisionSpec,
    pub w_img: GpuBuffer,
    pub g_w_img: GpuBuffer,
    m_w_img: GpuBuffer,
    v_w_img: GpuBuffer,
}

/// Device-resident model plus the kernels that operate on it.
pub struct DeviceModel {
    pub dev: Device,
    pub cfg: Config,
    pub wte: GpuBuffer,
    pub layers: Vec<DeviceLayer>,
    pub final_norm: GpuBuffer,
    pub g_wte: GpuBuffer,
    pub g_final_norm: GpuBuffer,
    /// Present when the CPU model carries a vision head.
    pub vision: Option<DeviceVision>,
    m_wte: GpuBuffer,
    v_wte: GpuBuffer,
    m_fn: GpuBuffer,
    v_fn: GpuBuffer,
    mm: MatmulEx,
    rms: RmsNorm,
    attn: Attention,
    softmax: Softmax,
    rope: Rope,
    swiglu: SwiGlu,
    aw: AdamW,
    sup: Support,
}

/// Borrowed inputs needed for the vision prefix gradient inside the core.
struct VisionBackward<'a> {
    patches: &'a Mat,
    d_patches: &'a GpuBuffer,
    n_img: usize,
    pd: usize,
}

impl DeviceModel {
    /// Build from a CPU model, copying every weight to the device.
    pub fn from_cpu(cpu: &Model) -> Result<Self, String> {
        let mut dev = Device::new()?;
        let cfg = cpu.cfg.clone();
        let d = cfg.dim;
        let f = d * cfg.ffn_mult;
        let v = cfg.vocab;

        let mm = MatmulEx::new(&mut dev)?;
        let rms = RmsNorm::new(&mut dev)?;
        let attn = Attention::new(&mut dev)?;
        let softmax = Softmax::new(&mut dev)?;
        let rope = Rope::new(&mut dev)?;
        let swiglu = SwiGlu::new(&mut dev)?;
        let aw = AdamW::new(&mut dev)?;
        let sup = Support::new(&mut dev)?;

        let mut layers = Vec::with_capacity(cfg.layers);
        for lp in &cpu.params {
            layers.push(DeviceLayer {
                w_qkv: GpuBuffer::from_slice(&dev, &lp.w_qkv.data)?,
                w_o: GpuBuffer::from_slice(&dev, &lp.w_o.data)?,
                norm1: GpuBuffer::from_slice(&dev, &lp.norm1)?,
                w1: GpuBuffer::from_slice(&dev, &lp.w1.data)?,
                w3: GpuBuffer::from_slice(&dev, &lp.w3.data)?,
                w2: GpuBuffer::from_slice(&dev, &lp.w2.data)?,
                norm2: GpuBuffer::from_slice(&dev, &lp.norm2)?,
                g_qkv: GpuBuffer::zeros(&dev, d * 3 * d)?,
                g_o: GpuBuffer::zeros(&dev, d * d)?,
                g_n1: GpuBuffer::zeros(&dev, d)?,
                g_w1: GpuBuffer::zeros(&dev, d * f)?,
                g_w3: GpuBuffer::zeros(&dev, d * f)?,
                g_w2: GpuBuffer::zeros(&dev, f * d)?,
                g_n2: GpuBuffer::zeros(&dev, d)?,
                m_qkv: GpuBuffer::zeros(&dev, d * 3 * d)?,
                v_qkv: GpuBuffer::zeros(&dev, d * 3 * d)?,
                m_o: GpuBuffer::zeros(&dev, d * d)?,
                v_o: GpuBuffer::zeros(&dev, d * d)?,
                m_n1: GpuBuffer::zeros(&dev, d)?,
                v_n1: GpuBuffer::zeros(&dev, d)?,
                m_w1: GpuBuffer::zeros(&dev, d * f)?,
                v_w1: GpuBuffer::zeros(&dev, d * f)?,
                m_w3: GpuBuffer::zeros(&dev, d * f)?,
                v_w3: GpuBuffer::zeros(&dev, d * f)?,
                m_w2: GpuBuffer::zeros(&dev, f * d)?,
                v_w2: GpuBuffer::zeros(&dev, f * d)?,
                m_n2: GpuBuffer::zeros(&dev, d)?,
                v_n2: GpuBuffer::zeros(&dev, d)?,
            });
        }

        let vision = match cpu.vision.as_ref() {
            Some(vh) => {
                let n = vh.w_img.rows * vh.w_img.cols;
                Some(DeviceVision {
                    spec: vh.spec,
                    w_img: GpuBuffer::from_slice(&dev, &vh.w_img.data)?,
                    g_w_img: GpuBuffer::zeros(&dev, n)?,
                    m_w_img: GpuBuffer::zeros(&dev, n)?,
                    v_w_img: GpuBuffer::zeros(&dev, n)?,
                })
            }
            None => None,
        };

        Ok(Self {
            cfg,
            wte: GpuBuffer::from_slice(&dev, &cpu.wte.data)?,
            layers,
            final_norm: GpuBuffer::from_slice(&dev, &cpu.final_norm)?,
            g_wte: GpuBuffer::zeros(&dev, v * d)?,
            g_final_norm: GpuBuffer::zeros(&dev, d)?,
            vision,
            m_wte: GpuBuffer::zeros(&dev, v * d)?,
            v_wte: GpuBuffer::zeros(&dev, v * d)?,
            m_fn: GpuBuffer::zeros(&dev, d)?,
            v_fn: GpuBuffer::zeros(&dev, d)?,
            mm,
            rms,
            attn,
            softmax,
            rope,
            swiglu,
            aw,
            sup,
            dev,
        })
    }

    /// Device-side copy. This used to download to host and re-upload, which
    /// forced a sync and moved the whole tensor over PCIe every call (3 per
    /// layer per step).
    fn clone_buf(&self, b: &GpuBuffer) -> Result<GpuBuffer, String> {
        let mut out = GpuBuffer::zeros(&self.dev, b.len())?;
        self.sup.copy(&self.dev, b, &mut out)?;
        Ok(out)
    }

    /// Forward + backward. Returns the mean cross-entropy loss; parameter
    /// gradients are left in the `g_*` buffers ready for `adamw_update`.
    pub fn forward_backward(&mut self, ids: &[usize], targets: &[usize]) -> Result<f32, String> {
        let cfg = self.cfg.clone();
        let t = cfg.max_seq;
        let d = cfg.dim;
        let ids_i32: Vec<i32> = ids.iter().map(|&v| v as i32).collect();
        let x = self.sup.gather(&self.dev, &self.wte, &ids_i32, d)?;
        let tgts: Vec<i32> = targets.iter().map(|&v| v as i32).collect();
        let n = ids.len();
        self.forward_backward_dense(x, &ids_i32, &tgts, n, t, n, None)
    }

    /// Device forward + backward with a vision prefix (VIS §6.2). `patches`
    /// is `[batch * n_img, patch_dim]`; rows with `pos < n_img` take their
    /// embedding from the patch projection, the rest from `wte`.
    pub fn forward_backward_vision(
        &mut self,
        ids: &[usize],
        targets: &[usize],
        patches: &Mat,
    ) -> Result<f32, String> {
        let cfg = self.cfg.clone();
        let t = cfg.max_seq;
        let d = cfg.dim;
        let batch = ids.len() / t;
        let spec = match self.vision.as_ref() {
            Some(v) => v.spec,
            None => return Err("forward_backward_vision: no vision head".into()),
        };
        let n_img = spec.n_img();
        let pd = spec.patch_dim();
        assert_eq!(patches.rows, batch * n_img, "vision: patch rows");
        assert_eq!(patches.cols, pd, "vision: patch_dim mismatch");

        let d_patches = GpuBuffer::from_slice(&self.dev, &patches.data)?;
        let prefix = self.mm.forward(
            &self.dev,
            &d_patches,
            &self.vision.as_ref().unwrap().w_img,
            batch * n_img,
            pd,
            d,
            false,
            false,
        )?;
        let ids_i32: Vec<i32> = ids.iter().map(|&v| v as i32).collect();
        let x = self.sup.gather_mixed(
            &self.dev,
            &self.wte,
            &ids_i32,
            &prefix,
            ids.len(),
            d,
            t,
            n_img,
        )?;
        // Ignored rows carry -1 on the device path (VIS §5.4).
        let tgts: Vec<i32> = targets
            .iter()
            .map(|&v| {
                if v == crate::vision::IGNORE_TARGET {
                    -1
                } else {
                    v as i32
                }
            })
            .collect();
        let count = tgts.iter().filter(|&&v| v >= 0).count();
        assert!(count > 0, "vision: no counted target rows");
        let n = ids.len();
        self.forward_backward_dense(
            x,
            &ids_i32,
            &tgts,
            n,
            t,
            count,
            Some(VisionBackward {
                patches,
                d_patches: &d_patches,
                n_img,
                pd,
            }),
        )
    }

    /// Device forward + backward taking raw pixels (VIS V-6): the patch rows
    /// are produced by the `patchify_rows` kernel instead of the host.
    pub fn forward_backward_vision_pixels(
        &mut self,
        ids: &[usize],
        targets: &[usize],
        pixels: &[f32],
    ) -> Result<f32, String> {
        let cfg = self.cfg.clone();
        let t = cfg.max_seq;
        let batch = ids.len() / t;
        let spec = match self.vision.as_ref() {
            Some(v) => v.spec,
            None => return Err("forward_backward_vision_pixels: no vision head".into()),
        };
        let d_pixels = GpuBuffer::from_slice(&self.dev, pixels)?;
        let d_patches = self.sup.patchify(
            &self.dev, &d_pixels, batch, spec.img_h, spec.img_w, spec.img_c, spec.patch,
        )?;
        let patches_host = d_patches.to_vec(&self.dev)?;
        let patches = Mat {
            rows: batch * spec.n_img(),
            cols: spec.patch_dim(),
            data: patches_host,
        };
        // Keep the device-side patch buffer for the backward matmul; the
        // host Mat is only needed for the generic entry point.
        let _ = &patches;
        self.forward_backward_vision_with_buf(ids, targets, &d_patches, &patches, spec)
    }

    fn forward_backward_vision_with_buf(
        &mut self,
        ids: &[usize],
        targets: &[usize],
        d_patches: &GpuBuffer,
        patches: &Mat,
        spec: VisionSpec,
    ) -> Result<f32, String> {
        let cfg = self.cfg.clone();
        let t = cfg.max_seq;
        let d = cfg.dim;
        let batch = ids.len() / t;
        let n_img = spec.n_img();
        let pd = spec.patch_dim();

        let prefix = self.mm.forward(
            &self.dev,
            d_patches,
            &self.vision.as_ref().unwrap().w_img,
            batch * n_img,
            pd,
            d,
            false,
            false,
        )?;
        let ids_i32: Vec<i32> = ids.iter().map(|&v| v as i32).collect();
        let x = self.sup.gather_mixed(
            &self.dev,
            &self.wte,
            &ids_i32,
            &prefix,
            ids.len(),
            d,
            t,
            n_img,
        )?;
        let tgts: Vec<i32> = targets
            .iter()
            .map(|&v| {
                if v == crate::vision::IGNORE_TARGET {
                    -1
                } else {
                    v as i32
                }
            })
            .collect();
        let count = tgts.iter().filter(|&&v| v >= 0).count();
        assert!(count > 0, "vision: no counted target rows");
        let n = ids.len();
        self.forward_backward_dense(
            x,
            &ids_i32,
            &tgts,
            n,
            t,
            count,
            Some(VisionBackward {
                patches,
                d_patches,
                n_img,
                pd,
            }),
        )
    }

    /// Shared device forward + backward core. `count` is the number of
    /// counted target rows (`tgts[v] < 0` rows are ignored); `vision` is
    /// present when the input had an image prefix.
    #[allow(clippy::too_many_arguments)]
    fn forward_backward_dense(
        &mut self,
        x: GpuBuffer,
        ids_i32: &[i32],
        tgts: &[i32],
        n: usize,
        t: usize,
        count: usize,
        vision: Option<VisionBackward<'_>>,
    ) -> Result<f32, String> {
        let cfg = self.cfg.clone();
        let (d, h, f, vocab) = (cfg.dim, cfg.heads, cfg.dim * cfg.ffn_mult, cfg.vocab);
        let hd = d / h;
        let l = n / t;
        let eps = 1e-5f32;
        let dev = &self.dev;
        let mut x = x;

        struct Cache {
            x_in: GpuBuffer,
            normed1: GpuBuffer,
            qkv: GpuBuffer,
            attn_out: GpuBuffer,
            post_attn: GpuBuffer,
            normed2: GpuBuffer,
            gate: GpuBuffer,
            up: GpuBuffer,
            act: GpuBuffer,
        }
        let mut caches: Vec<Cache> = Vec::with_capacity(cfg.layers);

        for li in 0..cfg.layers {
            let x_in = self.clone_buf(&x)?;
            let normed1 = self
                .rms
                .forward(dev, &x, &self.layers[li].norm1, n, d, eps)?;
            let mut qkv = self.mm.forward(
                dev,
                &normed1,
                &self.layers[li].w_qkv,
                n,
                d,
                3 * d,
                false,
                false,
            )?;
            self.rope.forward_qkv(dev, &mut qkv, n, h, hd, t)?;

            let n_img_prefix = vision.as_ref().map(|v| v.n_img).unwrap_or(0);
            let attn_out = self
                .attn
                .forward_prefix(dev, &qkv, l, t, h, hd, n_img_prefix)?;
            let proj =
                self.mm
                    .forward(dev, &attn_out, &self.layers[li].w_o, n, d, d, false, false)?;
            let mut post_attn = self.clone_buf(&x)?;
            self.sup.add(dev, &mut post_attn, &proj)?;

            let normed2 = self
                .rms
                .forward(dev, &post_attn, &self.layers[li].norm2, n, d, eps)?;
            let gate =
                self.mm
                    .forward(dev, &normed2, &self.layers[li].w1, n, d, f, false, false)?;
            let up = self
                .mm
                .forward(dev, &normed2, &self.layers[li].w3, n, d, f, false, false)?;
            let act = self.swiglu.forward(dev, &gate, &up)?;
            let down = self
                .mm
                .forward(dev, &act, &self.layers[li].w2, n, f, d, false, false)?;
            let mut x_next = self.clone_buf(&post_attn)?;
            self.sup.add(dev, &mut x_next, &down)?;

            caches.push(Cache {
                x_in,
                normed1,
                qkv,
                attn_out,
                post_attn,
                normed2,
                gate,
                up,
                act,
            });
            x = x_next;
        }

        let h_final = self.rms.forward(dev, &x, &self.final_norm, n, d, eps)?;
        // tied head: logits = h @ wte^T
        let logits = self
            .mm
            .forward(dev, &h_final, &self.wte, n, d, vocab, false, true)?;

        // Loss is summed on device; only a single scalar comes back to host.
        // (Downloading the whole [n, vocab] logits matrix every step forced a
        // sync and moved ~6 MB over PCIe at this config.)
        let mut loss_sum = GpuBuffer::zeros(dev, 1)?;
        self.sup
            .ce_loss_sum_ign(dev, &logits, tgts, &mut loss_sum, n, vocab)?;
        let loss_host = loss_sum.to_vec(dev)?;
        let loss = loss_host[0] / count as f32;

        let mut d_logits = GpuBuffer::zeros(dev, n * vocab)?;
        self.sup.ce_dlogits_ign(
            dev,
            &logits,
            tgts,
            &mut d_logits,
            n,
            vocab,
            1.0 / count as f32,
        )?;

        // output-head path for g_wte: d_logits^T @ h_final -> [vocab, d]
        self.g_wte = self
            .mm
            .forward(dev, &d_logits, &h_final, vocab, n, d, true, false)?;
        // dh = d_logits @ wte -> [n, d]
        let dh = self
            .mm
            .forward(dev, &d_logits, &self.wte, n, vocab, d, false, false)?;

        // rmsnorm_backward atomicAdds into dg, so the gradient buffer must start
        // at zero each step. A persistent buffer that is never zeroed made
        // g_final_norm grow without bound and caused validation loss to
        // oscillate upward after a few hundred steps.
        let mut dx = GpuBuffer::zeros(dev, n * d)?;
        let mut g_final_norm = GpuBuffer::zeros(dev, d)?;
        self.sup.rmsnorm_backward(
            dev,
            &x,
            &self.final_norm,
            &dh,
            &mut dx,
            &mut g_final_norm,
            n,
            d,
            eps,
        )?;
        self.g_final_norm = g_final_norm;

        for li in (0..cfg.layers).rev() {
            let c = &caches[li];
            // --- FFN ---
            // down = act @ w2
            let g_w2 = self.mm.forward(dev, &c.act, &dx, f, n, d, true, false)?;
            let d_act = self
                .mm
                .forward(dev, &dx, &self.layers[li].w2, n, d, f, false, true)?;
            let mut d_gate = GpuBuffer::zeros(dev, n * f)?;
            let mut d_up = GpuBuffer::zeros(dev, n * f)?;
            self.sup
                .swiglu_backward(dev, &c.gate, &c.up, &d_act, &mut d_gate, &mut d_up)?;
            let g_w1 = self
                .mm
                .forward(dev, &c.normed2, &d_gate, d, n, f, true, false)?;
            let g_w3 = self
                .mm
                .forward(dev, &c.normed2, &d_up, d, n, f, true, false)?;
            let d_n2a = self
                .mm
                .forward(dev, &d_gate, &self.layers[li].w1, n, f, d, false, true)?;
            let d_n2b = self
                .mm
                .forward(dev, &d_up, &self.layers[li].w3, n, f, d, false, true)?;
            let mut d_normed2 = d_n2a;
            self.sup.add(dev, &mut d_normed2, &d_n2b)?;

            // norm2 backward -> d_post (+ residual)
            let mut d_post = GpuBuffer::zeros(dev, n * d)?;
            let mut g_n2 = GpuBuffer::zeros(dev, d)?;
            self.sup.rmsnorm_backward(
                dev,
                &c.post_attn,
                &self.layers[li].norm2,
                &d_normed2,
                &mut d_post,
                &mut g_n2,
                n,
                d,
                eps,
            )?;
            self.layers[li].g_n2 = g_n2;
            self.sup.add(dev, &mut d_post, &dx)?;

            // --- attention out proj ---
            let g_w_o = self
                .mm
                .forward(dev, &c.attn_out, &d_post, d, n, d, true, false)?;
            let mut d_qkv = GpuBuffer::zeros(dev, n * 3 * d)?;
            let d_attn =
                self.mm
                    .forward(dev, &d_post, &self.layers[li].w_o, n, d, d, false, true)?;
            let n_img_prefix = vision.as_ref().map(|v| v.n_img).unwrap_or(0);
            self.attn.backward_prefix(
                dev,
                &d_attn,
                &c.qkv,
                &mut d_qkv,
                l,
                t,
                h,
                hd,
                n_img_prefix,
            )?;
            self.rope.backward_qkv(dev, &mut d_qkv, n, h, hd, t)?;

            // --- qkv proj / norm1 ---
            let g_qkv = self
                .mm
                .forward(dev, &c.normed1, &d_qkv, d, n, 3 * d, true, false)?;
            let d_normed1 = self.mm.forward(
                dev,
                &d_qkv,
                &self.layers[li].w_qkv,
                n,
                3 * d,
                d,
                false,
                true,
            )?;
            let mut dx_new = GpuBuffer::zeros(dev, n * d)?;
            let mut g_n1 = GpuBuffer::zeros(dev, d)?;
            self.sup.rmsnorm_backward(
                dev,
                &c.x_in,
                &self.layers[li].norm1,
                &d_normed1,
                &mut dx_new,
                &mut g_n1,
                n,
                d,
                eps,
            )?;
            self.layers[li].g_n1 = g_n1;
            self.sup.add(dev, &mut dx_new, &d_post)?;
            dx = dx_new;

            // store this layer's weight grads
            self.layers[li].g_qkv = g_qkv;
            self.layers[li].g_o = g_w_o;
            self.layers[li].g_w1 = g_w1;
            self.layers[li].g_w3 = g_w3;
            self.layers[li].g_w2 = g_w2;
        }

        // input-embedding path. With a vision prefix, image rows route to
        // g_w_img instead of g_wte (VIS §5.5, §6.2).
        match vision {
            None => {
                self.sup
                    .scatter_add(dev, &dx, ids_i32, &mut self.g_wte, d)?;
            }
            Some(vb) => {
                self.sup
                    .scatter_mixed(dev, &dx, ids_i32, &mut self.g_wte, n, d, t, vb.n_img)?;
                // dW_img = patches^T @ dx_img
                let dx_img = self.sup.collect_prefix_rows(dev, &dx, n, d, t, vb.n_img)?;
                let n_img_rows = (n / t) * vb.n_img;
                let g_w_img = self.mm.forward(
                    dev,
                    vb.d_patches,
                    &dx_img,
                    vb.pd,
                    n_img_rows,
                    d,
                    true,
                    false,
                )?;
                if let Some(v) = self.vision.as_mut() {
                    v.g_w_img = g_w_img;
                }
                let _ = vb.patches;
            }
        }

        Ok(loss)
    }

    /// One AdamW update from the gradients currently in `g_*` buffers.
    pub fn adamw_update(&mut self, opt: &mut OptParams) -> Result<(), String> {
        opt.step += 1;
        let (bc1, bc2) = opt.bias_corrections();
        let (lr, b1, b2, eps, wd) = (opt.lr_at(), opt.beta1, opt.beta2, opt.eps, opt.weight_decay);
        let dev = &self.dev;

        // wte
        self.aw.step(
            dev,
            &mut self.wte,
            &self.g_wte,
            &mut self.m_wte,
            &mut self.v_wte,
            lr,
            b1,
            b2,
            eps,
            wd,
            bc1,
            bc2,
        )?;
        // final norm
        self.aw.step(
            dev,
            &mut self.final_norm,
            &self.g_final_norm,
            &mut self.m_fn,
            &mut self.v_fn,
            lr,
            b1,
            b2,
            eps,
            wd,
            bc1,
            bc2,
        )?;

        // layers: split borrows so the kernel can read weights and grads while
        // mutating weights and moments.
        for l in self.layers.iter_mut() {
            Self::step_layer(&self.aw, dev, l, lr, b1, b2, eps, wd, bc1, bc2)?;
        }
        // vision prefix projection (VIS §6.2)
        if let Some(v) = self.vision.as_mut() {
            self.aw.step(
                dev,
                &mut v.w_img,
                &v.g_w_img,
                &mut v.m_w_img,
                &mut v.v_w_img,
                lr,
                b1,
                b2,
                eps,
                wd,
                bc1,
                bc2,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn step_layer(
        aw: &AdamW,
        dev: &Device,
        l: &mut DeviceLayer,
        lr: f32,
        b1: f32,
        b2: f32,
        eps: f32,
        wd: f32,
        bc1: f32,
        bc2: f32,
    ) -> Result<(), String> {
        aw.step(
            dev,
            &mut l.w_qkv,
            &l.g_qkv,
            &mut l.m_qkv,
            &mut l.v_qkv,
            lr,
            b1,
            b2,
            eps,
            wd,
            bc1,
            bc2,
        )?;
        aw.step(
            dev, &mut l.w_o, &l.g_o, &mut l.m_o, &mut l.v_o, lr, b1, b2, eps, wd, bc1, bc2,
        )?;
        aw.step(
            dev,
            &mut l.norm1,
            &l.g_n1,
            &mut l.m_n1,
            &mut l.v_n1,
            lr,
            b1,
            b2,
            eps,
            wd,
            bc1,
            bc2,
        )?;
        aw.step(
            dev,
            &mut l.w1,
            &l.g_w1,
            &mut l.m_w1,
            &mut l.v_w1,
            lr,
            b1,
            b2,
            eps,
            wd,
            bc1,
            bc2,
        )?;
        aw.step(
            dev,
            &mut l.w3,
            &l.g_w3,
            &mut l.m_w3,
            &mut l.v_w3,
            lr,
            b1,
            b2,
            eps,
            wd,
            bc1,
            bc2,
        )?;
        aw.step(
            dev,
            &mut l.w2,
            &l.g_w2,
            &mut l.m_w2,
            &mut l.v_w2,
            lr,
            b1,
            b2,
            eps,
            wd,
            bc1,
            bc2,
        )?;
        aw.step(
            dev,
            &mut l.norm2,
            &l.g_n2,
            &mut l.m_n2,
            &mut l.v_n2,
            lr,
            b1,
            b2,
            eps,
            wd,
            bc1,
            bc2,
        )?;
        Ok(())
    }

    /// Full training step: forward+backward, then AdamW.
    /// Held-out loss, computed on the device. Does not update parameters and
    /// does not require downloading weights to the CPU model.
    ///
    /// Reuses `forward_backward` (which leaves grads in `g_*`; the caller
    /// doesn't apply them). That is wasteful compared to a forward-only pass,
    /// but it is correct and already fast on GPU; a dedicated forward-only
    /// kernel path can replace it later.
    pub fn eval_loss(&mut self, ids: &[usize], targets: &[usize]) -> Result<f32, String> {
        self.forward_backward(ids, targets)
    }

    pub fn train_step(
        &mut self,
        ids: &[usize],
        targets: &[usize],
        opt: &mut OptParams,
    ) -> Result<f32, String> {
        let loss = self.forward_backward(ids, targets)?;
        self.adamw_update(opt)?;
        Ok(loss)
    }

    /// Full vision training step (VIS §6.2): prefix forward+backward, then
    /// AdamW including `w_img`.
    pub fn train_step_vision(
        &mut self,
        ids: &[usize],
        targets: &[usize],
        patches: &Mat,
        opt: &mut OptParams,
    ) -> Result<f32, String> {
        let loss = self.forward_backward_vision(ids, targets, patches)?;
        self.adamw_update(opt)?;
        Ok(loss)
    }

    /// Held-out vision loss (no parameter update).
    pub fn eval_loss_vision(
        &mut self,
        ids: &[usize],
        targets: &[usize],
        patches: &Mat,
    ) -> Result<f32, String> {
        self.forward_backward_vision(ids, targets, patches)
    }

    /// Full vision training step from raw pixels (VIS V-6): device patchify
    /// feeds the prefix projection, then AdamW including `w_img`.
    pub fn train_step_vision_pixels(
        &mut self,
        ids: &[usize],
        targets: &[usize],
        pixels: &[f32],
        opt: &mut OptParams,
    ) -> Result<f32, String> {
        let loss = self.forward_backward_vision_pixels(ids, targets, pixels)?;
        self.adamw_update(opt)?;
        Ok(loss)
    }

    /// Held-out vision loss from raw pixels (VIS V-6).
    pub fn eval_loss_vision_pixels(
        &mut self,
        ids: &[usize],
        targets: &[usize],
        pixels: &[f32],
    ) -> Result<f32, String> {
        self.forward_backward_vision_pixels(ids, targets, pixels)
    }

    /// Copy all parameters back to a CPU model.
    pub fn to_cpu(&self) -> Result<Model, String> {
        let mut cpu = Model::new(&self.cfg);
        cpu.wte.data = self.wte.to_vec(&self.dev)?;
        cpu.final_norm = self.final_norm.to_vec(&self.dev)?;
        if let Some(v) = self.vision.as_ref() {
            let mut head = crate::model::VisionHead {
                spec: v.spec,
                w_img: Mat::zeros(v.spec.patch_dim(), self.cfg.dim),
                g_w_img: crate::tensor::Grad::zeros(v.spec.patch_dim(), self.cfg.dim),
            };
            head.w_img.data = v.w_img.to_vec(&self.dev)?;
            cpu.vision = Some(head);
        }
        for (cl, dl) in cpu.params.iter_mut().zip(self.layers.iter()) {
            cl.w_qkv.data = dl.w_qkv.to_vec(&self.dev)?;
            cl.w_o.data = dl.w_o.to_vec(&self.dev)?;
            cl.norm1 = dl.norm1.to_vec(&self.dev)?;
            cl.w1.data = dl.w1.to_vec(&self.dev)?;
            cl.w3.data = dl.w3.to_vec(&self.dev)?;
            cl.w2.data = dl.w2.to_vec(&self.dev)?;
            cl.norm2 = dl.norm2.to_vec(&self.dev)?;
        }
        Ok(cpu)
    }
}
