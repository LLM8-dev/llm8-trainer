// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! Training loop: load corpus, train BPE tokenizer, pack tokens into
//! sequences, run forward/backward + AdamW, checkpoint weights.
//!
//! CLI:
//!   trainer --config seeds/model.toml --data data/smoke.txt \
//!           --out models/smoke --steps 10 [--batch 4] [--vocab 4096]

use std::fs;
use std::path::Path;

use crate::model::{Config, Model};
use crate::optimizer::AdamW;
use crate::tensor::Mat;
use crate::tokenizer::Tokenizer;
use crate::vision::{make_batch, read_dataset, VisionSpec};

pub fn run() {
    let args: Vec<String> = std::env::args().collect();
    let mut data_path = String::from("data/smoke.txt");
    let mut out_dir = String::from("models/smoke");
    let mut steps = 1000usize;
    let mut batch = 4usize;
    let mut vocab_target = 4096usize;
    let mut lr = 3e-4f32;
    let wd = 0.01f32;
    let mut dim: usize = 256;
    let mut heads: usize = 4;
    let mut layers: usize = 4;
    let mut max_seq: usize = 256;
    let mut use_gpu = false;
    let mut val_every = 100usize;
    let mut val_frac = 0.02f32;
    // BPE statistics converge on a prefix of the corpus. Training the tokenizer
    // on the whole thing is O(merges * corpus) and dominates wall-clock time on
    // large corpora, so cap it (sentencepiece does the same).
    let mut tok_bytes = 8_000_000usize;
    // Vision dataset path (VIS §7.1). Empty means the text path.
    let mut vision_path = String::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => {
                i += 1;
                data_path = args[i].clone();
            }
            "--out" => {
                i += 1;
                out_dir = args[i].clone();
            }
            "--steps" => {
                i += 1;
                steps = args[i].parse().unwrap();
            }
            "--batch" => {
                i += 1;
                batch = args[i].parse().unwrap();
            }
            "--vocab" => {
                i += 1;
                vocab_target = args[i].parse().unwrap();
            }
            "--lr" => {
                i += 1;
                lr = args[i].parse().unwrap();
            }
            "--dim" => {
                i += 1;
                dim = args[i].parse().unwrap();
            }
            "--heads" => {
                i += 1;
                heads = args[i].parse().unwrap();
            }
            "--layers" => {
                i += 1;
                layers = args[i].parse().unwrap();
            }
            "--seq" => {
                i += 1;
                max_seq = args[i].parse().unwrap();
            }
            "--gpu" => use_gpu = true,
            "--val-every" => {
                i += 1;
                val_every = args[i].parse().unwrap();
            }
            "--val-frac" => {
                i += 1;
                val_frac = args[i].parse().unwrap();
            }
            "--tok-bytes" => {
                i += 1;
                tok_bytes = args[i].parse().unwrap();
            }
            "--vision" => {
                i += 1;
                vision_path = args[i].clone();
            }
            _ => {}
        }
        i += 1;
    }

    if !vision_path.is_empty() {
        run_vision(
            &vision_path,
            &out_dir,
            steps,
            batch,
            vocab_target,
            lr,
            wd,
            dim,
            heads,
            layers,
            max_seq,
            use_gpu,
            val_every,
            val_frac,
        );
        return;
    }

    eprintln!("loading corpus: {data_path}");
    let text =
        fs::read_to_string(&data_path).unwrap_or_else(|e| panic!("cannot read {data_path}: {e}"));
    eprintln!("corpus: {} bytes", text.len());

    eprintln!("training BPE tokenizer (target vocab {vocab_target})...");
    // Cap the sample: merges are byte-pair statistics and stabilise quickly.
    let tok_text: &str = if text.len() > tok_bytes {
        // cut at a char boundary so the slice is valid UTF-8
        let mut end = tok_bytes;
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        eprintln!(
            "  (sampling first {} MB of {} MB for BPE stats)",
            end / 1_000_000,
            text.len() / 1_000_000
        );
        &text[..end]
    } else {
        &text
    };
    let tok = Tokenizer::train(tok_text, vocab_target);
    eprintln!("tokenizer vocab: {}", tok.vocab_size);

    // Pack tokens into fixed-length sequences with BOS separation.
    let cfg = Config {
        vocab: tok.vocab_size + 1,
        dim,
        heads,
        layers,
        max_seq,
        ffn_mult: 4,
    };
    eprintln!(
        "model: d={} heads={} layers={} max_seq={} (~{}M params)",
        cfg.dim,
        cfg.heads,
        cfg.layers,
        cfg.max_seq,
        approx_params(&cfg) as f64 / 1e6
    );

    let mut all_tokens: Vec<usize> = Vec::new();
    for line in text.lines() {
        all_tokens.push(0); // BOS
        all_tokens.extend(tok.encode(line));
    }
    eprintln!("total tokens: {}", all_tokens.len());

    // Held-out validation split: the tail of the corpus is never trained on.
    // Without this we cannot distinguish learning from memorization.
    let split = ((all_tokens.len() as f32) * (1.0 - val_frac).clamp(0.5, 0.999)) as usize;
    let val_tokens: Vec<usize> = all_tokens.split_off(split);
    eprintln!(
        "train tokens: {}  val tokens: {}",
        all_tokens.len(),
        val_tokens.len()
    );

    let seq_len = cfg.max_seq;
    let n_seqs = all_tokens.len() / (seq_len * batch);
    if n_seqs == 0 {
        panic!("corpus too small for batch {batch} x seq {seq_len}");
    }
    eprintln!("sequences available: {n_seqs}");

    let mut model = Model::new(&cfg);
    let mut opt = AdamW::new(lr, wd);

    // GPU path: keep every parameter on the device and run the whole step
    // through the hand-written kernels. The CPU model above stays as the
    // destination for the final checkpoint (and as the reference used by tests).
    let mut gpu: Option<crate::device_model::DeviceModel> = if use_gpu {
        match crate::device_model::DeviceModel::from_cpu(&model) {
            Ok(g) => {
                let (free, _total) = g.dev.mem_info();
                eprintln!("gpu: {} ({} MiB free)", g.dev.name(), free / 1024 / 1024);
                Some(g)
            }
            Err(e) => {
                // Fail loudly rather than silently training ~140x slower.
                panic!("--gpu requested but CUDA is unavailable: {e}");
            }
        }
    } else {
        None
    };
    let mut gopt = crate::device_model::OptParams {
        lr,
        beta1: opt.beta1,
        beta2: opt.beta2,
        eps: opt.eps,
        weight_decay: wd,
        step: 0,
        total_steps: steps as u32,
        warmup_steps: (steps as u32 / 20).max(20),
    };

    // The corpus is ordered by source file (curated samples, then crates
    // alphabetically), so consecutive sequence slices come from very different
    // distributions. Sampling whole sequences in that order made batch loss
    // oscillate wildly (train loss 0.3 -> 5.0) and obscured real progress  -
    // what looked like an optimizer divergence was batch variance.
    //
    // Build one shuffled sequence order and cycle through it. Deterministic so
    // runs are reproducible, but each batch mixes code from many files.
    let seq_tokens = seq_len;
    // -1 so every sequence has a valid next-token at the end (base+p+1).
    let total_seqs = (all_tokens.len() - 1) / seq_tokens;
    let mut order: Vec<usize> = (0..total_seqs).collect();
    let mut rng_state = 0x9E3779B97F4A7C15u64;
    for i in (1..order.len()).rev() {
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        let r = (rng_state.wrapping_mul(0x2545F4914F6CDD1D) >> 33) as usize;
        let j = r % (i + 1);
        order.swap(i, j);
    }

    let start = std::time::Instant::now();
    for step in 0..steps {
        // pick `batch` shuffled sequences
        let mut ids = Vec::with_capacity(batch * seq_len);
        let mut targets = Vec::with_capacity(batch * seq_len);
        for r in 0..batch {
            let seq_idx = order[(step * batch + r) % total_seqs];
            let base = seq_idx * seq_tokens;
            for p in 0..seq_len {
                ids.push(all_tokens[base + p]);
                targets.push(all_tokens[base + p + 1]);
            }
        }

        let loss = if let Some(g) = gpu.as_mut() {
            g.train_step(&ids, &targets, &mut gopt)
                .unwrap_or_else(|e| panic!("gpu step failed at {step}: {e}"))
        } else {
            model.zero_grads();
            let loss = model.forward_backward(&ids, &targets);

            // One AdamW step per training step (bias correction depends on it);
            // each parameter group keeps its own moments under a stable name.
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
            loss
        };

        if step % 10 == 0 || step == steps - 1 {
            let elapsed = start.elapsed().as_secs_f64();
            eprintln!("step {step:>6}  loss {loss:.4}  ({:.1} s)", elapsed);
        }

        // Held-out validation. Uses the CPU model (updated from the device when
        // training on GPU) so the number is directly comparable across paths.
        let do_val =
            val_every > 0 && !val_tokens.is_empty() && (step % val_every == 0 || step == steps - 1);
        if do_val {
            let v = if let Some(g) = gpu.as_mut() {
                // Validate on the device: copying weights to the CPU model and
                // running a CPU forward pass cost minutes at this vocabulary.
                gpu_validation_loss(g, &val_tokens, seq_len, batch)
            } else {
                validation_loss(&mut model, &val_tokens, seq_len, batch)
            };
            eprintln!("  val  {v:.4}  (held-out, {val_every}-step interval)");
        }
    }

    // Pull the trained weights back from the device so one checkpoint writer
    // serves both paths.
    if let Some(g) = gpu.as_ref() {
        model = g
            .to_cpu()
            .unwrap_or_else(|e| panic!("copy weights from gpu: {e}"));
    }

    // checkpoint: simple binary format
    let out = Path::new(&out_dir);
    fs::create_dir_all(out).expect("create out dir");
    save_model(&model, &out.join("weights.bin"));
    // tokenizer: binary, length-prefixed (a line-based dump corrupts on \n).
    tok.save(out).expect("write tokenizer");
    fs::write(
        out.join("config.txt"),
        format!(
            "vocab={} dim={} heads={} layers={} max_seq={} ffn_mult={} steps={}\n",
            cfg.vocab, cfg.dim, cfg.heads, cfg.layers, cfg.max_seq, cfg.ffn_mult, steps
        ),
    )
    .expect("write config");
    eprintln!("saved model to {out_dir}");
}

fn approx_params(cfg: &Config) -> usize {
    let d = cfg.dim;
    let f = d * cfg.ffn_mult;
    let per_layer = d * 3 * d + d * d + d * f * 2 + f * d + 2 * d;
    cfg.vocab * d + cfg.layers * per_layer + d
}

/// Vision training path (VIS §7.1): records from `vision.dat`, BPE on the
/// captions, prefix rows from the patches, ignore-masked caption loss.
#[allow(clippy::too_many_arguments)]
fn run_vision(
    data_path: &str,
    out_dir: &str,
    steps: usize,
    batch: usize,
    vocab_target: usize,
    lr: f32,
    wd: f32,
    dim: usize,
    heads: usize,
    layers: usize,
    max_seq: usize,
    use_gpu: bool,
    val_every: usize,
    val_frac: f32,
) {
    eprintln!("loading vision dataset: {data_path}");
    let (spec, samples) = read_dataset(Path::new(data_path))
        .unwrap_or_else(|e| panic!("cannot load {data_path}: {e}"));
    let n_img = spec.n_img();
    eprintln!(
        "vision: {}x{}x{} patch {} -> {n_img} prefix rows, patch_dim {}, {} records",
        spec.img_h,
        spec.img_w,
        spec.img_c,
        spec.patch,
        spec.patch_dim(),
        samples.len()
    );
    if max_seq < n_img + 2 {
        panic!("--seq {max_seq} too small for {n_img} image rows plus a caption");
    }

    // Tokenizer trains on the captions only; image rows never go through BPE.
    let caption_text: String = samples
        .iter()
        .map(|s| s.caption.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let tok = Tokenizer::train(&caption_text, vocab_target);
    let img_id = tok.vocab_size;
    let pad_id = tok.vocab_size + 1;
    eprintln!(
        "tokenizer vocab: {} (+IMG +PAD = {})",
        tok.vocab_size,
        tok.vocab_size + 2
    );

    let cfg = Config {
        vocab: tok.vocab_size + 2,
        dim,
        heads,
        layers,
        max_seq,
        ffn_mult: 4,
    };
    eprintln!(
        "model: d={} heads={} layers={} max_seq={} (~{}M params)",
        cfg.dim,
        cfg.heads,
        cfg.layers,
        cfg.max_seq,
        approx_params(&cfg) as f64 / 1e6
    );

    // Held-out split: the tail of the record list is validation only.
    let split = ((samples.len() as f32) * (1.0 - val_frac).clamp(0.5, 0.99)) as usize;
    let split = split.clamp(1, samples.len().saturating_sub(1).max(1));
    let (train_samples, val_samples) = samples.split_at(split);
    eprintln!(
        "train records: {}  val records: {}",
        train_samples.len(),
        val_samples.len()
    );

    let mut model = Model::new_with_vision(&cfg, spec);
    let mut opt = AdamW::new(lr, wd);

    let mut gpu: Option<crate::device_model::DeviceModel> = if use_gpu {
        match crate::device_model::DeviceModel::from_cpu(&model) {
            Ok(g) => {
                let (free, _total) = g.dev.mem_info();
                eprintln!("gpu: {} ({} MiB free)", g.dev.name(), free / 1024 / 1024);
                Some(g)
            }
            Err(e) => panic!("--gpu requested but CUDA is unavailable: {e}"),
        }
    } else {
        None
    };
    let mut gopt = crate::device_model::OptParams {
        lr,
        beta1: opt.beta1,
        beta2: opt.beta2,
        eps: opt.eps,
        weight_decay: wd,
        step: 0,
        total_steps: steps as u32,
        warmup_steps: (steps as u32 / 20).max(20),
    };

    // One shuffled record order, cycled; each batch packs `batch` records.
    let mut order: Vec<usize> = (0..train_samples.len()).collect();
    let mut rng_state = 0x9E3779B97F4A7C15u64;
    for i in (1..order.len()).rev() {
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        let r = (rng_state.wrapping_mul(0x2545F4914F6CDD1D) >> 33) as usize;
        let j = r % (i + 1);
        order.swap(i, j);
    }

    let start = std::time::Instant::now();
    for step in 0..steps {
        let mut batch_samples = Vec::with_capacity(batch);
        for r in 0..batch {
            let idx = order[(step * batch + r) % order.len()];
            batch_samples.push(train_samples[idx].clone());
        }
        let b = make_batch(&spec, &tok, &batch_samples, img_id, pad_id, max_seq)
            .unwrap_or_else(|e| panic!("batch at step {step}: {e}"));

        let loss = if let Some(g) = gpu.as_mut() {
            // VIS V-6: device patchify keeps the pixel upload on device.
            g.train_step_vision_pixels(&b.ids, &b.targets, &b.pixels, &mut gopt)
                .unwrap_or_else(|e| panic!("gpu vision step failed at {step}: {e}"))
        } else {
            model.zero_grads();
            let loss = model.forward_backward_vision(&b.ids, &b.targets, &b.patches, n_img);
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
            if let Some(v) = model.vision.as_mut() {
                opt.step_vec("w_img", &mut v.w_img.data, &v.g_w_img.data);
            }
            loss
        };

        if step % 10 == 0 || step == steps - 1 {
            let elapsed = start.elapsed().as_secs_f64();
            eprintln!("step {step:>6}  loss {loss:.4}  ({:.1} s)", elapsed);
        }

        if val_every > 0 && !val_samples.is_empty() && (step % val_every == 0 || step == steps - 1)
        {
            let v = vision_validation_loss(
                &mut model,
                gpu.as_mut(),
                &spec,
                &tok,
                val_samples,
                img_id,
                pad_id,
                max_seq,
            );
            eprintln!("  val  {v:.4}  (held-out, {val_every}-step interval)");
        }
    }

    if let Some(g) = gpu.as_ref() {
        model = g
            .to_cpu()
            .unwrap_or_else(|e| panic!("copy weights from gpu: {e}"));
    }

    let out = Path::new(out_dir);
    fs::create_dir_all(out).expect("create out dir");
    save_model(&model, &out.join("weights.bin"));
    tok.save(out).expect("write tokenizer");
    let vc = model.vision.as_ref().expect("vision head");
    fs::write(
        out.join("config.txt"),
        format!(
            "vocab={} dim={} heads={} layers={} max_seq={} ffn_mult={} steps={} vision=1 img_h={} img_w={} img_c={} patch={}\n",
            cfg.vocab,
            cfg.dim,
            cfg.heads,
            cfg.layers,
            cfg.max_seq,
            cfg.ffn_mult,
            steps,
            vc.spec.img_h,
            vc.spec.img_w,
            vc.spec.img_c,
            vc.spec.patch
        ),
    )
    .expect("write config");
    eprintln!("saved vision model to {out_dir}");
}

/// Mean cross-entropy on held-out vision records (no parameter update).
#[allow(clippy::too_many_arguments)]
fn vision_validation_loss(
    model: &mut Model,
    mut gpu: Option<&mut crate::device_model::DeviceModel>,
    spec: &VisionSpec,
    tok: &Tokenizer,
    samples: &[crate::vision::VisionSample],
    img_id: usize,
    pad_id: usize,
    max_seq: usize,
) -> f32 {
    let take = samples.len().min(4).max(1);
    let b = match make_batch(spec, tok, &samples[..take], img_id, pad_id, max_seq) {
        Ok(b) => b,
        Err(_) => return f32::NAN,
    };
    match gpu.as_mut() {
        Some(g) => g
            .eval_loss_vision_pixels(&b.ids, &b.targets, &b.pixels)
            .unwrap_or(f32::NAN),
        None => {
            model.zero_grads();
            model.forward_backward_vision(&b.ids, &b.targets, &b.patches, spec.n_img())
        }
    }
}

fn save_model(model: &Model, path: &Path) {
    let mut buf: Vec<u8> = Vec::new();
    // header (VIS §4.5: the fourth u32 marks a trailing w_img block)
    buf.extend_from_slice(&(model.cfg.vocab as u32).to_le_bytes());
    buf.extend_from_slice(&(model.cfg.dim as u32).to_le_bytes());
    buf.extend_from_slice(&(model.cfg.layers as u32).to_le_bytes());
    buf.extend_from_slice(&(model.vision.is_some() as u32).to_le_bytes());
    // weights: wte then per-layer then final norm
    write_f32s(&mut buf, &model.wte.data);
    for lp in &model.params {
        write_f32s(&mut buf, &lp.w_qkv.data);
        write_f32s(&mut buf, &lp.w_o.data);
        write_f32s(&mut buf, &lp.norm1);
        write_f32s(&mut buf, &lp.w1.data);
        write_f32s(&mut buf, &lp.w3.data);
        write_f32s(&mut buf, &lp.w2.data);
        write_f32s(&mut buf, &lp.norm2);
    }
    write_f32s(&mut buf, &model.final_norm);
    if let Some(v) = model.vision.as_ref() {
        write_f32s(&mut buf, &v.w_img.data);
    }
    fs::write(path, buf).expect("write weights");
}

fn write_f32s(buf: &mut Vec<u8>, data: &[f32]) {
    buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
    for &v in data {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

#[allow(dead_code)]
fn _unused(_: Mat) {}

/// Mean cross-entropy on held-out tokens. Runs forward-only on the CPU model
/// (no gradient accumulation), across a bounded number of sequences so the cost
/// stays small relative to training.
fn validation_loss(model: &mut Model, tokens: &[usize], seq_len: usize, batch: usize) -> f32 {
    if tokens.len() < seq_len + 1 {
        return f32::NAN;
    }
    // Cap the number of validation sequences so this stays cheap on big corpora.
    let max_seqs = 16usize;
    let avail = tokens.len() / (seq_len * batch);
    let n = avail.min(max_seqs).max(1);

    let mut total = 0.0f32;
    let mut counted = 0usize;
    for s in 0..n {
        let base = s * seq_len * batch;
        let mut ids = Vec::with_capacity(batch * seq_len);
        let mut targets = Vec::with_capacity(batch * seq_len);
        for r in 0..batch {
            let off = base + r * seq_len;
            if off + seq_len >= tokens.len() {
                break;
            }
            for p in 0..seq_len {
                ids.push(tokens[off + p]);
                targets.push(tokens[off + p + 1]);
            }
        }
        if ids.is_empty() {
            break;
        }
        model.zero_grads();
        let loss = model.forward_backward(&ids, &targets);
        total += loss;
        counted += 1;
    }
    if counted == 0 {
        f32::NAN
    } else {
        total / counted as f32
    }
}

/// Held-out loss on the device model. Mirrors `validation_loss` but keeps all
/// work on GPU (the CPU version copied weights back and ran a CPU forward pass,
/// which took minutes at a large vocabulary).
///
/// `eval_loss` reuses the forward+backward path and leaves gradients in the
/// `g_*` buffers; since validation is followed by training steps that overwrite
/// them, and AdamW is only applied by `train_step`, no update happens here.
fn gpu_validation_loss(
    gpu: &mut crate::device_model::DeviceModel,
    tokens: &[usize],
    seq_len: usize,
    batch: usize,
) -> f32 {
    if tokens.len() < seq_len + 1 {
        return f32::NAN;
    }
    let max_seqs = 16usize;
    let avail = tokens.len() / (seq_len * batch);
    let n = avail.min(max_seqs).max(1);

    let mut total = 0.0f32;
    let mut counted = 0usize;
    for s in 0..n {
        let base = s * seq_len * batch;
        let mut ids = Vec::with_capacity(batch * seq_len);
        let mut targets = Vec::with_capacity(batch * seq_len);
        for r in 0..batch {
            let off = base + r * seq_len;
            if off + seq_len >= tokens.len() {
                break;
            }
            for p in 0..seq_len {
                ids.push(tokens[off + p]);
                targets.push(tokens[off + p + 1]);
            }
        }
        if ids.is_empty() {
            break;
        }
        match gpu.eval_loss(&ids, &targets) {
            Ok(loss) => {
                total += loss;
                counted += 1;
            }
            Err(e) => panic!("gpu validation failed: {e}"),
        }
    }
    if counted == 0 {
        f32::NAN
    } else {
        total / counted as f32
    }
}
