# llm8-trainer

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Hand-written transformer for llm8: train on a plain-text corpus, score
teacher-forced accuracy, and generate samples. The trainer is
language-agnostic; the bundled corpus is Rust source code and the optional
`--check` gate compiles generated Rust with `cargo check`.

## 1. Architecture

- Llama-style decoder: RMSNorm, RoPE, SwiGLU, tied embeddings.
- Pure `f32` buffers; hand-written matmul, attention, backprop, AdamW.
- BPE tokenizer; checkpoint = `weights.bin` + `tokenizer.bin` + `config.txt`.
- `gradcheck.rs` compares every parameter group against central finite
  differences (<0.1%, real causal attention).
- `tokenizer_roundtrip.rs` guards the length-prefixed binary tokenizer path.
- `--gpu` moves the whole step to the device through the kernels in
  `llm8-cuda`, pinned here by git tag; there is deliberately no CPU fallback.
- `--vision <vision.dat>` adds an image prefix: patches `w_img`-projected to
  `dim`, a BOS separator row, then the caption with an ignore-masked loss
  (`design/llm8-vision-design.md`). Same CPU and device paths.

## 2. Commands

```sh
make build                      # cargo build
make test                       # cargo test --workspace
make lint                       # cargo fmt --all -- --check
cargo run --release -- --data data/smoke.txt --out models/smoke \
        --steps 120 --batch 2 --vocab 256 --dim 64 --heads 2 --layers 2 --seq 64
cargo run --release -- write --model models/tiny \
        --prompt "// task: square " --tokens 48 --temperature 0.05 --top-k 2 --check
cargo run --release -- score --model models/tiny --text "// task: square "
cargo test --test gpu_step -- --nocapture
cargo test --release --test bench_step -- --nocapture
# vision: tiny six-shape demo (needs data/vision.dat from image_corpus.py)
cargo run --release -- --vision data/vision.dat --out models/vision \
        --steps 800 --batch 4 --vocab 256 --dim 64 --heads 4 --layers 2 --seq 40 --lr 3e-3
cargo run --release -- caption --model models/vision \
        --from-data data/vision.dat --record 0 --expect "shape=square brightness=low"
cargo test --test vision_gradcheck -- --nocapture
cargo test --test vision_overfit -- --nocapture
cargo test --test gpu_vision_step -- --nocapture
```

`data/` and `models/` are local artifacts (gitignored). Corpora are produced
by `llm8-corpus`; the bundled extractors sample Rust source, while any
plain-text file works as `--data`. `--check` writes generated code into a
scratch crate under `/tmp` and runs `cargo check`; the writer strips the
`// task: <name>` corpus header and truncates at the first balanced `}`
before checking. Omit `--check` for non-code corpora.

## 3. Verification gates

| Gate | What it proves |
|---|---|
| `tests/gradcheck.rs` | Every parameter group matches finite differences |
| `tests/optimizer.rs` | Step counter and AdamW moment arithmetic |
| `tests/tokenizer_roundtrip.rs` | Save/load preserves token ids exactly |
| `tests/gpu_step.rs` | GPU forward/backward matches CPU model (`make gpu-step`) |
| `tests/multi_step.rs` | Repeated GPU steps do not diverge from CPU |
| `tests/multi_step_wide.rs` | Wide-shape variant of the multi-step gate |
| `tests/bench_step.rs` | End-to-end GPU vs CPU speedup (`make bench-step`) |
| `tests/vision_gradcheck.rs` | `w_img` finite differences, ignore mask, embedding routing |
| `tests/vision_overfit.rs` | Tiny image/caption pair learns and reproduces captions |
| `tests/gpu_vision_step.rs` | Vision GPU step matches CPU (loss, `g_w_img`, `g_wte`, layer grads) |

GPU tests skip with a diagnostic when no CUDA device is present.

## 4. GPU notes

- Kernel launches are async; `ctx.synchronize()` is required before timing.
- Data ordering matters more than the optimizer: shuffling sequence order at
  start-of-run fixed the batch-variance divergence (train loss 0.3 -> 5.0).
- Held-out tail validation (`--val-frac`, `--val-every`) separates learning
  from memorization.

---

**Architecture & Design:** llm8 and its underlying concepts were designed by
[Hamid Jahanzad](https://www.linkedin.com/in/hamidjahanzad/).
