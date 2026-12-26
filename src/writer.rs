// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! Generation CLI: load a checkpoint, generate Rust code from a prompt,
//! optionally verify it with `cargo check`, and record the outcome.
//!
//!   writer --model models/smoke --prompt "fn add(a: i32" --tokens 200 \
//!          --temperature 0.8 --top-k 40 --out /tmp/gen.rs [--check]
//!
//! `--check` writes the result into a scratch crate and runs `cargo check`,
//! printing the pass/fail so the same value can be fed to `kb eval`.

use std::fs;
use std::path::Path;
use std::process::Command;

use crate::infer::{load_model, read_tokenizer};
use crate::tokenizer::Tokenizer;

pub fn run(args: &[String]) {
    let mut model_dir = String::from("models/smoke");
    let mut prompt = String::new();
    let mut tokens = 200usize;
    let mut temperature = 0.8f32;
    let mut top_k = 40usize;
    let mut repetition_penalty = 1.0f32;
    let mut out_path = String::new();
    let mut check = false;
    let mut seed = 1234u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = args[i].clone();
            }
            "--prompt" => {
                i += 1;
                prompt = args[i].clone();
            }
            "--tokens" => {
                i += 1;
                tokens = args[i].parse().unwrap();
            }
            "--temperature" => {
                i += 1;
                temperature = args[i].parse().unwrap();
            }
            "--top-k" => {
                i += 1;
                top_k = args[i].parse().unwrap();
            }
            "--rep" => {
                i += 1;
                repetition_penalty = args[i].parse().unwrap();
            }
            "--out" => {
                i += 1;
                out_path = args[i].clone();
            }
            "--seed" => {
                i += 1;
                seed = args[i].parse().unwrap();
            }
            "--check" => check = true,
            _ => {}
        }
        i += 1;
    }

    let dir = Path::new(&model_dir);
    let model = match load_model(dir) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("cannot load model from {model_dir}: {e}");
            eprintln!("train one first: cargo run -p trainer --release -- --data data/smoke.txt --out models/smoke ...");
            std::process::exit(1);
        }
    };
    let tok = match read_tokenizer(dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("cannot load tokenizer from {model_dir}: {e}");
            std::process::exit(1);
        }
    };

    eprintln!(
        "model: vocab={} dim={} heads={} layers={} max_seq={}",
        model.cfg.vocab, model.cfg.dim, model.cfg.heads, model.cfg.layers, model.cfg.max_seq
    );

    // prompt -> ids
    let prompt_ids = if prompt.is_empty() {
        vec![0usize]
    } else {
        encode_lossy(&tok, &prompt)
    };
    eprintln!("prompt tokens: {}", prompt_ids.len());

    let new_ids = model.generate(
        &prompt_ids,
        tokens,
        temperature,
        top_k,
        repetition_penalty,
        seed,
    );
    let text = decode_lossy(&tok, &new_ids);

    let code = if prompt.is_empty() {
        text
    } else {
        format!("{prompt}{text}")
    };
    // The corpus is stored as one line per sample: "// task: <name> <code>".
    // Strip the task header so the emitted file starts at real Rust.
    let code = strip_task_header(&code);

    match out_path.as_str() {
        "" => print!("{code}"),
        p => {
            fs::write(p, &code).expect("write out");
            eprintln!("wrote {p} ({} bytes)", code.len());
        }
    }

    if check {
        run_check(&code);
    }
}

/// Encode, tolerating unknown bytes (the BPE encoder is byte-level so this
/// should never drop anything, but guard anyway).
fn encode_lossy(tok: &Tokenizer, s: &str) -> Vec<usize> {
    let ids = tok.encode(s);
    if ids.is_empty() {
        vec![0]
    } else {
        ids
    }
}

fn decode_lossy(tok: &Tokenizer, ids: &[usize]) -> String {
    tok.decode(ids)
}

/// Write the generated code into a scratch crate and run `cargo check`.
/// The scratch crate is created under /tmp so it never pollutes the repo.
fn run_check(code: &str) {
    let dir = std::env::temp_dir().join("llm8_check");
    let src = dir.join("src");
    if let Err(e) = fs::create_dir_all(&src) {
        eprintln!("check: cannot create scratch dir: {e}");
        return;
    }
    // minimal Cargo.toml (only if missing)
    let manifest = dir.join("Cargo.toml");
    if !manifest.exists() {
        let _ = fs::write(
            &manifest,
            "[package]\nname = \"scratch\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        );
    }
    // Wrap in a function if the model produced bare statements, so `cargo check`
    // has a chance of succeeding on fragments. If it already has a fn, keep it.
    let body = if code.contains("fn ") {
        code.to_string()
    } else {
        format!("fn main() {{\n{code}\n}}\n")
    };
    let _ = fs::write(src.join("main.rs"), "fn main() {}\n".to_string() + &body);

    let output = Command::new("cargo")
        .arg("check")
        .arg("--quiet")
        .current_dir(&dir)
        .output();

    match output {
        Ok(o) if o.status.success() => {
            eprintln!("check: PASS");
        }
        Ok(o) => {
            let stderr = String::from_utf8_lossy(&o.stderr);
            let tail: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
            let start = tail.len().saturating_sub(4);
            eprintln!("check: FAIL");
            for l in &tail[start..] {
                eprintln!("  {l}");
            }
        }
        Err(e) => eprintln!("check: could not run cargo: {e}"),
    }
}
/// Teacher-forced check: encode `text`, feed prefixes, and report how often the
/// model's argmax equals the true next token. This isolates "is inference
/// forward correct + trained?" from "is sampling unlucky?".
pub fn score(args: &[String]) {
    let mut model_dir = String::from("models/tiny");
    let mut text = String::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = args[i].clone();
            }
            "--text" => {
                i += 1;
                text = args[i].clone();
            }
            _ => {}
        }
        i += 1;
    }
    let dir = Path::new(&model_dir);
    let model = load_model(dir).expect("load model");
    let tok = read_tokenizer(dir).expect("load tokenizer");
    let ids = tok.encode(&text);
    if ids.len() < 2 {
        eprintln!("score: need at least 2 tokens");
        return;
    }
    let mut correct = 0;
    let n = ids.len() - 1;
    for k in 1..ids.len() {
        let prefix = &ids[..k];
        let logits = model.logits_last(prefix);
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (v, &l) in logits.iter().enumerate() {
            if l > bv {
                bv = l;
                best = v;
            }
        }
        let want = ids[k];
        let hit = best == want;
        if hit {
            correct += 1;
        }
        let pred = tok.decode(&[best]);
        let truec = tok.decode(&[want]);
        eprintln!(
            "pos {k:>3}: pred {:?} want {:?} {}",
            pred,
            truec,
            if hit { "OK" } else { "x" }
        );
    }
    eprintln!(
        "argmax accuracy: {correct}/{n} = {:.1}%",
        100.0 * correct as f32 / n as f32
    );
}

/// If the text begins with `// task: <word> ` strip that header, leaving the
/// Rust that follows. This matters for `--check`: without it the whole line is
/// a comment and `cargo check` trivially "passes" without compiling anything.
fn strip_task_header(s: &str) -> String {
    let t = s.trim_start();
    let body = if let Some(rest) = t.strip_prefix("// task:") {
        if let Some((_name, code)) = rest.trim_start().split_once(' ') {
            code.to_string()
        } else {
            return String::new();
        }
    } else {
        s.to_string()
    };
    // Drop a repeated task header the model may start emitting again.
    let body = match body.find("// task:") {
        Some(i) => body[..i].to_string(),
        None => body,
    };
    // Drop non-UTF-8 / control bytes the byte-level vocab can emit.
    let cleaned: String = body
        .chars()
        .filter(|c| *c == '\n' || *c == '\t' || !c.is_control())
        .collect();
    // Keep only up to the first top-level balanced closing brace, so trailing
    // junk after a complete item is discarded.
    truncate_balanced(&cleaned)
}

/// Return the prefix of `s` up to and including the brace depth returning to 0
/// for the first time (after having opened at least once).
fn truncate_balanced(s: &str) -> String {
    let mut depth = 0i32;
    let mut opened = false;
    let mut out = String::new();
    for ch in s.chars() {
        out.push(ch);
        match ch {
            '{' => {
                depth += 1;
                opened = true;
            }
            '}' => {
                depth -= 1;
                if opened && depth == 0 {
                    return out;
                }
            }
            _ => {}
        }
    }
    out
}
