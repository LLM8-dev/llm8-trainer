// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

// Early-stage trainer: some API surface (decode, Shape, add_inplace) is not
// wired up yet but will be used by inference/eval tooling.
#![allow(dead_code)]

mod device_model;
mod infer;
mod model;
mod optimizer;
mod tensor;
mod tokenizer;
mod train;
mod vision;
mod writer;

fn main() {
    // `trainer write ...` runs the generator; anything else trains.
    let argv: Vec<String> = std::env::args().collect();
    if argv.get(1).map(|s| s.as_str()) == Some("write") {
        writer::run(&argv[2..]);
    } else if argv.get(1).map(|s| s.as_str()) == Some("score") {
        writer::score(&argv[2..]);
    } else if argv.get(1).map(|s| s.as_str()) == Some("caption") {
        vision::caption(&argv[2..]);
    } else {
        train::run();
    }
}
