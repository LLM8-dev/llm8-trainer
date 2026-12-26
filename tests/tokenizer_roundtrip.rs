// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! Tokenizer round-trip: save/load must preserve ids exactly.
//!
//! This guards the bug where a line-based vocab dump corrupted on tokens that
//! contain newlines, shifting every subsequent id and breaking inference.

use trainer::tokenizer::Tokenizer;

#[test]
fn save_load_round_trip() {
    let text = "fn add(a: i32, b: i32) -> i32 { a + b }\n\
                // task: square\n\
                fn square(x: i32) -> i32 { x * x }\n\
                struct Point { x: i32, y: i32 }\n\
                fn is_even(n: i32) -> bool { n % 2 == 0 }";
    let tok = Tokenizer::train(text, 300);

    let dir = std::env::temp_dir().join(format!("llm8_tok_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    tok.save(&dir).unwrap();
    let loaded = Tokenizer::load(&dir).unwrap();

    // Same vocab size, same ids for a variety of inputs.
    assert_eq!(tok.vocab_size, loaded.vocab_size);
    for probe in [
        "fn add(a: i32, b: i32) -> i32 { a + b }",
        "// task: square ",
        "struct Point { x: i32, y: i32 }",
        "fn is_even(n: i32) -> bool { n % 2 == 0 }",
        "",
        "a",
    ] {
        let a = tok.encode(probe);
        let b = loaded.encode(probe);
        assert_eq!(a, b, "encode mismatch for {probe:?}");
    }

    // Decode(encode(x)) == x for clean ASCII.
    let probe = "fn square(x: i32) -> i32 { x * x }";
    assert_eq!(tok.decode(&tok.encode(probe)), probe);
    assert_eq!(loaded.decode(&loaded.encode(probe)), probe);

    let _ = std::fs::remove_dir_all(&dir);
}
