// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:Trainer
// SPDX-License-Identifier: Apache-2.0

//! Byte-level BPE tokenizer, trained on the corpus. No ML crates.
//!
//! Train: count byte-pair frequencies over training text, merge top
//! `vocab_size - 256` pairs iteratively. Encode: apply learned merges greedily
//! (longest match first). Decode: map ids back to bytes.

use std::collections::HashMap;

#[derive(Clone)]
pub struct Tokenizer {
    /// vocab size including 256 byte tokens
    pub vocab_size: usize,
    /// merges in priority order: pair of token ids
    pub merges: Vec<(usize, usize)>,
    /// id -> token string (for decoding)
    pub vocab: Vec<String>,
    /// merge-id registry shared with encoding
    registry: MergeRegistry,
}

impl Tokenizer {
    /// Persist vocab + merges as a length-prefixed binary file.
    ///
    /// A line-based text dump is unsound: merged tokens can contain `\n`, which
    /// splits a token across two lines and shifts every later id, so inference
    /// would decode with a corrupted vocab. Length prefixes avoid that entirely.
    pub fn save(&self, dir: &std::path::Path) -> std::io::Result<()> {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(&(self.vocab.len() as u64).to_le_bytes());
        for t in &self.vocab {
            let b = t.as_bytes();
            buf.extend_from_slice(&(b.len() as u64).to_le_bytes());
            buf.extend_from_slice(b);
        }
        buf.extend_from_slice(&(self.merges.len() as u64).to_le_bytes());
        for &(a, b) in &self.merges {
            buf.extend_from_slice(&(a as u64).to_le_bytes());
            buf.extend_from_slice(&(b as u64).to_le_bytes());
        }
        std::fs::write(dir.join("tokenizer.bin"), buf)
    }

    /// Inverse of `save`.
    pub fn load(dir: &std::path::Path) -> std::io::Result<Self> {
        let buf = std::fs::read(dir.join("tokenizer.bin"))?;
        let mut off = 0usize;
        let rd_u64 = |off: &mut usize| -> u64 {
            let v = u64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
            *off += 8;
            v
        };
        let nv = rd_u64(&mut off) as usize;
        let mut vocab = Vec::with_capacity(nv);
        for _ in 0..nv {
            let len = rd_u64(&mut off) as usize;
            let s = String::from_utf8_lossy(&buf[off..off + len]).into_owned();
            off += len;
            vocab.push(s);
        }
        let nm = rd_u64(&mut off) as usize;
        let mut merges = Vec::with_capacity(nm);
        for _ in 0..nm {
            let a = rd_u64(&mut off) as usize;
            let b = rd_u64(&mut off) as usize;
            merges.push((a, b));
        }
        let mut registry = MergeRegistry::new();
        for &(a, b) in &merges {
            registry.id(a, b);
        }
        Ok(Self {
            vocab_size: vocab.len(),
            merges,
            vocab,
            registry,
        })
    }

    /// Build from an explicit vocab + merges (no heuristics).
    pub fn from_parts(vocab: Vec<String>, merges: Vec<(usize, usize)>) -> Self {
        let mut registry = MergeRegistry::new();
        for &(a, b) in &merges {
            registry.id(a, b);
        }
        Self {
            vocab_size: vocab.len(),
            merges,
            vocab,
            registry,
        }
    }
    /// Train from raw text. `target_vocab` total size (incl. 256 bytes + special).
    pub fn train(text: &str, target_vocab: usize) -> Self {
        let mut registry = MergeRegistry::new();

        // Pre-split corpus into byte sequences per line (lines are independent units).
        let lines: Vec<&str> = text.lines().collect();
        let mut sequences: Vec<Vec<usize>> = lines
            .iter()
            .map(|line| line.as_bytes().iter().map(|&b| b as usize).collect())
            .collect();

        let target_merges = target_vocab.saturating_sub(256);
        let mut merges: Vec<(usize, usize)> = Vec::with_capacity(target_merges);

        let mut pair_counts: HashMap<(usize, usize), usize> = HashMap::new();
        for seq in &sequences {
            count_pairs(seq, &mut pair_counts);
        }

        for _ in 0..target_merges {
            // find most frequent pair
            let mut best: Option<((usize, usize), usize)> = None;
            for (&pair, &count) in &pair_counts {
                if best.map(|(_, c)| count > c).unwrap_or(true) {
                    best = Some((pair, count));
                }
            }
            let Some(((a, b), _)) = best else { break };
            merges.push((a, b));

            // apply merge to all sequences (registry assigns the new token id)
            for seq in &mut sequences {
                merge_pair_with(seq, a, b, &mut registry);
            }

            // recount pairs affected by the new token
            pair_counts.clear();
            for seq in &sequences {
                count_pairs(seq, &mut pair_counts);
            }
        }

        // Build final vocab: 256 bytes + merged tokens.
        // Registry ids are 256 + insertion order, which matches merge order,
        // so vocab2[id] is consistent as long as every merged pair got an id.
        let mut vocab2: Vec<String> = (0..256u16).map(|b| byte_to_string(b as u8)).collect();
        for &(a, b) in &merges {
            let id = registry.id(a, b);
            debug_assert_eq!(id, vocab2.len());
            let token = format!("{}{}", vocab2[a], vocab2[b]);
            vocab2.push(token);
        }

        Self {
            vocab_size: vocab2.len(),
            merges,
            vocab: vocab2,
            registry,
        }
    }

    /// Encode a string to token ids using learned merges.
    /// Merges are applied in priority order with a fresh registry so ids match.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut registry = MergeRegistry::new();
        let mut seq: Vec<usize> = text.as_bytes().iter().map(|&b| b as usize).collect();
        for &(a, b) in &self.merges {
            merge_pair_with(&mut seq, a, b, &mut registry);
        }
        seq
    }

    /// Decode ids back to bytes -> String (lossy for invalid UTF-8).
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if let Some(s) = self.vocab.get(id) {
                bytes.extend_from_slice(s.as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn byte_to_string(b: u8) -> String {
    // Represent byte as a single-char string using latin-1 code point so it's
    // printable-ish and unique. Non-UTF8 bytes map to U+0080..U+00FF.
    let c = char::from_u32(b as u32).unwrap_or('\u{FFFD}');
    c.to_string()
}

fn count_pairs(seq: &[usize], counts: &mut HashMap<(usize, usize), usize>) {
    for w in seq.windows(2) {
        *counts.entry((w[0], w[1])).or_insert(0) += 1;
    }
}

/// Merge-id registry: maps (token_a, token_b) -> new token id.
/// Shared between training and encoding so ids are consistent.
#[derive(Clone)]
pub struct MergeRegistry {
    map: HashMap<(usize, usize), usize>,
}

impl MergeRegistry {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
        }
    }

    fn id(&mut self, a: usize, b: usize) -> usize {
        if let Some(&id) = self.map.get(&(a, b)) {
            return id;
        }
        let id = 256 + self.map.len();
        self.map.insert((a, b), id);
        id
    }
}

fn merge_pair_with(seq: &mut Vec<usize>, a: usize, b: usize, reg: &mut MergeRegistry) {
    // Fast path: most sequences do not contain the pair, and rebuilding them
    // would allocate a fresh Vec for every sequence on every merge.
    //
    // IMPORTANT: the id must be registered even when this sequence has no match.
    // `reg.id(a, b)` assigns vocab ids in merge order; skipping it for the first
    // sequences that miss the pair would shift every later id and corrupt the
    // vocab (caught by tests/tokenizer_roundtrip.rs).
    let new_id = reg.id(a, b);
    if !seq.windows(2).any(|w| w[0] == a && w[1] == b) {
        return;
    }
    let mut out: Vec<usize> = Vec::with_capacity(seq.len());
    let mut i = 0;
    while i < seq.len() {
        if i + 1 < seq.len() && seq[i] == a && seq[i + 1] == b {
            out.push(new_id);
            i += 2;
        } else {
            out.push(seq[i]);
            i += 1;
        }
    }
    *seq = out;
}
