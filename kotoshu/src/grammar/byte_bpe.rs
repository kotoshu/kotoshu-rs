//! Byte-level BPE tokenizer for GPT-2-style vocabularies
//! (distilroberta and friends) — the Rust twin of the gem's
//! `Kotoshu::Grammar::ByteBpe`. Ids are exactly what HuggingFace
//! produces; the conformance test replays the reference fixture.

use std::collections::HashMap;

use unicode_general_category::{GeneralCategory, get_general_category};

pub const BOS: i64 = 0;
pub const EOS: i64 = 2;

/// GPT-2 byte-to-unicode table: printable ranges map to themselves;
/// the remaining 68 bytes map upward from U+0100.
fn byte_encoder() -> [char; 256] {
    let mut table = [char::MAX; 256];
    let mut printable = Vec::with_capacity(188);
    printable.extend(33u8..=126);
    printable.extend(161u8..=172);
    printable.extend(174u8..=255);
    let mut n = 0usize;
    for b in 0..=255u8 {
        if printable.contains(&b) {
            table[b as usize] = b as char;
        } else {
            table[b as usize] = char::from_u32(256 + n as u32).expect("BMP target");
            n += 1;
        }
    }
    table
}

fn is_letter(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
    )
}

fn is_number(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

/// Ruby regex `\s` — ASCII whitespace only ([ \t\r\n\f\v]), unlike
/// Rust's Unicode `char::is_whitespace`.
pub(crate) fn is_ascii_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\u{b}' | '\u{c}' | '\r')
}

/// The GPT-2 pretokenizer `'(?:s|t|re|ve|m|ll|d)| ?\p{L}+| ?\p{N}+|
///  ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`, hand-rolled in alternation order
/// (the rust `regex` crate has no lookahead). A single space before a
/// word never reaches the whitespace rules — the ` ?` prefix of the
/// word rules consumes it; the `\s+(?!\S)` rule therefore only fires
/// on runs of two or more, holding back the final char.
fn pretokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < text.len() {
        let rest = &text[i..];
        let c = rest.chars().next().expect("non-empty rest");

        // 1. contraction suffixes, in the regex's alternation order
        if c == '\'' {
            let mut matched = None;
            for suffix in ["s", "t", "re", "ve", "m", "ll", "d"] {
                if rest[1..].starts_with(suffix) {
                    matched = Some(suffix);
                    break;
                }
            }
            if let Some(suffix) = matched {
                let end = i + 1 + suffix.len();
                out.push(&text[i..end]);
                i = end;
                continue;
            }
        }

        // 2./3./4. optional single space + letter/number/symbol run —
        // the ` ?` prefix is the literal space character only; other
        // whitespace cannot prefix a word rule
        let (head, space_len) = if c == ' ' {
            match rest[1..].chars().next() {
                Some(n) => (Some(n), 1),
                None => (None, 0),
            }
        } else if is_ascii_space(c) {
            (None, 0)
        } else {
            (Some(c), 0)
        };

        if let Some(start_char) = head {
            let start_class = if is_letter(start_char) {
                Some(0)
            } else if is_number(start_char) {
                Some(1)
            } else if !is_ascii_space(start_char) {
                Some(2)
            } else {
                None // a space run: word rules cannot start here
            };
            if let Some(class) = start_class {
                let run_start = i + space_len;
                let end = rest_offset_while(text.as_bytes(), run_start, |ch| match class {
                    0 => is_letter(ch),
                    1 => is_number(ch),
                    _ => !is_letter(ch) && !is_number(ch) && !is_ascii_space(ch),
                });
                out.push(&text[i..end]);
                i = end;
                continue;
            }
        }

        // 5./6. whitespace runs
        debug_assert!(is_ascii_space(c));
        let end = rest_offset_while(text.as_bytes(), i, is_ascii_space);
        let run_len = end - i;
        if end == text.len() || run_len == 1 {
            // trailing run (lookahead (?!\S) passes at end), or a lone
            // char no word rule can prefix: rule 6 takes the whole run
            out.push(&text[i..end]);
            i = end;
        } else {
            out.push(&text[i..end - 1]); // hold back one char for ` ?`
            i = end - 1;
        }
    }
    out
}

fn rest_offset_while(bytes: &[u8], mut offset: usize, mut pred: impl FnMut(char) -> bool) -> usize {
    while offset < bytes.len() {
        let b = bytes[offset];
        let len = if b < 0x80 {
            1
        } else if b >> 5 == 0b110 {
            2
        } else if b >> 4 == 0b1110 {
            3
        } else {
            4
        };
        let s = std::str::from_utf8(&bytes[offset..offset + len]).expect("aligned char boundary");
        let ch = s.chars().next().expect("non-empty decode");
        if !pred(ch) {
            break;
        }
        offset += len;
    }
    offset
}

pub struct ByteBpe {
    vocab: HashMap<String, i64>,
    merges: HashMap<(String, String), i64>,
    prefix_space: bool,
}

#[derive(Debug)]
pub struct ByteBpeError(pub String);

impl std::fmt::Display for ByteBpeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ByteBpeError {}

impl ByteBpe {
    pub fn from_paths(
        vocab_path: &str,
        merges_path: &str,
        prefix_space: bool,
    ) -> Result<Self, ByteBpeError> {
        let vocab_bytes = std::fs::read(vocab_path)
            .map_err(|e| ByteBpeError(format!("read {vocab_path}: {e}")))?;
        let merges_bytes = std::fs::read(merges_path)
            .map_err(|e| ByteBpeError(format!("read {merges_path}: {e}")))?;
        Self::from_bytes(&vocab_bytes, &merges_bytes, prefix_space)
    }

    pub fn from_bytes(
        vocab_bytes: &[u8],
        merges_bytes: &[u8],
        prefix_space: bool,
    ) -> Result<Self, ByteBpeError> {
        let vocab: HashMap<String, i64> = serde_json::from_slice(vocab_bytes)
            .map_err(|e| ByteBpeError(format!("parse vocab: {e}")))?;
        let text = std::str::from_utf8(merges_bytes)
            .map_err(|e| ByteBpeError(format!("merges not utf-8: {e}")))?;
        let mut merges = HashMap::new();
        for (i, line) in text.lines().enumerate() {
            if i == 0 {
                continue; // version header
            }
            let pair: Vec<&str> = line.split(' ').collect();
            if pair.len() == 2 {
                merges.insert((pair[0].to_owned(), pair[1].to_owned()), i as i64 - 1);
            }
        }
        Ok(Self {
            vocab,
            merges,
            prefix_space,
        })
    }

    /// Token ids for a word list (HF is_split_into_words semantics:
    /// words encode bare unless `prefix_space`), BOS/EOS framed.
    pub fn encode_words(&self, words: &[&str]) -> Vec<i64> {
        let mut ids = vec![BOS];
        for &w in words {
            let word: String = if self.prefix_space {
                format!(" {w}")
            } else {
                w.to_owned()
            };
            ids.extend(self.word_ids(&word));
        }
        ids.push(EOS);
        ids
    }

    /// Token ids for raw text.
    pub fn encode(&self, text: &str) -> Vec<i64> {
        let mut ids = vec![BOS];
        for piece in pretokenize(text) {
            ids.extend(self.word_ids(piece));
        }
        ids.push(EOS);
        ids
    }

    /// Word-piece alignment for [`Self::encode_words`].
    pub fn alignment(&self, words: &[&str]) -> Vec<Option<u32>> {
        let mut align = vec![None];
        for (i, &w) in words.iter().enumerate() {
            let word: String = if self.prefix_space {
                format!(" {w}")
            } else {
                w.to_owned()
            };
            let word_index = i as u32;
            for _ in 0..self.word_ids(&word).len() {
                align.push(Some(word_index));
            }
        }
        align.push(None);
        align
    }

    /// Attention mask is all ones (no padding in single-sentence use).
    pub fn mask_for(&self, ids: &[i64]) -> Vec<i64> {
        vec![1; ids.len()]
    }

    fn word_ids(&self, piece: &str) -> Vec<i64> {
        self.encode_piece(piece)
    }

    /// Greedy min-rank pair merging (ties go to the leftmost pair,
    /// matching the gem's `min_by` over `each_cons(2)`); unknown final
    /// parts are dropped (the gem's `filter_map`), matching the
    /// reference tokenizer.
    fn encode_piece(&self, piece: &str) -> Vec<i64> {
        let encoder = byte_encoder();
        let mut parts: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| encoder[b as usize].to_string())
            .collect();

        while parts.len() > 1 {
            let mut best_rank: Option<i64> = None;
            let mut best_at = 0usize;
            for (idx, pair) in parts.windows(2).enumerate() {
                let rank = self.merges.get(&(pair[0].clone(), pair[1].clone()));
                if let Some(&r) = rank
                    && best_rank.is_none_or(|current| r < current)
                {
                    best_rank = Some(r);
                    best_at = idx;
                }
            }
            if best_rank.is_none() {
                break;
            }
            let merged = format!("{}{}", parts[best_at], parts[best_at + 1]);
            parts.splice(best_at..best_at + 2, [merged]);
        }

        parts
            .iter()
            .filter_map(|p| self.vocab.get(p).copied())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_bpe() -> ByteBpe {
        let vocab = r#"{"<s>": 0, "</s>": 2, "H": 10, "e": 11, "He": 12, "l": 13,
            "o": 14, "Hel": 15, "lo": 16}"#;
        let merges = "#version\nH e\nHe l\nl o\n\u{120} w\nor ld\n";
        ByteBpe::from_bytes(vocab.as_bytes(), merges.as_bytes(), false).unwrap()
    }

    #[test]
    fn merges_apply_lowest_rank_first() {
        let bpe = tiny_bpe();
        // "Hello": H+e (rank 0) → He+l (rank 1) → (l,o) (rank 2) →
        // [Hel, lo], both in vocab.
        assert_eq!(bpe.encode_words(&["Hello"]), vec![BOS, 15, 16, EOS]);
    }

    #[test]
    fn framing_and_mask() {
        let bpe = tiny_bpe();
        let ids = bpe.encode_words(&["hello"]);
        assert_eq!(ids.first(), Some(&BOS));
        assert_eq!(ids.last(), Some(&EOS));
        assert!(bpe.mask_for(&ids).iter().all(|&m| m == 1));
    }

    #[test]
    fn unknown_parts_are_dropped() {
        let bpe = tiny_bpe();
        assert_eq!(bpe.encode_words(&["zz"]), vec![BOS, EOS]);
    }

    #[test]
    fn pretokenize_matches_gpt2_splitting() {
        let cases: &[(&str, Vec<&str>)] = &[
            ("Hello world!", vec!["Hello", " world", "!"]),
            ("a  b", vec!["a", " ", " b"]),
            ("don't", vec!["don", "'t"]),
            ("trailing   ", vec!["trailing", "   "]),
            ("one\ttwo", vec!["one", "\t", "two"]),
            ("über", vec!["über"]),
        ];
        for (text, expected) in cases {
            assert_eq!(&pretokenize(text), expected, "input: {text}");
        }
    }

    #[test]
    fn prefix_space_prepends_a_space_per_word() {
        let vocab = r#"{"<s>": 0, "</s>": 2, "ĠH": 20, "i": 21}"#;
        let merges = "#version\n\u{120} H\n";
        let bpe = ByteBpe::from_bytes(vocab.as_bytes(), merges.as_bytes(), true).unwrap();
        assert_eq!(bpe.encode_words(&["Hi"]), vec![BOS, 20, 21, EOS]);
    }
}
