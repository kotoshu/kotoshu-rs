//! SentencePiece Unigram tokenizer (DeBERTa-v3 family) — the Rust twin
//! of the gem's `Kotoshu::Grammar::SpmBpe`, frozen by the same
//! HF-frozen fixtures (`scripts/deberta_spm_convert.py` →
//! pieces.json / charsmap.json):
//! - per-word encoding prefixes "▁" (metaspace, per word)
//! - normalization is NFC composition plus the precompiled charsmap
//!   ONLY — compatibility forms ("ﬁ", "…", fullwidth) pass through
//!   and hit `[UNK]`
//! - segmentation is Unigram Viterbi over piece scores (NOT pair BPE)
//! - a chunk present in the vocab is returned whole
//! - unknown characters take the minimum vocab score; consecutive
//!   unknowns fuse into a single `[UNK]`

use std::collections::HashMap;

use serde::Deserialize;

pub const CLS: i64 = 1;
pub const SEP: i64 = 2;
const METASPACE: char = '▁';
const MAX_PIECE_CHARS: usize = 32;

#[derive(Deserialize)]
struct Piece {
    piece: String,
    score: f64,
    #[allow(dead_code)]
    #[serde(default)]
    r#type: i32,
}

pub struct SpmBpe {
    piece_id: HashMap<String, i64>,
    piece_score: HashMap<String, f64>,
    unk_score: f64,
    unk: i64,
    chars: HashMap<String, String>,
}

#[derive(Debug)]
pub struct SpmBpeError(pub String);

impl std::fmt::Display for SpmBpeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SpmBpeError {}

impl SpmBpe {
    pub fn from_paths(pieces_path: &str, charsmap_path: &str) -> Result<Self, SpmBpeError> {
        let pieces_bytes = std::fs::read(pieces_path)
            .map_err(|e| SpmBpeError(format!("read {pieces_path}: {e}")))?;
        let charsmap_bytes = std::fs::read(charsmap_path)
            .map_err(|e| SpmBpeError(format!("read {charsmap_path}: {e}")))?;
        Self::from_bytes(&pieces_bytes, &charsmap_bytes)
    }

    pub fn from_bytes(pieces_bytes: &[u8], charsmap_bytes: &[u8]) -> Result<Self, SpmBpeError> {
        let pieces: Vec<Piece> = serde_json::from_slice(pieces_bytes)
            .map_err(|e| SpmBpeError(format!("parse pieces: {e}")))?;
        let chars: HashMap<String, String> = serde_json::from_slice(charsmap_bytes)
            .map_err(|e| SpmBpeError(format!("parse charsmap: {e}")))?;

        let mut piece_id = HashMap::with_capacity(pieces.len());
        let mut piece_score = HashMap::with_capacity(pieces.len());
        let mut min_score = f64::INFINITY;
        for (i, p) in pieces.iter().enumerate() {
            if p.r#type == 6 {
                continue; // dead byte pieces in the HF-fast path
            }
            piece_id.insert(p.piece.clone(), i as i64);
            piece_score.insert(p.piece.clone(), p.score);
            if p.score < min_score {
                min_score = p.score;
            }
        }
        if min_score.is_infinite() {
            return Err(SpmBpeError("empty piece table".to_owned()));
        }
        let unk = *piece_id
            .get("[UNK]")
            .ok_or_else(|| SpmBpeError("piece table lacks [UNK]".to_owned()))?;
        Ok(Self {
            piece_id,
            piece_score,
            unk_score: min_score,
            unk,
            chars,
        })
    }

    /// Token ids for a word list (HF is_split_into_words semantics:
    /// each word encodes with its own "▁" prefix), [CLS]/[SEP] framed.
    pub fn encode_words(&self, words: &[&str]) -> Vec<i64> {
        let mut ids = vec![CLS];
        for w in words {
            ids.extend(self.word_ids(w));
        }
        ids.push(SEP);
        ids
    }

    /// Token ids for raw text: charsmap, spaces → "▁", dummy prefix.
    pub fn encode(&self, text: &str) -> Vec<i64> {
        let mut piece = METASPACE.to_string();
        for c in self.normalize(text).chars() {
            if c == ' ' {
                piece.push(METASPACE);
            } else {
                piece.push(c);
            }
        }
        let mut ids = vec![CLS];
        ids.extend(self.segment_ids(&piece));
        ids.push(SEP);
        ids
    }

    /// Word-piece alignment for [`Self::encode_words`]: `alignment[i]` is the
    /// word index owning output position i (None at the framing ids).
    pub fn alignment(&self, words: &[&str]) -> Vec<Option<u32>> {
        let mut align = vec![None];
        for (i, w) in words.iter().enumerate() {
            let word_index = i as u32;
            for _ in 0..self.word_ids(w).len() {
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

    fn word_ids(&self, word: &str) -> Vec<i64> {
        let mut piece = METASPACE.to_string();
        for c in self.normalize(word).chars() {
            if c == ' ' {
                piece.push(METASPACE);
            } else {
                piece.push(c);
            }
        }
        self.segment_ids(&piece)
    }

    /// NFC composition only, then the precompiled per-codepoint charsmap
    /// (hex keys, `%04X` format, default identity).
    fn normalize(&self, text: &str) -> String {
        let nfc: String = text.nfc().collect();
        let mut out = String::with_capacity(nfc.len());
        for c in nfc.chars() {
            match self.chars.get(&format!("{:04X}", c as u32)) {
                Some(mapped) => out.push_str(mapped),
                None => out.push(c),
            }
        }
        out
    }

    /// Unigram Viterbi: best[end] is the max total score of any
    /// segmentation of piece[0..end] (chars — Ruby String slices are
    /// character-indexed). Unknown single characters take the minimum
    /// vocab score; ties keep the shorter/earlier split exactly as the
    /// gem's strict `total <= best[end]` skip does.
    fn segment_ids(&self, piece: &str) -> Vec<i64> {
        if let Some(&whole) = self.piece_id.get(piece) {
            return vec![whole];
        }

        let chars: Vec<char> = piece.chars().collect();
        let n = chars.len();
        let mut best = vec![f64::NEG_INFINITY; n + 1];
        best[0] = 0.0;
        let mut back = vec![0usize; n + 1]; // piece length ending at this position

        for end in 1..=n {
            let lo = end.saturating_sub(MAX_PIECE_CHARS);
            for start in lo..end {
                let prev = best[start];
                if prev == f64::NEG_INFINITY {
                    continue;
                }
                let sub: String = chars[start..end].iter().collect();
                let score = match self.piece_id.get(&sub) {
                    Some(_) => self.piece_score[&sub],
                    None => {
                        if end - start == 1 {
                            self.unk_score
                        } else {
                            continue;
                        }
                    }
                };
                let total = prev + score;
                if total <= best[end] {
                    continue;
                }
                best[end] = total;
                back[end] = end - start;
            }
        }

        let mut segments: Vec<String> = Vec::new();
        let mut pos = n;
        while pos > 0 {
            let len = back[pos];
            segments.push(chars[pos - len..pos].iter().collect());
            pos -= len;
        }
        segments.reverse();
        self.fuse_unknown(&segments)
    }

    /// Consecutive unknown segments collapse into a single [UNK].
    fn fuse_unknown(&self, segments: &[String]) -> Vec<i64> {
        let mut out = Vec::with_capacity(segments.len());
        let mut unknown_run = false;
        for seg in segments {
            if let Some(&id) = self.piece_id.get(seg) {
                out.push(id);
                unknown_run = false;
            } else if !unknown_run {
                out.push(self.unk);
                unknown_run = true;
            }
        }
        out
    }
}

use unicode_normalization::UnicodeNormalization;

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_spm() -> SpmBpe {
        let pieces = r#"[
            {"piece": "[PAD]", "score": 0.0, "type": 3},
            {"piece": "[UNK]", "score": 0.0, "type": 2},
            {"piece": "▁hello", "score": -3.0, "type": 1},
            {"piece": "hell", "score": -4.0, "type": 1},
            {"piece": "o", "score": -5.0, "type": 1},
            {"piece": "▁wor", "score": -4.0, "type": 1},
            {"piece": "ld", "score": -5.5, "type": 1},
            {"piece": "▁", "score": -6.0, "type": 1}
        ]"#;
        let charsmap = r#"{"0065": "e"}"#;
        SpmBpe::from_bytes(pieces.as_bytes(), charsmap.as_bytes()).unwrap()
    }

    #[test]
    fn whole_vocab_chunk_wins_over_viterbi() {
        let spm = minimal_spm();
        assert_eq!(spm.word_ids("hello"), vec![spm.piece_id["▁hello"]]);
    }

    #[test]
    fn viterbi_prefers_the_higher_scoring_split() {
        let spm = minimal_spm();
        // "▁world" absent → Viterbi over ▁wor(-4.0) + ld(-5.5) vs
        // single-char unknowns; the two-piece split must win.
        let ids = spm.word_ids("world");
        assert_eq!(ids, vec![spm.piece_id["▁wor"], spm.piece_id["ld"]]);
    }

    #[test]
    fn consecutive_unknowns_fuse_into_one_unk() {
        let spm = minimal_spm();
        // The metaspace is a known piece; the "xyz" run fuses to a
        // single [UNK] (gem spec: CLS + ▁ + [UNK] + SEP → length 4).
        let ids = spm.word_ids("xyz");
        assert_eq!(ids, vec![spm.piece_id["▁"], spm.unk]);
        let framed = spm.encode_words(&["xyz"]);
        assert_eq!(framed.len(), 4);
    }

    #[test]
    fn framing_and_mask() {
        let spm = minimal_spm();
        let ids = spm.encode_words(&["hello"]);
        assert_eq!(ids.first(), Some(&CLS));
        assert_eq!(ids.last(), Some(&SEP));
        assert_eq!(ids.len(), 3);
        assert!(spm.mask_for(&ids).iter().all(|&m| m == 1));
    }

    #[test]
    fn alignment_marks_word_ownership() {
        let spm = minimal_spm();
        let words = ["hello", "world"];
        let align = spm.alignment(&words);
        assert_eq!(align.first(), Some(&None));
        assert_eq!(align.last(), Some(&None));
        let hello_len = spm.word_ids("hello").len();
        let world_len = spm.word_ids("world").len();
        assert_eq!(align.len(), hello_len + world_len + 2);
        assert!(align[1..1 + hello_len].iter().all(|&a| a == Some(0)));
        assert!(
            align[1 + hello_len..1 + hello_len + world_len]
                .iter()
                .all(|&a| a == Some(1))
        );
    }
}
