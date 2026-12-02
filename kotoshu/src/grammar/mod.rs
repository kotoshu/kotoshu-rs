//! Grammar rules engine (TODO.grammar): YAML rules, a rule-based POS
//! tagger, and a recursive sequence matcher — the Rust twin of the
//! Ruby engine, driven by the SAME rule files — plus the neural
//! grammar decoder: the twin tokenizers (SpmBpe, ByteBpe), the
//! morphology fix generators, and the GECToR-style iterative decoder.

pub mod byte_bpe;
pub mod checker;
pub mod gector_decoder;
pub mod morphology;
pub mod pattern_rule;
pub mod pos_tagger;
pub mod spm_bpe;
pub mod tagger;
pub mod zh_segmenter;

pub use checker::{Checker, GrammarError};
