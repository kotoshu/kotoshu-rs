//! The neural detection half of the hybrid grammar checker — the Rust
//! twin of the gem's `Kotoshu::Grammar::Tagger`: a closed-class tagger
//! that runs locally through onnxruntime; nothing leaves the machine.
//!
//! The tagger detects WHICH token is wrong and NAMES the error class;
//! the concrete fix is generated deterministically from the class
//! ([`morphology`] and closed replacement sets).

use crate::grammar::byte_bpe::ByteBpe;
use crate::grammar::gector_decoder::NeuralTokenizer;
use crate::grammar::morphology;
use crate::grammar::spm_bpe::SpmBpe;

/// The tokenizer half of a model dir: deberta-style SPM when
/// pieces.json is present, byte-BPE otherwise.
pub enum GrammarTokenizer {
    Spm(SpmBpe),
    Byte(ByteBpe),
}

impl NeuralTokenizer for GrammarTokenizer {
    fn encode_words(&self, words: &[&str]) -> Vec<i64> {
        match self {
            Self::Spm(t) => t.encode_words(words),
            Self::Byte(t) => t.encode_words(words),
        }
    }

    fn alignment(&self, words: &[&str]) -> Vec<Option<u32>> {
        match self {
            Self::Spm(t) => t.alignment(words),
            Self::Byte(t) => t.alignment(words),
        }
    }

    fn mask_for(&self, ids: &[i64]) -> Vec<i64> {
        match self {
            Self::Spm(t) => t.mask_for(ids),
            Self::Byte(t) => t.mask_for(ids),
        }
    }

    fn max_positions(&self) -> Option<usize> {
        match self {
            // deberta spm windows are the model's training length
            Self::Spm(_) => None,
            // roberta learned positions cap at 514 incl BOS/EOS
            Self::Byte(_) => Some(512),
        }
    }
}

#[derive(Clone, Copy)]
pub struct ClassMessages;

impl ClassMessages {
    pub fn message_for(label: &str) -> &'static str {
        match label {
            "$AGREEMENT_3SG" => "Subject-verb agreement",
            "$AGREEMENT_WAS_WERE" => "was/were agreement",
            "$AGREEMENT_MODAL_OF" => "Use 'have' after a modal",
            "$CAPITALIZATION" => "Capitalization",
            "$ARTICLE" => "Article (a/an)",
            "$DETERMINER_NUMBER" => "Determiner number (this/these)",
            "$SPELLING" => "Possible spelling error",
            _ => "Grammar",
        }
    }
}

/// Deterministic fix candidates for a detected class.
pub fn fix_for(label: &str, word: &str) -> Vec<String> {
    match label {
        "$AGREEMENT_3SG" => {
            let mut fixes = vec![morphology::inflect_3sg(word)];
            let base = morphology::uninflect_3sg(word);
            if !fixes.contains(&base) {
                fixes.push(base);
            }
            fixes
        }
        "$AGREEMENT_WAS_WERE" => vec![if word.eq_ignore_ascii_case("was") {
            "were".to_owned()
        } else {
            "was".to_owned()
        }],
        "$AGREEMENT_MODAL_OF" => vec!["have".to_owned()],
        "$CAPITALIZATION" => vec![morphology::capitalize(word)],
        "$ARTICLE" => vec![if word.eq_ignore_ascii_case("a") {
            "an".to_owned()
        } else {
            "a".to_owned()
        }],
        "$DETERMINER_NUMBER" => vec![if word.eq_ignore_ascii_case("this") {
            "these".to_owned()
        } else {
            "this".to_owned()
        }],
        _ => Vec::new(),
    }
}

/// The model-dir loader and its ort inference — requires the onnx
/// feature, like the gem requires onnxruntime.
#[cfg(feature = "onnx")]
pub mod serving {
    use std::collections::HashMap;
    use std::path::Path;

    use serde_json::Value;

    use super::{ClassMessages, GrammarTokenizer};
    use crate::grammar::byte_bpe::{ByteBpe, ByteBpeError};
    use crate::grammar::gector_decoder::{
        Correction, DecoderConfig, GectorDecoder, LabelMap, LogitsModel, NeuralError,
        NeuralTokenizer,
    };
    use crate::grammar::spm_bpe::{SpmBpe, SpmBpeError};

    /// A model directory laid out as the packaging job writes it:
    /// gec-tagger.int8.onnx, labels.json, (pieces.json + charsmap.json |
    /// vocab.json + merges.txt [+ prefix_space marker]), serving.json.
    pub struct Tagger {
        pub tokenizer: GrammarTokenizer,
        pub model: OrtTaggerModel,
        pub labels: LabelMap,
        pub serving_config: HashMap<String, Value>,
    }

    #[derive(Debug)]
    pub enum TaggerError {
        Io(String),
        Tokenizer(String),
        Labels(String),
        Ort(String),
    }

    impl std::fmt::Display for TaggerError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::Io(m) => write!(f, "io: {m}"),
                Self::Tokenizer(m) => write!(f, "tokenizer: {m}"),
                Self::Labels(m) => write!(f, "labels: {m}"),
                Self::Ort(m) => write!(f, "onnx: {m}"),
            }
        }
    }

    impl std::error::Error for TaggerError {}

    fn read_json(path: &Path) -> Result<Vec<u8>, TaggerError> {
        std::fs::read(path).map_err(|e| TaggerError::Io(format!("read {}: {e}", path.display())))
    }

    impl Tagger {
        pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, TaggerError> {
            let dir = dir.as_ref();
            let labels_bytes = read_json(&dir.join("labels.json"))?;
            let labels: HashMap<String, String> = serde_json::from_slice(&labels_bytes)
                .map_err(|e| TaggerError::Labels(format!("parse labels.json: {e}")))?;
            let labels = LabelMap::from_json(labels)
                .ok_or_else(|| TaggerError::Labels("labels.json lacks $KEEP".to_owned()))?;

            let serving_config: HashMap<String, Value> =
                match std::fs::read(dir.join("serving.json")) {
                    Ok(bytes) => serde_json::from_slice(&bytes)
                        .map_err(|e| TaggerError::Io(format!("parse serving.json: {e}")))?,
                    Err(_) => HashMap::new(),
                };

            let pieces = dir.join("pieces.json");
            let tokenizer = if pieces.exists() {
                GrammarTokenizer::Spm(
                    SpmBpe::from_paths(
                        &pieces.to_string_lossy(),
                        &dir.join("charsmap.json").to_string_lossy(),
                    )
                    .map_err(|SpmBpeError(m)| TaggerError::Tokenizer(m))?,
                )
            } else {
                GrammarTokenizer::Byte(
                    ByteBpe::from_paths(
                        &dir.join("vocab.json").to_string_lossy(),
                        &dir.join("merges.txt").to_string_lossy(),
                        dir.join("prefix_space").exists(),
                    )
                    .map_err(|ByteBpeError(m)| TaggerError::Tokenizer(m))?,
                )
            };

            let model = OrtTaggerModel::load(dir.join("gec-tagger.int8.onnx"))
                .map_err(|e| TaggerError::Ort(e.to_string()))?;

            Ok(Self {
                tokenizer,
                model,
                labels,
                serving_config,
            })
        }

        /// The artifact's serving.json calibration: per-model serving
        /// defaults such as min_confidence. Empty when absent.
        pub fn serving_min_confidence(&self) -> Option<f64> {
            self.serving_config
                .get("min_confidence")
                .and_then(Value::as_f64)
        }

        /// Detect error classes per word: [{index, label}] for
        /// non-$KEEP words (argmax, no confidences).
        pub fn detect(&self, words: &[&str]) -> Result<Vec<(usize, String)>, NeuralError> {
            let ids = self.tokenizer.encode_words(words);
            let align = self.tokenizer.alignment(words);
            let logits = self
                .model
                .predict_logits(&ids, &self.tokenizer.mask_for(&ids))?;

            let mut per_word: HashMap<u32, usize> = HashMap::new();
            for (pos, &word_index) in align.iter().enumerate() {
                let Some(word_index) = word_index else {
                    continue;
                };
                if per_word.contains_key(&word_index) {
                    continue;
                }
                let Some(row) = logits.get(pos) else { continue };
                let mut best = 0usize;
                for (i, &v) in row.iter().enumerate() {
                    if v > row[best] {
                        best = i;
                    }
                }
                per_word.insert(word_index, best);
            }

            let mut out: Vec<(usize, String)> = per_word
                .into_iter()
                .filter_map(|(index, label_id)| {
                    let label = self.labels.label_for(label_id)?;
                    (label != "$KEEP").then(|| (index as usize, label.to_owned()))
                })
                .collect();
            out.sort_by_key(|(index, _)| *index);
            Ok(out)
        }

        /// The full decode: confident corrections over [`DecoderConfig`]
        /// rounds, min_confidence defaulting to the serving calibration.
        pub fn correct(
            &self,
            words: &[&str],
            config: DecoderConfig,
        ) -> Result<Correction, NeuralError> {
            let decoder = GectorDecoder::new(
                &self.model,
                &self.tokenizer,
                &self.labels,
                self.serving_min_confidence(),
                config,
            );
            decoder.correct(words)
        }

        /// The human message for a class.
        pub fn message_for(label: &str) -> &'static str {
            ClassMessages::message_for(label)
        }
    }

    /// The int8 ONNX tagger graph through ort (load-dynamic: the host
    /// supplies libonnxruntime).
    pub struct OrtTaggerModel {
        session: std::sync::Mutex<ort::session::Session>,
    }

    impl OrtTaggerModel {
        pub fn load(path: impl AsRef<Path>) -> Result<Self, NeuralError> {
            crate::rerank::onnx::init_dylib().map_err(|e| NeuralError(e.to_string()))?;
            let session = ort::session::Session::builder()
                .and_then(|mut builder| builder.commit_from_file(path.as_ref()))
                .map_err(|e| NeuralError(format!("open {}: {e}", path.as_ref().display())))?;
            Ok(Self {
                session: std::sync::Mutex::new(session),
            })
        }
    }

    impl LogitsModel for OrtTaggerModel {
        fn predict_logits(
            &self,
            input_ids: &[i64],
            attention_mask: &[i64],
        ) -> Result<Vec<Vec<f32>>, NeuralError> {
            use ort::value::Tensor;

            let n = input_ids.len() as i64;
            let ids = Tensor::from_array(([1i64, n], input_ids.to_vec().into_boxed_slice()))
                .map_err(|e| NeuralError(format!("input_ids tensor: {e}")))?;
            let mask = Tensor::from_array(([1i64, n], attention_mask.to_vec().into_boxed_slice()))
                .map_err(|e| NeuralError(format!("attention_mask tensor: {e}")))?;
            let mut session = self.session.lock().expect("ort session mutex poisoned");
            let outputs = session
                .run(ort::inputs!["input_ids" => ids, "attention_mask" => mask])
                .map_err(|e| NeuralError(format!("run: {e}")))?;
            let (shape, values) = outputs["logits"]
                .try_extract_tensor::<f32>()
                .map_err(|e| NeuralError(format!("logits extract: {e}")))?;
            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            let vocab = *dims
                .last()
                .ok_or_else(|| NeuralError("empty logits shape".to_owned()))?;
            Ok(values.chunks(vocab).map(|row| row.to_vec()).collect())
        }
    }
}

#[cfg(feature = "onnx")]
pub use serving::{OrtTaggerModel, Tagger, TaggerError};

#[cfg(feature = "onnx")]
impl crate::grammar::checker::NeuralDetector for Tagger {
    fn detect(&self, words: &[&str]) -> Vec<(usize, String)> {
        // the inherent Result-returning detect, explicitly qualified;
        // detection failures surface as no findings
        Tagger::detect(self, words).unwrap_or_default()
    }

    fn message_for(&self, label: &str) -> String {
        ClassMessages::message_for(label).to_owned()
    }

    fn fix_for(&self, label: &str, word: &str) -> Vec<String> {
        fix_for(label, word)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fix_for_closed_classes() {
        // the gem keeps both morphology directions (uniq only dedups)
        assert_eq!(fix_for("$AGREEMENT_3SG", "walk"), vec!["walks", "walk"]);
        assert_eq!(fix_for("$AGREEMENT_WAS_WERE", "was"), vec!["were"]);
        assert_eq!(fix_for("$AGREEMENT_WAS_WERE", "were"), vec!["was"]);
        assert_eq!(fix_for("$AGREEMENT_MODAL_OF", "of"), vec!["have"]);
        assert_eq!(fix_for("$CAPITALIZATION", "hello"), vec!["Hello"]);
        assert_eq!(fix_for("$ARTICLE", "a"), vec!["an"]);
        assert_eq!(fix_for("$ARTICLE", "an"), vec!["a"]);
        assert_eq!(fix_for("$DETERMINER_NUMBER", "this"), vec!["these"]);
        assert!(fix_for("$UNKNOWN_CLASS", "word").is_empty());
    }

    #[test]
    fn messages_are_human() {
        assert_eq!(
            ClassMessages::message_for("$AGREEMENT_3SG"),
            "Subject-verb agreement"
        );
        assert_eq!(ClassMessages::message_for("$MYSTERY"), "Grammar");
    }
}
