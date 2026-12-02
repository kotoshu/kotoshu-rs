//! Iterative GECToR-style decoding (Omelianchuk et al. 2020) — the
//! Rust twin of the gem's `Kotoshu::Grammar::GectorDecoder`: predict
//! labels, apply confident corrections, re-tag, repeat.

use std::collections::HashMap;

use crate::grammar::morphology;

/// The tokenizer surface the decoder needs (SpmBpe and ByteBpe).
pub trait NeuralTokenizer {
    fn encode_words(&self, words: &[&str]) -> Vec<i64>;
    fn alignment(&self, words: &[&str]) -> Vec<Option<u32>>;
    fn mask_for(&self, ids: &[i64]) -> Vec<i64>;
    /// Roberta-style learned positions cap at 514 incl BOS/EOS; the
    /// decoder truncates ids+alignment to this window (None = no cap).
    fn max_positions(&self) -> Option<usize>;
}

/// The model surface: one forward pass over a token-id window.
pub trait LogitsModel {
    /// Returns the `[sequence, vocab]` logits row set for the single
    /// input sentence.
    fn predict_logits(
        &self,
        input_ids: &[i64],
        attention_mask: &[i64],
    ) -> Result<Vec<Vec<f32>>, NeuralError>;
}

#[derive(Debug)]
pub struct NeuralError(pub String);

impl std::fmt::Display for NeuralError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NeuralError {}

/// labels.json as a id-ordered vector plus the $KEEP id.
pub struct LabelMap {
    by_id: Vec<String>,
    keep_id: usize,
}

impl LabelMap {
    /// `{"0": "$KEEP", "1": "$AGREEMENT_3SG", ...}` — ids must cover
    /// every index and name exactly one $KEEP.
    pub fn from_json(map: HashMap<String, String>) -> Option<Self> {
        let mut entries: Vec<(usize, &String)> = map
            .iter()
            .filter_map(|(id, label)| id.parse::<usize>().ok().map(|i| (i, label)))
            .collect();
        entries.sort_unstable_by_key(|(i, _)| *i);
        let by_id: Vec<String> = entries.into_iter().map(|(_, l)| l.clone()).collect();
        let keep_id = by_id.iter().position(|l| l == "$KEEP")?;
        Some(Self { by_id, keep_id })
    }

    pub fn label_for(&self, id: usize) -> Option<&str> {
        self.by_id.get(id).map(String::as_str)
    }

    pub fn keep_id(&self) -> usize {
        self.keep_id
    }
}

/// One gated edit candidate from a decode round.
#[derive(Clone, Debug, PartialEq)]
pub struct Finding {
    pub index: usize,
    pub label: String,
    pub confidence: f64,
    pub keep_confidence: f64,
}

#[derive(Clone, Debug, Default)]
pub struct DecoderConfig {
    /// apply-and-retag iterations (gem default 2)
    pub rounds: Option<usize>,
    /// skip labels below this softmax; None defers to the artifact's
    /// serving.json calibration before falling back to 0.0
    pub min_confidence: Option<f64>,
    /// per-label minimum confidence (GECToR's dev-tuned thresholds)
    pub label_thresholds: HashMap<String, f64>,
    /// when set, fire an edit only if p(edit) >= margin * p($KEEP)
    pub margin: Option<f64>,
}

pub struct GectorDecoder<'a, M: LogitsModel, T: NeuralTokenizer> {
    model: &'a M,
    tokenizer: &'a T,
    labels: &'a LabelMap,
    rounds: usize,
    min_confidence: f64,
    label_thresholds: HashMap<String, f64>,
    margin: Option<f64>,
}

#[derive(Debug, Default)]
pub struct Correction {
    pub corrected: Vec<String>,
    pub applied: Vec<Finding>,
}

impl<'a, M: LogitsModel, T: NeuralTokenizer> GectorDecoder<'a, M, T> {
    pub fn new(
        model: &'a M,
        tokenizer: &'a T,
        labels: &'a LabelMap,
        serving_min_confidence: Option<f64>,
        config: DecoderConfig,
    ) -> Self {
        let min_confidence = config
            .min_confidence
            .or(serving_min_confidence)
            .unwrap_or(0.0);
        Self {
            model,
            tokenizer,
            labels,
            rounds: config.rounds.unwrap_or(2),
            min_confidence,
            label_thresholds: config.label_thresholds,
            margin: config.margin,
        }
    }

    /// The effective confidence floor for a label.
    pub fn threshold_for(&self, label: &str) -> f64 {
        self.label_thresholds
            .get(label)
            .copied()
            .unwrap_or(self.min_confidence)
    }

    /// Correct a sentence: the corrected token list and the per-round
    /// applied findings.
    pub fn correct(&self, words: &[&str]) -> Result<Correction, NeuralError> {
        let borrowed: Vec<String> = words.iter().map(|w| String::from(*w)).collect();
        Ok(decode_loop(
            &borrowed,
            self.rounds,
            &self.label_thresholds,
            self.min_confidence,
            self.margin,
            |tokens| self.detect_with_confidence(tokens),
        ))
    }

    /// detect() plus softmax confidence per finding: the first
    /// occurrence of each word wins, positions beyond a short logits
    /// window yield no prediction.
    fn detect_with_confidence(&self, words: &[String]) -> Vec<Finding> {
        let borrowed: Vec<&str> = words.iter().map(String::as_str).collect();
        let mut ids = self.tokenizer.encode_words(&borrowed);
        let mut align = self.tokenizer.alignment(&borrowed);
        if let Some(cap) = self.tokenizer.max_positions()
            && ids.len() > cap
        {
            ids.truncate(cap);
            align.truncate(cap);
        }
        let logits = self
            .model
            .predict_logits(&ids, &self.tokenizer.mask_for(&ids))
            .expect("logits model failed");

        let keep_id = self.labels.keep_id();
        let mut per_word: HashMap<u32, (usize, f64, f64)> = HashMap::new();
        for (pos, &word_index) in align.iter().enumerate() {
            let Some(word_index) = word_index else {
                continue;
            };
            if per_word.contains_key(&word_index) {
                continue;
            }
            let Some(row) = logits.get(pos) else {
                continue; // beyond the returned window: no prediction exists
            };
            let row_f64: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
            let max = row_f64.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = row_f64.iter().map(|&v| (v - max).exp()).collect();
            let sum: f64 = exps.iter().sum();
            // argmax keeping the FIRST maximum (Ruby max_by semantics)
            let mut best = 0usize;
            for (i, &v) in row_f64.iter().enumerate() {
                if v > row_f64[best] {
                    best = i;
                }
            }
            per_word.insert(word_index, (best, exps[best] / sum, exps[keep_id] / sum));
        }

        let mut findings: Vec<(usize, Finding)> = per_word
            .into_iter()
            .filter_map(|(index, (label_id, confidence, keep_confidence))| {
                let label = self.labels.label_for(label_id)?;
                if label == "$KEEP" {
                    return None;
                }
                Some((
                    index as usize,
                    Finding {
                        index: index as usize,
                        label: label.to_owned(),
                        confidence: round4(confidence),
                        keep_confidence: round4(keep_confidence),
                    },
                ))
            })
            .collect();
        findings.sort_by_key(|(index, _)| *index);
        findings.into_iter().map(|(_, f)| f).collect()
    }
}

/// The decode loop: predict labels, apply confident corrections
/// right-to-left, re-tag, repeat — stopping early when a round applies
/// nothing. The seam the scripted conformance tests drive.
pub fn decode_loop(
    words: &[String],
    rounds: usize,
    label_thresholds: &HashMap<String, f64>,
    min_confidence: f64,
    margin: Option<f64>,
    mut detect: impl FnMut(&[String]) -> Vec<Finding>,
) -> Correction {
    let mut tokens = words.to_vec();
    let mut applied = Vec::new();
    for _ in 0..rounds {
        let findings = detect(&tokens);
        let (next, round_applied) =
            apply_round(&tokens, &findings, label_thresholds, min_confidence, margin);
        let changed = !round_applied.is_empty();
        applied.extend(round_applied);
        tokens = next;
        if !changed {
            break;
        }
    }
    Correction {
        corrected: tokens,
        applied,
    }
}

/// Gate, sort right-to-left, and apply one round's edits against that
/// round's original positions so DELETE/APPEND/MERGE shifts never
/// stale the indices of edits still to their left (GECToR reference
/// semantics). Returns the new token list and the applied findings.
pub fn apply_round(
    tokens: &[String],
    findings: &[Finding],
    label_thresholds: &HashMap<String, f64>,
    min_confidence: f64,
    margin: Option<f64>,
) -> (Vec<String>, Vec<Finding>) {
    let mut gated: Vec<&Finding> = findings
        .iter()
        .filter(|f| {
            let threshold = label_thresholds
                .get(&f.label)
                .copied()
                .unwrap_or(min_confidence);
            let mut gate = f.confidence >= threshold;
            if let Some(margin) = margin {
                gate &= f.confidence >= margin * f.keep_confidence;
            }
            gate && f.index < tokens.len()
        })
        .collect();
    gated.sort_by_key(|f| std::cmp::Reverse(f.index));

    let mut tokens = tokens.to_vec();
    let mut applied = Vec::new();
    for f in gated {
        if let Some(next) = apply_label(&f.label, &tokens, f.index) {
            tokens = next;
            applied.push(f.clone());
        }
    }
    (tokens, applied)
}

/// Apply one label; returns the new token list or None.
pub fn apply_label(label: &str, tokens: &[String], index: usize) -> Option<Vec<String>> {
    let mut out = tokens.to_vec();
    if let Some(replacement) = label.strip_prefix("$REPLACE_") {
        out[index] = replacement.to_owned();
        return Some(out);
    }
    if let Some(to_append) = label.strip_prefix("$APPEND_") {
        let words: Vec<String> = to_append.split_whitespace().map(str::to_owned).collect();
        out.splice(index + 1..index + 1, words);
        return Some(out);
    }
    if label == "$DELETE" {
        out.remove(index);
        return Some(out);
    }
    match label {
        "$TRANSFORM_VERB_S" => out[index] = morphology::inflect_3sg(&out[index]),
        "$TRANSFORM_VERB_ED" => out[index] = morphology::inflect_past(&out[index]),
        "$TRANSFORM_VERB_ING" => out[index] = morphology::inflect_ing(&out[index]),
        "$TRANSFORM_VERB_BASE" => out[index] = morphology::uninflect_3sg(&out[index]),
        "$TRANSFORM_CASE_CAPITALIZE" => out[index] = morphology::capitalize(&out[index]),
        "$TRANSFORM_CASE_LOWER" => out[index] = out[index].to_lowercase(),
        _ => {
            let merged = label.strip_prefix("$MERGE_")?;
            if index + 1 >= out.len() {
                return None;
            }
            out[index] = merged.to_owned();
            out.remove(index + 1);
        }
    }
    Some(out)
}

/// Ruby `Float#round(4)`.
fn round4(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(thresholds: &[(&str, f64)]) -> HashMap<String, f64> {
        thresholds
            .iter()
            .map(|(l, t)| ((*l).to_owned(), *t))
            .collect()
    }

    fn finding(index: usize, label: &str) -> Finding {
        Finding {
            index,
            label: label.to_owned(),
            confidence: 1.0,
            keep_confidence: 0.0,
        }
    }

    fn apply(tokens: &[&str], findings: &[Finding], thresholds: &[(&str, f64)]) -> Vec<String> {
        let (tokens, _) = apply_round(
            &tokens.iter().map(|t| String::from(*t)).collect::<Vec<_>>(),
            findings,
            &cfg(thresholds),
            0.0,
            None,
        );
        tokens
    }

    #[test]
    fn two_appends_from_one_round_land_at_original_positions() {
        let out = apply(
            &["a", "c"],
            &[finding(0, "$APPEND_b"), finding(1, "$APPEND_d")],
            &[],
        );
        assert_eq!(out, vec!["a", "b", "c", "d"]);
    }

    #[test]
    fn later_replace_stays_valid_when_earlier_delete_shifts() {
        let out = apply(
            &["p", "q", "r"],
            &[finding(0, "$DELETE"), finding(2, "$REPLACE_x")],
            &[],
        );
        assert_eq!(out, vec!["q", "x"]);
    }

    #[test]
    fn multiple_deletes_do_not_drift() {
        let out = apply(
            &["a", "b", "c", "d"],
            &[finding(0, "$DELETE"), finding(2, "$DELETE")],
            &[],
        );
        assert_eq!(out, vec!["b", "d"]);
    }

    #[test]
    fn merge_and_replace_in_one_round_go_right_to_left() {
        let out = apply(
            &["a", "b", "c", "d"],
            &[finding(1, "$MERGE_xy"), finding(3, "$REPLACE_z")],
            &[],
        );
        assert_eq!(out, vec!["a", "xy", "z"]);
    }

    #[test]
    fn findings_below_the_label_threshold_are_skipped() {
        let out = apply(
            &["a"],
            &[Finding {
                index: 0,
                label: "$REPLACE_z".to_owned(),
                confidence: 0.5,
                keep_confidence: 0.0,
            }],
            &[("$REPLACE_z", 0.9)],
        );
        assert_eq!(out, vec!["a"]);
    }

    #[test]
    fn margin_gate_fires_only_above_margin_times_keep() {
        let findings = [Finding {
            index: 0,
            label: "$REPLACE_z".to_owned(),
            confidence: 0.3,
            keep_confidence: 0.5,
        }];
        let (tokens, applied) = apply_round(
            &["a".to_owned()],
            &findings,
            &HashMap::new(),
            0.0,
            Some(0.5),
        );
        assert_eq!(tokens, vec!["z"]); // 0.3 >= 0.5 * 0.5
        assert_eq!(applied.len(), 1);

        let blocked = [Finding {
            index: 0,
            label: "$REPLACE_z".to_owned(),
            confidence: 0.24,
            keep_confidence: 0.5,
        }];
        let (tokens, applied) =
            apply_round(&["a".to_owned()], &blocked, &HashMap::new(), 0.0, Some(0.5));
        assert_eq!(tokens, vec!["a"]); // 0.24 < 0.5 * 0.5
        assert!(applied.is_empty());
    }

    #[test]
    fn apply_label_yields_none_for_unknown_labels_and_end_merges() {
        let tokens = vec!["a".to_owned()];
        assert!(apply_label("$NOPE", &tokens, 0).is_none());
        assert!(apply_label("$MERGE_x", &tokens, 0).is_none());
    }

    #[test]
    fn transform_labels_route_through_morphology() {
        let tokens = vec!["walk".to_owned(), "STUDIES".to_owned()];
        let out = apply_label("$TRANSFORM_VERB_S", &tokens, 0).unwrap();
        assert_eq!(out[0], "walks");
        let out = apply_label("$TRANSFORM_CASE_CAPITALIZE", &tokens, 1).unwrap();
        assert_eq!(out[1], "Studies");
        let out = apply_label("$TRANSFORM_CASE_LOWER", &tokens, 1).unwrap();
        assert_eq!(out[1], "studies");
    }

    #[test]
    fn loop_stops_when_a_round_applies_nothing() {
        // the same sub-threshold finding every round must not spin
        let thresholds = cfg(&[("$REPLACE_z", 0.9)]);
        let words = vec!["a".to_owned()];
        let correction = decode_loop(&words, 5, &thresholds, 0.0, None, |_| {
            vec![Finding {
                index: 0,
                label: "$REPLACE_z".to_owned(),
                confidence: 0.5,
                keep_confidence: 0.0,
            }]
        });
        assert_eq!(correction.corrected, vec!["a"]);
        assert!(correction.applied.is_empty());
    }

    #[test]
    fn second_round_sees_the_corrected_tokens() {
        let words = vec!["a".to_owned()];
        let calls = std::cell::RefCell::new(0);
        let correction = decode_loop(&words, 4, &HashMap::new(), 0.0, None, |tokens| {
            *calls.borrow_mut() += 1;
            if tokens[0] == "a" {
                vec![finding(0, "$REPLACE_x")]
            } else {
                Vec::new()
            }
        });
        assert_eq!(correction.corrected, vec!["x"]);
        assert_eq!(correction.applied.len(), 1);
        assert_eq!(*calls.borrow(), 2); // retag ran, found nothing, loop broke
    }
}
