//! Neural grammar decoder conformance: the tokenizers replay the
//! HF-frozen reference fixtures (the same files the gem specs replay),
//! and the full decode path runs over a mock logits model — softmax
//! confidences, thresholds, the margin gate, and multi-round retagging.

use std::collections::HashMap;

use serde::Deserialize;

use kotoshu::grammar::byte_bpe::ByteBpe;
use kotoshu::grammar::gector_decoder::{
    Correction, DecoderConfig, GectorDecoder, LabelMap, LogitsModel, NeuralError, NeuralTokenizer,
};
use kotoshu::grammar::spm_bpe::SpmBpe;

const SPM_VECTORS: &str = include_str!("../kotoshu/src/grammar/testdata/spm_vectors.json");
const BPE_VECTORS: &str = include_str!("../kotoshu/src/grammar/testdata/bpe_vectors.json");

#[derive(Deserialize)]
struct TokenCase {
    #[serde(default)]
    words: Option<Vec<String>>,
    #[serde(default)]
    text: Option<String>,
    input_ids: Vec<i64>,
    #[serde(default)]
    word_ids: Option<Vec<Option<u32>>>,
}

#[derive(Deserialize)]
struct SpmVectors {
    cls_id: i64,
    sep_id: i64,
    cases: Vec<TokenCase>,
}

fn asset_dir(env_var: &str, default_suffix: &str) -> Option<String> {
    if let Ok(path) = std::env::var(env_var) {
        return std::path::Path::new(&path).exists().then_some(path);
    }
    let home = std::env::var("HOME").ok()?;
    let path = format!("{home}/{default_suffix}");
    std::path::Path::new(&path).exists().then_some(path)
}

#[test]
fn byte_bpe_replays_the_reference_tokenizer() {
    let Some(paths) = asset_dir(
        "KOTOSHU_ROBERTA_VOCAB_DIR",
        ".cache/kotoshu-gec/roberta_tok",
    ) else {
        eprintln!("skip: roberta tokenizer files not downloaded");
        return;
    };
    let bpe = ByteBpe::from_paths(
        &format!("{paths}/vocab.json"),
        &format!("{paths}/merges.txt"),
        false,
    )
    .expect("load roberta tokenizer");

    let cases: Vec<TokenCase> = serde_json::from_str(BPE_VECTORS).expect("parse bpe vectors");
    let mut mismatches = Vec::new();
    for case in &cases {
        if let Some(words) = &case.words {
            let borrowed: Vec<&str> = words.iter().map(String::as_str).collect();
            if bpe.encode_words(&borrowed) != case.input_ids {
                mismatches.push(words.join(" "));
            }
            if let Some(expected) = &case.word_ids
                && bpe.alignment(&borrowed) != *expected
            {
                mismatches.push(format!("align:{}", words.join(" ")));
            }
        }
        if let Some(text) = &case.text
            && bpe.encode(text) != case.input_ids
        {
            mismatches.push(text.to_owned());
        }
    }
    assert!(mismatches.is_empty(), "mismatches: {mismatches:#?}");
}

#[test]
fn spm_bpe_replays_the_reference_tokenizer() {
    let Some(assets) = asset_dir("KOTOSHU_SPM_ASSETS", ".cache/kotoshu-gec/deberta_assets") else {
        eprintln!("skip: deberta assets not generated (run scripts/deberta_spm_convert.py)");
        return;
    };
    let spm = SpmBpe::from_paths(
        &format!("{assets}/pieces.json"),
        &format!("{assets}/charsmap.json"),
    )
    .expect("load deberta spm");

    let vectors: SpmVectors = serde_json::from_str(SPM_VECTORS).expect("parse spm vectors");
    assert_eq!(vectors.cls_id, kotoshu::grammar::spm_bpe::CLS);
    assert_eq!(vectors.sep_id, kotoshu::grammar::spm_bpe::SEP);

    let mut mismatches = Vec::new();
    for case in &vectors.cases {
        let words = case.words.as_ref().expect("spm vectors are word cases");
        let borrowed: Vec<&str> = words.iter().map(String::as_str).collect();
        if spm.encode_words(&borrowed) != case.input_ids {
            mismatches.push(words.join(" "));
        }
        if let Some(expected) = &case.word_ids
            && spm.alignment(&borrowed) != *expected
        {
            mismatches.push(format!("align:{}", words.join(" ")));
        }
    }
    assert!(mismatches.is_empty(), "mismatches: {mismatches:#?}");
}

/// Fixed per-round logits: row set N is returned on the Nth forward
/// pass. Rows are per TOKEN POSITION — position 0 is the framing id
/// (never read: alignment is None there), so word k reads row k+1.
struct MockModel {
    rounds: Vec<Vec<Vec<f32>>>,
    call: std::cell::Cell<usize>,
}

impl MockModel {
    fn new(rounds: Vec<Vec<Vec<f32>>>) -> Self {
        Self {
            rounds,
            call: std::cell::Cell::new(0),
        }
    }
}

impl LogitsModel for MockModel {
    fn predict_logits(
        &self,
        _input_ids: &[i64],
        _attention_mask: &[i64],
    ) -> Result<Vec<Vec<f32>>, NeuralError> {
        let round = self.call.get();
        self.call.set(round + 1);
        self.rounds
            .get(round)
            .cloned()
            .ok_or_else(|| NeuralError("mock exhausted".to_owned()))
    }
}

struct MockTokenizer {
    pieces_per_word: usize,
}

impl NeuralTokenizer for MockTokenizer {
    fn encode_words(&self, words: &[&str]) -> Vec<i64> {
        let mut ids = vec![1];
        for (i, _) in words.iter().enumerate() {
            ids.extend((i as i64 * self.pieces_per_word as i64..).take(self.pieces_per_word));
        }
        ids.push(2);
        ids
    }

    fn alignment(&self, words: &[&str]) -> Vec<Option<u32>> {
        let mut align = vec![None];
        for (i, _) in words.iter().enumerate() {
            for _ in 0..self.pieces_per_word {
                align.push(Some(i as u32));
            }
        }
        align.push(None);
        align
    }

    fn mask_for(&self, ids: &[i64]) -> Vec<i64> {
        vec![1; ids.len()]
    }

    fn max_positions(&self) -> Option<usize> {
        None
    }
}

fn labels() -> LabelMap {
    LabelMap::from_json(HashMap::from([
        ("0".to_owned(), "$KEEP".to_owned()),
        ("1".to_owned(), "$REPLACE_x".to_owned()),
        ("2".to_owned(), "$DELETE".to_owned()),
    ]))
    .expect("labels carry $KEEP")
}

fn run_decode(
    rounds_logits: Vec<Vec<Vec<f32>>>,
    words: &[&str],
    config: DecoderConfig,
) -> Correction {
    let model = MockModel::new(rounds_logits);
    let tokenizer = MockTokenizer { pieces_per_word: 1 };
    let labels = labels();
    let decoder = GectorDecoder::new(&model, &tokenizer, &labels, None, config);
    decoder.correct(words).expect("decode")
}

#[test]
fn label_map_resolves_keep_and_order() {
    let labels = labels();
    assert_eq!(labels.keep_id(), 0);
    assert_eq!(labels.label_for(1), Some("$REPLACE_x"));
    assert_eq!(labels.label_for(2), Some("$DELETE"));
    assert_eq!(labels.label_for(3), None);
    assert!(LabelMap::from_json(HashMap::from([("0".to_owned(), "$DELETE".to_owned())])).is_none());
}

#[test]
fn decode_applies_confident_replace_then_converges() {
    // round 1: word 0 argmax $REPLACE_x with overwhelming confidence;
    // round 2: everything $KEEP → loop breaks before round 3.
    let correction = run_decode(
        vec![
            vec![
                vec![0.0, 0.0, 0.0],
                vec![0.0, 40.0, 0.0],
                vec![40.0, 0.0, 0.0],
            ],
            vec![
                vec![40.0, 0.0, 0.0],
                vec![40.0, 0.0, 0.0],
                vec![40.0, 0.0, 0.0],
            ],
        ],
        &["a", "b"],
        DecoderConfig {
            rounds: Some(3),
            ..DecoderConfig::default()
        },
    );
    assert_eq!(correction.corrected, vec!["x", "b"]);
    assert_eq!(correction.applied.len(), 1);
    assert!((correction.applied[0].confidence - 1.0).abs() < 1e-9);
}

#[test]
fn decode_honors_the_margin_gate() {
    // Word 0 row (0, 1.0, 0.9): $REPLACE_x is argmax with
    // conf_edit ≈ 0.440, conf_keep ≈ 0.162 — ratio ≈ 2.72.
    // margin 3.0: 3 × 0.162 > 0.440 → blocked.
    let blocked = run_decode(
        vec![vec![
            vec![0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.9],
            vec![40.0, 0.0, 0.0],
        ]],
        &["a", "b"],
        DecoderConfig {
            margin: Some(3.0),
            ..DecoderConfig::default()
        },
    );
    assert_eq!(blocked.corrected, vec!["a", "b"]);
    assert!(blocked.applied.is_empty());

    // margin 2.0: 2 × 0.162 < 0.440 → fires; the fired round always
    // retags (default rounds 2), so supply the all-KEEP second pass.
    let fired = run_decode(
        vec![
            vec![
                vec![0.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.9],
                vec![40.0, 0.0, 0.0],
            ],
            vec![
                vec![40.0, 0.0, 0.0],
                vec![40.0, 0.0, 0.0],
                vec![40.0, 0.0, 0.0],
            ],
        ],
        &["a", "b"],
        DecoderConfig {
            margin: Some(2.0),
            ..DecoderConfig::default()
        },
    );
    assert_eq!(fired.corrected, vec!["x", "b"]);
    assert_eq!(fired.applied.len(), 1);
}

#[test]
fn confident_edits_fire_at_zero_min_confidence() {
    let correction = run_decode(
        vec![
            vec![
                vec![0.0, 0.0, 0.0],
                vec![0.0, 40.0, 0.0],
                vec![40.0, 0.0, 0.0],
            ],
            vec![
                vec![40.0, 0.0, 0.0],
                vec![40.0, 0.0, 0.0],
                vec![40.0, 0.0, 0.0],
            ],
        ],
        &["a", "b"],
        DecoderConfig::default(),
    );
    assert_eq!(correction.corrected, vec!["x", "b"]);
}

/// Real-model E2E through ort: the full Tagger path (SPM tokenizer +
/// int8 ONNX graph + decode) against a shipped model directory.
/// Ignored by default (needs libonnxruntime via KOTOSHU_ORT_DYLIB and
/// KOTOSHU_REAL_GRAMMAR_MODEL pointing at a model dir); mirrors the
/// rerank_integration precedent. Requires the onnx feature.
#[cfg(feature = "onnx")]
#[test]
#[ignore = "needs libonnxruntime and a real model dir"]
fn ort_real_model_decode() {
    let Ok(dir) = std::env::var("KOTOSHU_REAL_GRAMMAR_MODEL") else {
        eprintln!("skip: KOTOSHU_REAL_GRAMMAR_MODEL not set");
        return;
    };
    let tagger = kotoshu::grammar::tagger::Tagger::from_dir(&dir).expect("load tagger");

    // a→à confusion: the model must fire $REPLACE_à on index 2 and
    // converge (the gem's answer for the same words: ["Je","vais","à",
    // "Paris"], applied [[2, "$REPLACE_à", 1.0, 0.0]])
    let words = ["Je", "vais", "a", "Paris"];
    let correction = tagger
        .correct(
            &words,
            DecoderConfig {
                label_thresholds: HashMap::new(),
                ..DecoderConfig::default()
            },
        )
        .expect("decode");
    println!("corrected: {:?}", correction.corrected);
    println!("applied: {:?}", correction.applied);
    assert_eq!(correction.corrected, vec!["Je", "vais", "à", "Paris"]);
    assert_eq!(correction.applied.len(), 1);
    assert_eq!(correction.applied[0].index, 2);
    assert_eq!(correction.applied[0].label, "$REPLACE_à");
    assert!((correction.applied[0].confidence - 1.0).abs() < 1e-6);
}

const ZH_VECTORS: &str = include_str!("../kotoshu/src/grammar/testdata/zh_segment_vectors.json");

#[derive(Deserialize)]
struct ZhVectorFile {
    sentences: Vec<ZhVector>,
}

#[derive(Deserialize)]
struct ZhVector {
    text: String,
    seg: Vec<String>,
}

#[test]
fn zh_segmenter_replays_the_jieba_fixtures() {
    let Some(dict_path) = asset_dir("KOTOSHU_ZH_DICT", ".cache/kotoshu-gec/cjk/zh_dict.txt") else {
        eprintln!("skip: zh dict not built (see TODO.multilang-grammar/05)");
        return;
    };
    let seg =
        kotoshu::grammar::zh_segmenter::ZhSegmenter::from_path(&dict_path).expect("load zh dict");
    let vectors: ZhVectorFile = serde_json::from_str(ZH_VECTORS).expect("parse zh vectors");
    let vectors = vectors.sentences;
    for case in &vectors {
        assert_eq!(seg.segment(&case.text), case.seg, "text: {}", case.text);
    }
}

const SPM_TEXT_VECTORS: &str =
    include_str!("../kotoshu/src/grammar/testdata/spm_text_vectors.json");

#[test]
fn spm_bpe_replays_the_raw_text_path() {
    let Some(assets) = asset_dir("KOTOSHU_SPM_ASSETS", ".cache/kotoshu-gec/deberta_assets") else {
        eprintln!("skip: deberta assets not generated (run scripts/deberta_spm_convert.py)");
        return;
    };
    let spm = SpmBpe::from_paths(
        &format!("{assets}/pieces.json"),
        &format!("{assets}/charsmap.json"),
    )
    .expect("load deberta spm");

    let cases: Vec<TokenCase> = serde_json::from_value(
        serde_json::from_str::<serde_json::Value>(SPM_TEXT_VECTORS)
            .expect("parse spm text vectors")
            .get("cases")
            .cloned()
            .expect("cases key"),
    )
    .expect("spm text cases shape");
    let mut mismatches = Vec::new();
    for case in &cases {
        let Some(text) = &case.text else { continue };
        if spm.encode(text) != case.input_ids {
            mismatches.push(text.clone());
        }
    }
    assert!(mismatches.is_empty(), "mismatches: {mismatches:#?}");
}
