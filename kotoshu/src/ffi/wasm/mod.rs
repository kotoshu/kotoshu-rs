//! WASM bindings (feature `wasm`): the engine behind a `KotoshuWasm` JS
//! class, built with wasm-bindgen and packaged as `@kotoshu/wasm` (build
//! half only — npm publication is blocked on org credentials, plan 67 M5;
//! see `kotoshu-wasm/RELEASING.md`).
//!
//! # Shim pattern (parsanol blueprint, plan 66)
//!
//! This module defines the surface; the `kotoshu-wasm` workspace member is
//! the thin cdylib wasm-pack builds — the same shape as the `ruby`
//! feature's `tests/ruby_ext` reference shim, minus the workspace
//! exclusion (wasm-pack needs a package to build), with its own opt-in
//! `wasm` feature so default workspace builds stay dependency-free (P0
//! policy). Parsanol keeps the surface inside its single core crate and
//! runs wasm-pack against it; kotoshu needs the member because the core
//! stays a pure `rlib` consumed by every other binding too.
//!
//! # Exposed API
//!
//! ```js
//! import init, { KotoshuWasm, loadModel, rerank } from "@kotoshu/wasm";
//! await init(); // or: await init(wasmBytes)
//!
//! KotoshuWasm.VERSION; // => "0.1.0" (kotoshu crate version)
//!
//! const aff = "..."; // .aff file CONTENTS, not a path (wasm has no fs)
//! const dic = "..."; // .dic file contents
//! const dictionary = new KotoshuWasm(aff, dic);
//! dictionary.correct("hello");    // => true / false
//! dictionary.suggest("hlelo", 5); // => [{ word: "hello", distance: 1,
//!                                 //      confidence: 1.0,
//!                                 //      source: "edit_distance" }, ...]
//!                                 // (the wasm payload compiles the
//!                                 // SymSpell channel out — wasm32 memory
//!                                 // budget — so legacy rows)
//!
//! // Query correction (issue #528): the same result as the native
//! // `kotoshu-query --format json` CLI, byte for byte.
//! dictionary.correctQuery("hlelo wrld", "kotoshu\t10\n", 2, "en");
//! // => { query, corrected, changed, language, edits: [...], alternatives }
//! dictionary.correctQueryJson("hlelo wrld"); // => the canonical JSON string
//!
//! // Semantic reranking (plan 85): the tier artifact pair, fetched by
//! // the host, passed as bytes.
//! const model = loadModel(onnxBytes, vocabJsonBytes); // => KotoshuModel
//! rerank(model, "puppy", "the dog and the cat");      // => f32 in [-1, 1]
//! semanticSuggest(model, "catt", 4); // => [{ word: "cat", score: 1.0 },
//!                                    //      { word: "dog", score: 0.707 }, ...]
//! model.free(); // optional: release before GC
//!
//! // Language detection (plan 102): the LID registry artifact pair.
//! const lid = loadLid(lidOnnxBytes, lidVocabJsonBytes); // => KotoshuLid
//! detectLanguage(lid, "今日はとても良い天気ですね");
//! // => { code: "ja", score: 0.9976 }
//! lid.free(); // optional: release before GC
//!
//! // Language pack (plan 113): one fetch for the whole language.
//! const pack = loadPack(packBytes); // => { dictionary, model }
//! pack.dictionary.correct("hello");  // the KotoshuWasm twin
//! semanticSuggest(pack.model, "catt", 4); // the KotoshuModel twin
//! pack.dictionary.free(); pack.model.free();
//! ```
//!
//! `suggest` returns one plain object per suggestion with exactly the four
//! keys of the gem's `Kotoshu::Suggestions::Suggestion` / the conformance
//! `SUGGESTION_KEYS`: `word` (string), `distance` (number),
//! `confidence` (number in `[0, 1]`) and `source` (string, one of
//! `symspell`, `edit_distance`, `phonetic`, `keyboard_proximity`, `ngram`) —
//! the same
//! row shape `ffi::ruby` hashes and the frozen vectors use. `limit` may be
//! omitted (defaults to 5, the gem's `Spellchecker#suggest` default).
//!
//! # Model reranking and generation
//!
//! `loadModel`/`rerank` expose the int8-per-row embedding tiers (the
//! `mini`/`fluency` artifacts) in pure Rust — no onnxruntime, which a
//! browser cannot host; `kotoshu::rerank::int8_model` walks the ONNX
//! protobuf directly and dequantizes rows on the fly. The dictionary
//! surface above is untouched by this.
//!
//! `semanticSuggest` adds the generation half: where dictionary sweeps
//! can only reorder candidates that already look like the misspelling,
//! the embedding space produces the right word outright — an
//! out-of-vocabulary typo embeds through its character n-grams and the
//! nearest vocabulary rows are that word ("catt" → cat). Rows are plain
//! `{ word, score }` objects, score-descending, the query word itself
//! excluded; the sweep is one pass over the vocabulary (`V × d`, the
//! cost of a single rerank probe in the gem).
//!
//! `rerank(model, word, context)` scores `word` against `context` (free
//! text) as the MEAN cosine over the in-vocabulary tokens — the gem's
//! `context_boost` (`0.02 × Σ cosine` over a ±3-word window) is a
//! positive multiple of that mean for any fixed context, so ranking by
//! this score orders candidates exactly as the gem's boost does; the
//! mean additionally stays comparable across contexts of different
//! length. Out-of-vocabulary words — either side — score `0.0` (the
//! gem's `(sim || 0.0)`). The playground derives the gem-shaped
//! adjusted confidence in JS: `min(confidence + 0.02 × n × score, 1.0)`
//! where `n` is the in-vocab token count.
//!
//! `detectLanguage` (plan 102) completes the model surface with the
//! language-identification model the gem detects document language
//! with: `loadLid` parses the `kotoshu://models/lid/lid-176` artifact
//! pair (≈ 1 MB int8 ONNX + ≈ 1.8 MB sidecar) with
//! [`crate::lid::LidModel`] — the same registry shape as the tiers,
//! scored in pure Rust — and `detectLanguage(lid, text)` returns
//! `{ code, score }`: the top label and its probability, matching the
//! gem's `LanguageIdentifier` (labels equal, scores within the int8
//! drift, ~5e-4) on the frozen parity corpus. The playground proposes
//! the detected language next to the dropdown; it never switches a
//! user's explicit choice silently.
//!
//! Memory: a `KotoshuModel` holds ≈ the tier file's size (mini ≈ 3 MB,
//! fluency ≈ 15 MB — int8 matrix + f32 row scales + vocab map) in wasm
//! linear memory; rows dequantize into ~1.2 KB scratch vectors, never a
//! full fp32 matrix. The memory is freed by ordinary `Drop` when the
//! JS handle is garbage-collected, deterministically on `model.free()`.
//!
//! Engine failures reject the constructor / `loadModel` with a `JsError`
//! carrying the Rust message. Panics surface on `console.error` verbatim via
//! console_error_panic_hook, installed at module start and again in the
//! constructor (`set_once` is idempotent) — panic messages are never
//! swallowed.
//!
//! wasm-bindgen/js-sys types stop at this module: the engine modules stay
//! pure Rust (P0 MECE policy), exactly like the C ABI in `ffi::c` and the
//! magnus types in `ffi::ruby`.

use js_sys::{Array, Object, Reflect};
use wasm_bindgen::{JsError, prelude::*};

use crate::dict::Dictionary;

/// Default suggestion limit when `suggest` is called without one — the
/// gem's `Spellchecker#suggest` default (mirrors `ffi::ruby`).
const DEFAULT_SUGGEST_LIMIT: usize = 5;

/// Route panics to `console.error` with the full message, at module start
/// (the generated bundler glue calls the start export at import time).
/// `private`: the hook must not leak into the public JS surface.
#[wasm_bindgen(start, private)]
fn install_panic_hook() {
    console_error_panic_hook::set_once();
}

/// One loaded dictionary: the JS twin of the `ruby` feature's
/// `Kotoshu::Native::Dictionary` — same engine, same suggestion-row shape.
#[wasm_bindgen]
pub struct KotoshuWasm {
    dictionary: Dictionary,
}

/// One suggestion row: a fresh plain object with `fields` set. Setting a
/// plain-named field on a fresh object cannot fail; a panic here (routed to
/// `console.error`) would mean engine misuse, not bad input.
fn suggestion_row(fields: &[(&str, JsValue)]) -> JsValue {
    let row = Object::new();
    for (key, value) in fields {
        Reflect::set(&row, &JsValue::from(*key), value).expect("Reflect::set on a fresh object");
    }
    row.into()
}

#[wasm_bindgen]
impl KotoshuWasm {
    /// The engine (kotoshu crate) version. The npm package version line is
    /// independent per package (parsanol policy) — its `package.json`
    /// governs the published version, not this constant.
    #[wasm_bindgen(js_name = "VERSION", getter)]
    pub fn version() -> String {
        env!("CARGO_PKG_VERSION").to_owned()
    }

    /// Load a dictionary from the string CONTENTS of its `.aff` and `.dic`
    /// sources (wasm has no filesystem). Byte-symmetric with a path load:
    /// the pair is decoded per the `.aff` `SET` line exactly like
    /// [`Dictionary::load`], so hosts holding UTF-8 sources pass them
    /// through verbatim; hosts holding legacy-encoded dictionaries decode
    /// them per `SET` first (and hand the `.aff` over as UTF-8).
    ///
    /// Failures reject with the Rust error message.
    #[wasm_bindgen(constructor)]
    pub fn new(aff_source: &str, dic_source: &str) -> Result<KotoshuWasm, JsError> {
        // Idempotent — also installed at module start; the constructor is
        // the first thing every caller runs, so the hook is in place
        // before any engine work even if the start function was skipped.
        console_error_panic_hook::set_once();
        Dictionary::load_from_sources(aff_source, dic_source)
            .map(|dictionary| Self { dictionary })
            .map_err(|error| JsError::new(&error.to_string()))
    }

    /// Whether `word` is spelled correctly per this dictionary (the gem's
    /// `correct?`).
    pub fn correct(&self, word: &str) -> bool {
        self.dictionary.correct(word)
    }

    /// Ranked suggestions for `word` (the gem's `suggest`): a plain array,
    /// one row per suggestion — see the module docs for the row shape.
    /// `limit` defaults to 5 when omitted.
    pub fn suggest(&self, word: &str, limit: Option<usize>) -> Array {
        let limit = limit.unwrap_or(DEFAULT_SUGGEST_LIMIT);
        self.dictionary
            .suggest(word, limit)
            .into_iter()
            .map(|suggestion| {
                suggestion_row(&[
                    ("word", JsValue::from(suggestion.word)),
                    ("distance", JsValue::from(suggestion.distance)),
                    ("confidence", JsValue::from(suggestion.confidence)),
                    ("source", JsValue::from(suggestion.source.as_str())),
                ])
            })
            .collect()
    }

    /// Correct a search query word by word (the `kotoshu::query`
    /// contract): returns a plain object with the same shape and key
    /// order as `correctQueryJson` — `query`, `corrected`, `changed`,
    /// `language`, `edits` (each with `token`, `replacement`, `start`,
    /// `end`, `char_start`, `char_end`, `distance`, `confidence`,
    /// `source`, `alternatives`) and `alternatives` (runner-up whole
    /// queries, up to three). Offsets are UTF-8 byte offsets into the
    /// original query (`char_start`/`char_end` are character offsets).
    ///
    /// `vocabulary_source` is the TEXT CONTENTS of a domain vocabulary
    /// (`term` or `term<TAB>frequency` per line, `#` comments) — terms
    /// are protected from correction and join the candidate slate.
    /// `max_edits` defaults to 2; `language` is recorded in the result.
    /// A malformed vocabulary rejects with the Rust message.
    #[wasm_bindgen(js_name = "correctQuery")]
    pub fn correct_query(
        &self,
        query: &str,
        vocabulary_source: Option<String>,
        max_edits: Option<usize>,
        language: Option<String>,
    ) -> Result<JsValue, JsError> {
        let result = run_correct_query(
            &self.dictionary,
            query,
            vocabulary_source.as_deref(),
            max_edits,
            language,
        )?;
        Ok(query_correction_value(&result))
    }

    /// The canonical JSON rendering of [`Self::correct_query`] — compact,
    /// fixed key order, confidence rounded to six decimals. Byte-identical
    /// to the CLI's `--format json` output for the same dictionary, query
    /// and options (the parity test in `scripts/wasm_node_smoke.mjs`
    /// checks it against the native rendering).
    #[wasm_bindgen(js_name = "correctQueryJson")]
    pub fn correct_query_json(
        &self,
        query: &str,
        vocabulary_source: Option<String>,
        max_edits: Option<usize>,
        language: Option<String>,
    ) -> Result<String, JsError> {
        let result = run_correct_query(
            &self.dictionary,
            query,
            vocabulary_source.as_deref(),
            max_edits,
            language,
        )?;
        Ok(result.to_json())
    }
}

/// Build the JS value for a corrected token candidate (exact JSON
/// rendering key order: `word`, `distance`, `confidence`, `source`).
fn candidate_value(candidate: &crate::query::Candidate) -> JsValue {
    let row = Object::new();
    Reflect::set(
        &row,
        &JsValue::from("word"),
        &JsValue::from(candidate.word.clone()),
    )
    .expect("Reflect::set on a fresh object");
    Reflect::set(
        &row,
        &JsValue::from("distance"),
        &JsValue::from(candidate.distance as u32),
    )
    .expect("Reflect::set on a fresh object");
    Reflect::set(
        &row,
        &JsValue::from("confidence"),
        &JsValue::from(candidate.confidence),
    )
    .expect("Reflect::set on a fresh object");
    Reflect::set(
        &row,
        &JsValue::from("source"),
        &JsValue::from(candidate.source.as_str()),
    )
    .expect("Reflect::set on a fresh object");
    row.into()
}

/// Build the JS value for a correction edit (exact JSON rendering key
/// order: `token`, `replacement`, `start`, `end`, `char_start`,
/// `char_end`, `distance`, `confidence`, `source`, `alternatives`).
fn edit_value(edit: &crate::query::TokenEdit) -> JsValue {
    let row = Object::new();
    let set_str = |key: &str, value: &str| {
        Reflect::set(&row, &JsValue::from(key), &JsValue::from(value.to_owned()))
            .expect("Reflect::set on a fresh object");
    };
    let set_num = |key: &str, value: usize| {
        Reflect::set(&row, &JsValue::from(key), &JsValue::from(value as u32))
            .expect("Reflect::set on a fresh object");
    };
    set_str("token", &edit.token);
    set_str("replacement", &edit.replacement);
    set_num("start", edit.start);
    set_num("end", edit.end);
    set_num("char_start", edit.char_start);
    set_num("char_end", edit.char_end);
    set_num("distance", edit.distance);
    Reflect::set(
        &row,
        &JsValue::from("confidence"),
        &JsValue::from(edit.confidence),
    )
    .expect("Reflect::set on a fresh object");
    set_str("source", edit.source.as_str());
    let alternatives = Array::new();
    for candidate in &edit.alternatives {
        alternatives.push(&candidate_value(candidate));
    }
    Reflect::set(&row, &JsValue::from("alternatives"), &alternatives)
        .expect("Reflect::set on a fresh object");
    row.into()
}

/// Build the JS value for a query correction (exact JSON rendering key
/// order: `query`, `corrected`, `changed`, `language`, `edits`,
/// `alternatives`).
fn query_correction_value(result: &crate::query::QueryCorrection) -> JsValue {
    let row = Object::new();
    Reflect::set(
        &row,
        &JsValue::from("query"),
        &JsValue::from(result.query.clone()),
    )
    .expect("Reflect::set on a fresh object");
    Reflect::set(
        &row,
        &JsValue::from("corrected"),
        &JsValue::from(result.corrected.clone()),
    )
    .expect("Reflect::set on a fresh object");
    Reflect::set(
        &row,
        &JsValue::from("changed"),
        &JsValue::from(result.changed),
    )
    .expect("Reflect::set on a fresh object");
    let language = match &result.language {
        Some(language) => JsValue::from(language.as_str()),
        None => JsValue::NULL,
    };
    Reflect::set(&row, &JsValue::from("language"), &language)
        .expect("Reflect::set on a fresh object");
    let edits = Array::new();
    for edit in &result.edits {
        edits.push(&edit_value(edit));
    }
    Reflect::set(&row, &JsValue::from("edits"), &edits).expect("Reflect::set on a fresh object");
    let alternatives = Array::new();
    for alternative in &result.alternatives {
        alternatives.push(&JsValue::from(alternative.as_str()));
    }
    Reflect::set(&row, &JsValue::from("alternatives"), &alternatives)
        .expect("Reflect::set on a fresh object");
    row.into()
}

/// The core call behind both wasm query-correction exports: parse the
/// optional vocabulary text, run `kotoshu::query::correct_query`.
fn run_correct_query(
    dictionary: &Dictionary,
    query: &str,
    vocabulary_source: Option<&str>,
    max_edits: Option<usize>,
    language: Option<String>,
) -> Result<crate::query::QueryCorrection, JsError> {
    let vocabulary = match vocabulary_source {
        Some(source) => Some(
            crate::query::QueryVocabulary::parse(source)
                .map_err(|error| JsError::new(&error.to_string()))?,
        ),
        None => None,
    };
    let options = crate::query::QueryOptions {
        language: language.as_deref(),
        vocabulary: vocabulary.as_ref(),
        max_edits: max_edits.unwrap_or(crate::query::DEFAULT_MAX_EDITS),
        max_alternatives: crate::query::DEFAULT_MAX_ALTERNATIVES,
        provider: None,
    };
    Ok(crate::query::correct_query(dictionary, query, &options))
}

/// One loaded embedding tier: the wasm twin of the `onnx` feature's
/// ort provider — same artifacts, scored in pure Rust. Handle-shaped:
/// opaque on the JS side, freed by GC or `free()` (see the module docs
/// for the memory footprint).
#[wasm_bindgen]
pub struct KotoshuModel {
    model: crate::rerank::int8_model::Int8Model,
}

/// Load an int8-per-row embedding tier from the byte CONTENTS of its
/// `.onnx` artifact and `.vocab.json` sibling (wasm has no filesystem;
/// the host fetches the pair — mini ≈ 3 MB, fluency ≈ 15 MB). The
/// third optional argument is the byte CONTENTS of the bucket-table
/// sibling artifact (`kotoshu://models/{lang}/buckets`, plan 103), a
/// last-mile OOV aid whose presence turns short-typo queries
/// (`teh` → `the`-like neighbors) from misses into model-generated
/// candidates. Pass `undefined`/`null` to omit. Failures reject with
/// the Rust error message.
#[wasm_bindgen(js_name = "loadModel")]
pub fn load_model(
    model_bytes: &[u8],
    vocab_bytes: &[u8],
    buckets_bytes: Option<Vec<u8>>,
) -> Result<KotoshuModel, JsError> {
    console_error_panic_hook::set_once();
    let mut model = crate::rerank::int8_model::Int8Model::parse(model_bytes, vocab_bytes)
        .map_err(|error| JsError::new(&error.to_string()))?;
    if let Some(bytes) = buckets_bytes.as_deref() {
        model
            .attach_buckets(bytes)
            .map_err(|error| JsError::new(&error.to_string()))?;
    }
    Ok(KotoshuModel { model })
}

/// Score `word` against `context` (free text): the mean cosine over the
/// in-vocabulary context tokens, in `[-1, 1]` — `0.0` when the word or
/// every token is out of vocabulary. Ranking by this score orders
/// candidates as the gem's context boost does; see the module docs.
#[wasm_bindgen]
pub fn rerank(model: &KotoshuModel, word: &str, context: &str) -> f32 {
    model.model.context_score(word, context)
}

/// The `k` nearest vocabulary words to `word` by cosine — semantic
/// candidate GENERATION (see `Int8Model::semantic_neighbors`): one plain
/// `{ word, score }` row per neighbor, score-descending, the query word
/// itself excluded. Empty when `k` is 0 or the word embeds nowhere (out
/// of vocabulary with no in-vocabulary character n-gram). `k` defaults
/// to 5 when omitted.
#[wasm_bindgen(js_name = "semanticSuggest")]
pub fn semantic_suggest(model: &KotoshuModel, word: &str, k: Option<usize>) -> Array {
    let k = k.unwrap_or(DEFAULT_SUGGEST_LIMIT);
    model
        .model
        .semantic_neighbors(word, k)
        .into_iter()
        .map(|(word, score)| {
            suggestion_row(&[
                ("word", JsValue::from(word)),
                ("score", JsValue::from(score)),
            ])
        })
        .collect()
}

/// One loaded typo bi-encoder (plan 131): the frozen char-BiGRU
/// artifact plus its char-vocab sibling, scored in pure Rust (no ort,
/// no filesystem — the host fetches the pair, ≈ 0.5 MB together).
/// Handle-shaped like [`KotoshuModel`].
#[wasm_bindgen]
pub struct KotoshuTypo {
    engine: crate::typo::TypoEngine,
}

/// Load the typo bi-encoder from the byte CONTENTS of its `.onnx`
/// artifact and `.vocab.json` sibling. Failures reject with the Rust
/// error message.
#[wasm_bindgen(js_name = "loadTypo")]
pub fn load_typo(model_bytes: &[u8], char_vocab_bytes: &[u8]) -> Result<KotoshuTypo, JsError> {
    console_error_panic_hook::set_once();
    let model = crate::typo::TypoModel::parse(model_bytes, char_vocab_bytes)
        .map_err(|error| JsError::new(&error.to_string()))?;
    Ok(KotoshuTypo {
        engine: crate::typo::TypoEngine::new(model),
    })
}

/// The hybrid suggestion slate for `word` (plan 131): the bi-encoder
/// retrieves the top-20 vocabulary candidates, the fastText tier
/// rescores them by cosine to the typo, and the top `k` return as
/// `{ word, score }` rows, score-descending, the typo itself excluded.
/// `k` defaults to 5. The FIRST call against a given tier builds the
/// derived vocabulary matrix (~5 s per 100k words on desktop; one-time,
/// cached on the handle) — subsequent calls are single-milliseconds.
/// Returns an empty array when the typo is outside the tier's
/// vocabulary (the hybrid's in-vocab rule).
#[wasm_bindgen(js_name = "typoSuggest")]
pub fn typo_suggest(
    typo: &KotoshuTypo,
    model: &KotoshuModel,
    word: &str,
    k: Option<usize>,
) -> Array {
    let k = k.unwrap_or(DEFAULT_SUGGEST_LIMIT);
    typo.engine
        .suggest(&model.model, word, k)
        .map(|rows| {
            rows.into_iter()
                .map(|(word, score)| {
                    suggestion_row(&[
                        ("word", JsValue::from(word)),
                        ("score", JsValue::from(score)),
                    ])
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Load a whole language in one call from the byte CONTENTS of a
/// `kotoshu://packs/{lang}` pack artifact (plan 113): the
/// length-prefixed section stream the models registry serves as ONE
/// file, replacing the five per-artifact fetches (aff, dic, model,
/// vocab, buckets). Every section footer is sha256-verified before
/// anything is constructed — a corrupt or truncated fetch rejects, it
/// can never half-load a language.
///
/// Returns a plain `{ dictionary, model }` object: `dictionary` is the
/// same handle `new KotoshuWasm(aff, dic)` builds from the pack aff/dic
/// sections, `model` the same handle `loadModel(modelBytes, vocabBytes,
/// bucketsBytes)` builds from the pack model/vocab (+ buckets)
/// sections — byte-identical sources, identical behavior (the parity
/// contract the core specs freeze on the real-derived fixtures). Both
/// handles free with `.free()` exactly like their per-artifact twins.
///
/// Failures reject with the Rust error message.
#[wasm_bindgen(js_name = "loadPack")]
pub fn load_pack(bytes: &[u8]) -> Result<JsValue, JsError> {
    console_error_panic_hook::set_once();
    let loaded = crate::pack::load(bytes).map_err(|error| JsError::new(&error.to_string()))?;
    let out = Object::new();
    // Setting the two handle fields on a fresh object cannot fail; a
    // panic here (routed to console.error) would mean engine misuse.
    Reflect::set(
        &out,
        &JsValue::from("dictionary"),
        &JsValue::from(KotoshuWasm {
            dictionary: loaded.dictionary,
        }),
    )
    .expect("Reflect::set on a fresh object");
    Reflect::set(
        &out,
        &JsValue::from("model"),
        &JsValue::from(KotoshuModel {
            model: loaded.model,
        }),
    )
    .expect("Reflect::set on a fresh object");
    if let Some(model) = loaded.typo {
        Reflect::set(
            &out,
            &JsValue::from("typo"),
            &JsValue::from(KotoshuTypo {
                engine: crate::typo::TypoEngine::new(model),
            }),
        )
        .expect("Reflect::set on a fresh object");
    }
    Ok(out.into())
}

/// One loaded language-identification model: the handle twin of
/// [`crate::lid::LidModel`], same lifecycle as [`KotoshuModel`]
/// (GC or `free()`; footprint ≈ the artifact pair's size).
#[wasm_bindgen]
pub struct KotoshuLid {
    model: crate::lid::LidModel,
}

/// Load the LID model from the byte CONTENTS of its registry artifact
/// pair: the `lid.176.onnx` container and its `lid.176.vocab.json`
/// sidecar (`kotoshu://models/lid/lid-176`, ≈ 1 MB + ≈ 1.8 MB). The
/// wasm twin of [`load_model`]. Failures reject with the Rust error
/// message.
#[wasm_bindgen(js_name = "loadLid")]
pub fn load_lid(model_bytes: &[u8], vocab_bytes: &[u8]) -> Result<KotoshuLid, JsError> {
    console_error_panic_hook::set_once();
    crate::lid::LidModel::parse(model_bytes, vocab_bytes)
        .map(|model| KotoshuLid { model })
        .map_err(|error| JsError::new(&error.to_string()))
}

/// Detect the language of `text`: `{ code, score }` — the top label
/// and its probability, the gem's `LanguageIdentifier` pair (see the
/// module docs for the parity contract). Empty text still scores (the
/// EOS token row), exactly like the gem.
#[wasm_bindgen(js_name = "detectLanguage")]
pub fn detect_language(model: &KotoshuLid, text: &str) -> JsValue {
    let detection = model.model.detect(text);
    suggestion_row(&[
        ("code", JsValue::from(detection.code)),
        ("score", JsValue::from(detection.score)),
    ])
}

// The neural grammar surface riding the `grammar` feature (the wasm
// member enables `kotoshu/grammar` for it): the zh segmenter. The
// neural TAGGER deliberately has no wasm twin — a browser cannot host
// onnxruntime, and the wasm policy is pure-Rust inference only; the
// tagger lives on the ruby/python/native surfaces.
#[cfg(feature = "grammar")]
mod zh {
    use js_sys::Array;
    use wasm_bindgen::{JsError, prelude::*};

    /// One loaded zh segmenter: the wasm twin of the `ruby` feature's
    /// `Kotoshu::Native::ZhSegmenter` — same jieba DAG engine, same
    /// token stream.
    #[wasm_bindgen]
    pub struct KotoshuZhSegmenter {
        inner: crate::grammar::zh_segmenter::ZhSegmenter,
    }

    /// Load the zh segmenter from the TEXT CONTENTS of its jieba
    /// `dict.txt` ("word freq" lines, POS-stripped — wasm has no
    /// filesystem; the host fetches the file). Failures reject with
    /// the Rust error message.
    #[wasm_bindgen(js_name = "loadZhSegmenter")]
    pub fn load_zh_segmenter(dict_text: &str) -> Result<KotoshuZhSegmenter, JsError> {
        console_error_panic_hook::set_once();
        crate::grammar::zh_segmenter::ZhSegmenter::from_bytes(dict_text.as_bytes())
            .map(|inner| KotoshuZhSegmenter { inner })
            .map_err(|error| JsError::new(&error.to_string()))
    }

    #[wasm_bindgen]
    impl KotoshuZhSegmenter {
        /// jieba DAG segmentation of `text`: Han word segments plus
        /// per-character punctuation, whitespace dropped.
        pub fn segment(&self, text: &str) -> Array {
            self.inner
                .segment(text)
                .into_iter()
                .map(JsValue::from)
                .collect()
        }
    }
}
