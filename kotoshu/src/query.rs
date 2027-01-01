//! Query correction for search: a typo-tolerant "did you mean" layer
//! over the dictionary sweep, an optional domain vocabulary and an
//! optional candidate provider (the typo hybrid or the semantic tier).
//!
//! The contract is word-level: a query is split into letter-initial word
//! tokens (Unicode alphabetic starts; digits and internal apostrophes
//! continue a token), each token the dictionary accepts — or the domain
//! vocabulary protects — is left untouched, and an unrecognised token is
//! replaced by the best candidate from the merged slate. Punctuation,
//! whitespace, casing and every untouched byte of the query pass
//! through verbatim; no query is rewritten semantically and adjacent
//! tokens are never merged or split.
//!
//! # Slate sources
//!
//! - **Dictionary sweep** — the engine's four-strategy candidate pool
//!   (edit distance, phonetic, keyboard proximity, n-gram) via
//!   `suggest::query_slate` (the path `Dictionary::suggest` takes without
//!   the SymSpell frequency channel). The query path pins that slate so
//!   the native and wasm builds return byte-identical results: the wasm
//!   payload compiles the SymSpell channel out for its memory ceiling
//!   and the native ranked composite embeds a 42k-word rank map, while
//!   the frequency tiers used here (top-50 / top-200 / top-1000) are
//!   embedded in both builds. Candidates beyond `max_edits` are dropped.
//! - **Domain vocabulary** — a plain-text file of `term` or
//!   `term<TAB>frequency` lines (`#` comments). A token matching a
//!   vocabulary term (case-insensitively) is protected from correction;
//!   vocabulary terms within `max_edits` of an unrecognised token join
//!   the slate and keep the vocabulary's own casing.
//! - **Provider** — an optional [`CandidateProvider`] the host wires to
//!   the typo bi-encoder hybrid or the semantic embedding tier (see
//!   [`providers`], feature `model`). Provider candidates are filtered
//!   to `1..=max_edits` and merged like the other sources.
//!
//! # Ranking and confidence
//!
//! Candidates are ordered by `(distance, confidence desc, word asc)`;
//! the first is the correction, the next (up to three) are the token's
//! runner-up candidates. `corrected` is the query with every edited
//! token replaced by its first candidate; `alternatives` holds up to
//! `max_alternatives` (default 3) distinct runner-up whole queries
//! obtained by substituting a runner-up for one edited token (empty
//! when nothing was edited).
//!
//! Confidence is the source's own score in `[0, 1]` — the dictionary
//! strategy's normalized score, or for vocabulary terms
//! `similarity × (0.5 + 0.5 × frequency / max_frequency)` where
//! `similarity = 1 − distance / longest_length`, or a provider's mapped
//! score. It is a ranking tie-break and an editable display value, not
//! a calibrated probability, and values from different sources are not
//! on one scale. Confidence is rounded to six decimals so the JSON
//! rendering is stable byte for byte.
//!
//! # Offsets
//!
//! Every edit carries `start`/`end` (UTF-8 byte offsets into the
//! original query, `end` exclusive) and the matching `char_start`/
//! `char_end` character offsets. Replacements are applied left to
//! right; offsets always refer to the ORIGINAL query.
//!
//! # Limits
//!
//! Word-level correction only: no semantic rewriting, no cross-token
//! merging or splitting, no multi-word vocabulary phrases (a term with
//! whitespace is stored but never matches a token), and tokens shorter
//! than two characters or with no letter are never corrected. Real-word
//! typos (a valid word typed for another valid word) are invisible to
//! the dictionary gate unless a provider supplies them.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::Path;

use crate::dict::Dictionary;
use crate::suggest;
use crate::suggest::edit_distance::damerau_with_threshold;

/// Default maximum edit distance for an accepted correction.
pub const DEFAULT_MAX_EDITS: usize = 2;
/// Default number of runner-up whole-query suggestions.
pub const DEFAULT_MAX_ALTERNATIVES: usize = 3;

/// Tokens shorter than this (in characters) are never corrected.
const MIN_TOKEN_CHARS: usize = 2;
/// Candidate slate requested from the dictionary sweep per token.
const DICTIONARY_SLATE: usize = 10;
/// Runner-up candidates reported per token edit.
const MAX_ALTERNATIVES_PER_TOKEN: usize = 3;

/// Damerau-Levenshtein distance between two strings, character-based,
/// returning `None` when the distance exceeds `max_edits`. Case- and
/// accent-sensitive: callers fold first when they want case-insensitive
/// matching.
pub fn edit_distance(a: &str, b: &str, max_edits: usize) -> Option<usize> {
    let left: Vec<char> = a.chars().collect();
    let right: Vec<char> = b.chars().collect();
    damerau_with_threshold(&left, &right, max_edits)
}

/// Which source produced a candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CandidateSource {
    /// The dictionary sweep (edit distance, phonetic, keyboard, n-gram).
    Dictionary,
    /// The loaded domain vocabulary.
    Vocabulary,
    /// The typo bi-encoder hybrid provider.
    TypoHybrid,
    /// The semantic embedding tier provider.
    Semantic,
}

impl CandidateSource {
    /// The wire name used in the JSON rendering.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dictionary => "dictionary",
            Self::Vocabulary => "vocabulary",
            Self::TypoHybrid => "typo_hybrid",
            Self::Semantic => "semantic",
        }
    }
}

/// One candidate correction for a token.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// The candidate word (with its source's casing).
    pub word: String,
    /// Edit distance from the typed token (`1..=max_edits`).
    pub distance: usize,
    /// Source score in `[0, 1]`, rounded to six decimals.
    pub confidence: f64,
    /// Which source produced the candidate.
    pub source: CandidateSource,
}

/// A host-supplied candidate source — the typo hybrid or the semantic
/// tier — plugged into [`correct_query`] through [`QueryOptions`].
///
/// `token` is the typed token exactly as it appears in the query;
/// implementations return candidates with distance `1..=max_edits`
/// (the corrector re-checks the bound and clamps confidence).
pub trait CandidateProvider {
    /// Candidates for an unrecognised token.
    fn candidates(&self, token: &str, max_edits: usize) -> Vec<Candidate>;
}

/// One domain-vocabulary entry.
#[derive(Debug, Clone, PartialEq)]
pub struct VocabularyEntry {
    /// The term as written in the vocabulary file (its casing is kept
    /// when it is suggested as a candidate).
    pub term: String,
    /// Relative frequency or importance; higher ranks higher among
    /// candidates at the same edit distance.
    pub frequency: f64,
}

/// A domain vocabulary: protected words plus candidate words merged into
/// the correction slate.
///
/// Built from a plain-text file: one term per line, optionally followed
/// by a tab and a frequency (`term<TAB>frequency`); blank lines and
/// lines whose first non-space character is `#` are ignored. A missing
/// frequency defaults to `1.0`. Duplicate terms (compared
/// case-insensitively) keep the first-seen spelling and the maximum
/// frequency. Terms are single tokens for matching purposes; a term
/// containing whitespace is stored but never matches a query token.
#[derive(Debug, Clone)]
pub struct QueryVocabulary {
    entries: Vec<VocabularyEntry>,
    index_by_length: HashMap<usize, Vec<usize>>,
    lookup: HashMap<String, usize>,
    max_frequency: f64,
}

impl Default for QueryVocabulary {
    fn default() -> Self {
        Self::new()
    }
}

impl QueryVocabulary {
    /// An empty vocabulary.
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            index_by_length: HashMap::new(),
            lookup: HashMap::new(),
            max_frequency: 0.0,
        }
    }

    /// Parse a vocabulary from its plain-text representation.
    pub fn parse(text: &str) -> Result<Self, VocabularyError> {
        let mut vocabulary = Self::new();
        for (index, raw) in text.lines().enumerate() {
            let line_no = index + 1;
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut fields = line.split('\t');
            let term = fields.next().unwrap_or_default().trim();
            if term.is_empty() {
                return Err(VocabularyError::Line {
                    line: line_no,
                    message: "empty term".to_owned(),
                });
            }
            let frequency = match fields.next() {
                Some(field) => {
                    let field = field.trim();
                    if field.is_empty() {
                        1.0
                    } else {
                        let parsed: f64 = field.parse().map_err(|_| VocabularyError::Line {
                            line: line_no,
                            message: format!("invalid frequency: {field}"),
                        })?;
                        if !parsed.is_finite() || parsed < 0.0 {
                            return Err(VocabularyError::Line {
                                line: line_no,
                                message: format!(
                                    "frequency must be finite and non-negative: {field}"
                                ),
                            });
                        }
                        parsed
                    }
                }
                None => 1.0,
            };
            if fields.next().is_some() {
                return Err(VocabularyError::Line {
                    line: line_no,
                    message: "expected at most two tab-separated fields (term, frequency)"
                        .to_owned(),
                });
            }
            vocabulary.add(term, frequency);
        }
        Ok(vocabulary)
    }

    /// Load a vocabulary file from disk.
    pub fn from_path(path: &Path) -> Result<Self, VocabularyError> {
        let text = std::fs::read_to_string(path).map_err(VocabularyError::Io)?;
        Self::parse(&text)
    }

    /// Add one term. Empty terms are ignored; a non-finite or negative
    /// frequency is clamped to zero; an existing term keeps its first
    /// spelling and takes the maximum frequency.
    pub fn add(&mut self, term: &str, frequency: f64) {
        let term = term.trim();
        if term.is_empty() {
            return;
        }
        let frequency = if frequency.is_finite() && frequency > 0.0 {
            frequency
        } else {
            0.0
        };
        let key = term.to_lowercase();
        if let Some(&entry_index) = self.lookup.get(&key) {
            if frequency > self.entries[entry_index].frequency {
                self.entries[entry_index].frequency = frequency;
            }
            self.max_frequency = self.max_frequency.max(frequency);
            return;
        }
        let entry_index = self.entries.len();
        self.entries.push(VocabularyEntry {
            term: term.to_owned(),
            frequency,
        });
        self.lookup.insert(key, entry_index);
        self.index_by_length
            .entry(term.chars().count())
            .or_default()
            .push(entry_index);
        self.max_frequency = self.max_frequency.max(frequency);
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the vocabulary has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The entries in insertion order.
    pub fn entries(&self) -> &[VocabularyEntry] {
        &self.entries
    }

    /// Whether `term` is in the vocabulary (case-insensitively).
    pub fn contains(&self, term: &str) -> bool {
        self.lookup.contains_key(&term.to_lowercase())
    }

    /// The configured frequency of `term`, if present.
    pub fn frequency(&self, term: &str) -> Option<f64> {
        self.lookup
            .get(&term.to_lowercase())
            .map(|&index| self.entries[index].frequency)
    }

    fn candidates(&self, token: &str, max_edits: usize) -> Vec<Candidate> {
        let token_chars: Vec<char> = token.to_lowercase().chars().collect();
        let token_len = token_chars.len();
        let lowered = token.to_lowercase();
        let min_len = token_len.saturating_sub(max_edits);
        let max_len = token_len + max_edits;
        let mut out = Vec::new();
        for length in min_len..=max_len {
            let Some(indices) = self.index_by_length.get(&length) else {
                continue;
            };
            for &entry_index in indices {
                let entry = &self.entries[entry_index];
                let entry_key = entry.term.to_lowercase();
                if entry_key == lowered {
                    // The protected term itself is not a correction.
                    continue;
                }
                let entry_chars: Vec<char> = entry_key.chars().collect();
                let Some(distance) = damerau_with_threshold(&token_chars, &entry_chars, max_edits)
                else {
                    continue;
                };
                if distance == 0 {
                    continue;
                }
                let longest = token_len.max(length).max(1) as f64;
                let similarity = (1.0 - distance as f64 / longest).clamp(0.0, 1.0);
                let frequency_factor = if self.max_frequency > 0.0 {
                    0.5 + 0.5 * (entry.frequency / self.max_frequency).clamp(0.0, 1.0)
                } else {
                    0.75
                };
                out.push(Candidate {
                    word: entry.term.clone(),
                    distance,
                    confidence: round6(clamp_confidence(similarity * frequency_factor)),
                    source: CandidateSource::Vocabulary,
                });
            }
        }
        out
    }
}

/// Failure to parse or read a domain vocabulary.
#[derive(Debug)]
pub enum VocabularyError {
    /// The file could not be read.
    Io(std::io::Error),
    /// A line could not be parsed.
    Line {
        /// 1-based line number.
        line: usize,
        /// What was wrong with the line.
        message: String,
    },
}

impl fmt::Display for VocabularyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "cannot read vocabulary: {error}"),
            Self::Line { line, message } => write!(f, "vocabulary line {line}: {message}"),
        }
    }
}

impl std::error::Error for VocabularyError {}

/// One applied token edit with its original-query offsets.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenEdit {
    /// The typed token as it appears in the query.
    pub token: String,
    /// The replacement word.
    pub replacement: String,
    /// UTF-8 byte offset of the token start in the original query.
    pub start: usize,
    /// UTF-8 byte offset one past the token end in the original query.
    pub end: usize,
    /// Character offset of the token start in the original query.
    pub char_start: usize,
    /// Character offset one past the token end in the original query.
    pub char_end: usize,
    /// Edit distance between token and replacement.
    pub distance: usize,
    /// Confidence in `[0, 1]` (see the module docs).
    pub confidence: f64,
    /// Which source produced the replacement.
    pub source: CandidateSource,
    /// Runner-up candidates for this token, up to three.
    pub alternatives: Vec<Candidate>,
}

/// The result of [`correct_query`].
#[derive(Debug, Clone, PartialEq)]
pub struct QueryCorrection {
    /// The original query, verbatim.
    pub query: String,
    /// The corrected query (equal to `query` when nothing was edited).
    pub corrected: String,
    /// Whether at least one token was edited.
    pub changed: bool,
    /// The language label recorded from the options, if any.
    pub language: Option<String>,
    /// Applied token edits, left to right in the original query.
    pub edits: Vec<TokenEdit>,
    /// Up to `max_alternatives` runner-up whole queries, distinct from
    /// `corrected` and from each other.
    pub alternatives: Vec<String>,
}

/// Options for [`correct_query`].
pub struct QueryOptions<'a> {
    /// Language label recorded in the result. The loaded dictionary
    /// determines behaviour; no per-language model is loaded here.
    pub language: Option<&'a str>,
    /// Domain vocabulary: protected terms and extra candidates.
    pub vocabulary: Option<&'a QueryVocabulary>,
    /// Maximum edit distance of an accepted correction.
    pub max_edits: usize,
    /// Maximum number of runner-up whole queries.
    pub max_alternatives: usize,
    /// Optional host-supplied candidate source (typo hybrid, semantic).
    pub provider: Option<&'a dyn CandidateProvider>,
}

impl Default for QueryOptions<'_> {
    fn default() -> Self {
        Self {
            language: None,
            vocabulary: None,
            max_edits: DEFAULT_MAX_EDITS,
            max_alternatives: DEFAULT_MAX_ALTERNATIVES,
            provider: None,
        }
    }
}

/// One token span in the original query.
struct TokenRef<'a> {
    text: &'a str,
    start: usize,
    end: usize,
    char_start: usize,
    char_end: usize,
}

/// Split `query` into word tokens. A token starts at a Unicode alphabetic
/// character, continues over alphanumeric characters, and admits an
/// apostrophe only when immediately followed by another alphabetic
/// character (`don't`). Everything else is left outside the tokens.
fn tokenize(query: &str) -> Vec<TokenRef<'_>> {
    let mut tokens = Vec::new();
    let mut chars = query.char_indices().peekable();
    let mut char_index = 0usize;
    while let Some(&(byte_index, ch)) = chars.peek() {
        if !ch.is_alphabetic() {
            chars.next();
            char_index += 1;
            continue;
        }
        let start = byte_index;
        let char_start = char_index;
        let mut end = byte_index;
        let mut char_end = char_index;
        while let Some(&(next_byte, next_char)) = chars.peek() {
            if next_char.is_alphanumeric() {
                chars.next();
                char_index += 1;
                end = next_byte + next_char.len_utf8();
                char_end = char_index;
            } else if next_char == '\'' {
                let mut lookahead = chars.clone();
                lookahead.next();
                if lookahead
                    .peek()
                    .is_some_and(|&(_, after)| after.is_alphabetic())
                {
                    chars.next();
                    char_index += 1;
                    end = next_byte + next_char.len_utf8();
                    char_end = char_index;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        tokens.push(TokenRef {
            text: &query[start..end],
            start,
            end,
            char_start,
            char_end,
        });
    }
    tokens
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CaseShape {
    Preserve,
    Upper,
    Capitalized,
}

fn case_shape(token: &str) -> CaseShape {
    let mut alphabetic = token.chars().filter(|c| c.is_alphabetic());
    let Some(first) = alphabetic.next() else {
        return CaseShape::Preserve;
    };
    if token.chars().all(|c| c.is_uppercase()) {
        return CaseShape::Upper;
    }
    if first.is_uppercase() && token.chars().skip(1).all(|c| c.is_lowercase()) {
        return CaseShape::Capitalized;
    }
    CaseShape::Preserve
}

fn apply_case_shape(shape: CaseShape, word: &str) -> String {
    match shape {
        CaseShape::Preserve => word.to_owned(),
        CaseShape::Upper => word.to_uppercase(),
        CaseShape::Capitalized => {
            let mut chars = word.chars();
            match chars.next() {
                Some(first) => {
                    let mut out: String = first.to_uppercase().collect();
                    out.push_str(chars.as_str());
                    out
                }
                None => String::new(),
            }
        }
    }
}

/// Gather the dictionary-sweep candidates for a token. The same slate
/// `Dictionary::suggest` would use minus the SymSpell frequency channel;
/// an all-uppercase or capitalized token whose direct slate is empty is
/// retried lowercased and the candidates take the token's case shape.
fn dictionary_candidates(dictionary: &Dictionary, token: &str, max_edits: usize) -> Vec<Candidate> {
    let shape = case_shape(token);
    let mut slate = suggest::query_slate(dictionary, token, DICTIONARY_SLATE);
    if slate.is_empty() {
        let lowered = token.to_lowercase();
        if lowered != token {
            slate = suggest::query_slate(dictionary, &lowered, DICTIONARY_SLATE);
        }
    }
    let mut out = Vec::new();
    for suggestion in slate {
        let distance = suggestion.distance as usize;
        if distance == 0 || distance > max_edits {
            continue;
        }
        out.push(Candidate {
            word: apply_case_shape(shape, &suggestion.word),
            distance,
            confidence: round6(clamp_confidence(suggestion.confidence)),
            source: CandidateSource::Dictionary,
        });
    }
    out
}

/// Merge candidates from every source: drop words equal to the token
/// (case-folded), deduplicate by case-folded word keeping the better
/// `(distance, confidence)`, and order by `(distance, confidence desc,
/// word asc)`.
fn merge_candidates(
    token: &str,
    mut candidates: Vec<Candidate>,
    max_edits: usize,
) -> Vec<Candidate> {
    let token_key = token.to_lowercase();
    candidates.retain(|c| {
        !c.word.is_empty()
            && c.distance > 0
            && c.distance <= max_edits
            && c.word.to_lowercase() != token_key
    });
    for candidate in &mut candidates {
        candidate.confidence = round6(clamp_confidence(candidate.confidence));
    }
    // Sort first so the dedup keeps the better candidate deterministically.
    sort_candidates(&mut candidates);
    let mut seen: HashSet<String> = HashSet::new();
    candidates.retain(|c| seen.insert(c.word.to_lowercase()));
    candidates.truncate(1 + MAX_ALTERNATIVES_PER_TOKEN);
    candidates
}

fn sort_candidates(candidates: &mut [Candidate]) {
    candidates.sort_by(|a, b| {
        a.distance
            .cmp(&b.distance)
            .then_with(|| {
                b.confidence
                    .partial_cmp(&a.confidence)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.word.cmp(&b.word))
    });
}

/// Correct a search query.
///
/// See the module documentation for the contract, ranking, confidence
/// and limits. `dictionary` supplies the word list and accepts the
/// protected words; `query` may hold any text (whitespace, punctuation
/// and non-token characters are preserved).
pub fn correct_query(
    dictionary: &Dictionary,
    query: &str,
    options: &QueryOptions<'_>,
) -> QueryCorrection {
    let max_edits = options.max_edits;

    let mut edits: Vec<TokenEdit> = Vec::new();
    for token in tokenize(query) {
        if token.text.chars().count() < MIN_TOKEN_CHARS {
            continue;
        }
        if dictionary.correct(token.text) {
            continue;
        }
        if options
            .vocabulary
            .is_some_and(|vocabulary| vocabulary.contains(token.text))
        {
            continue;
        }
        let mut candidates = dictionary_candidates(dictionary, token.text, max_edits);
        if let Some(vocabulary) = options.vocabulary {
            candidates.extend(vocabulary.candidates(token.text, max_edits));
        }
        if let Some(provider) = options.provider {
            candidates.extend(provider.candidates(token.text, max_edits).into_iter().map(
                |candidate| Candidate {
                    confidence: round6(clamp_confidence(candidate.confidence)),
                    ..candidate
                },
            ));
        }
        let candidates = merge_candidates(token.text, candidates, max_edits);
        if candidates.is_empty() {
            continue;
        }
        let best = &candidates[0];
        edits.push(TokenEdit {
            token: token.text.to_owned(),
            replacement: best.word.clone(),
            start: token.start,
            end: token.end,
            char_start: token.char_start,
            char_end: token.char_end,
            distance: best.distance,
            confidence: best.confidence,
            source: best.source,
            alternatives: candidates[1..].to_vec(),
        });
    }

    let corrected = apply_replacements(query, &edits, |_, edit| edit.replacement.clone());

    let mut alternatives = Vec::new();
    if options.max_alternatives > 0 && !edits.is_empty() {
        // Runner-up whole queries: substitute a runner-up candidate for
        // one edited token, every other edited token keeping its best.
        let mut runner_ups: Vec<(usize, Candidate)> = Vec::new();
        for (edit_index, edit) in edits.iter().enumerate() {
            for candidate in &edit.alternatives {
                runner_ups.push((edit_index, candidate.clone()));
            }
        }
        sort_candidates_by_key(&mut runner_ups);
        let mut seen: HashSet<String> = HashSet::new();
        seen.insert(corrected.clone());
        for (edit_index, candidate) in runner_ups {
            if alternatives.len() >= options.max_alternatives {
                break;
            }
            let variant = apply_replacements(query, &edits, |index, edit| {
                if index == edit_index {
                    candidate.word.clone()
                } else {
                    edit.replacement.clone()
                }
            });
            if seen.insert(variant.clone()) {
                alternatives.push(variant);
            }
        }
    }

    QueryCorrection {
        query: query.to_owned(),
        corrected,
        changed: !edits.is_empty(),
        language: options.language.map(str::to_owned),
        edits,
        alternatives,
    }
}

fn sort_candidates_by_key(runner_ups: &mut [(usize, Candidate)]) {
    runner_ups.sort_by(|(ia, a), (ib, b)| {
        a.distance
            .cmp(&b.distance)
            .then_with(|| {
                b.confidence
                    .partial_cmp(&a.confidence)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.word.cmp(&b.word))
            .then_with(|| ia.cmp(ib))
    });
}

/// Replace every edit span in `query` with the string `replace` returns
/// for that edit's index in `edits`.
fn apply_replacements(
    query: &str,
    edits: &[TokenEdit],
    replace: impl Fn(usize, &TokenEdit) -> String,
) -> String {
    let mut out = String::with_capacity(query.len());
    let mut cursor = 0usize;
    for (index, edit) in edits.iter().enumerate() {
        out.push_str(&query[cursor..edit.start]);
        out.push_str(&replace(index, edit));
        cursor = edit.end;
    }
    out.push_str(&query[cursor..]);
    out
}

fn clamp_confidence(value: f64) -> f64 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    }
}

fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

// ---------------------------------------------------------------------------
// JSON rendering
// ---------------------------------------------------------------------------

impl QueryCorrection {
    /// The canonical JSON rendering of the result — compact, fixed key
    /// order, confidence rounded to six decimals — used by the CLI, the
    /// wasm binding and the parity tests so native and wasm outputs
    /// compare byte for byte.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"query\":");
        push_json_string(&mut out, &self.query);
        out.push_str(",\"corrected\":");
        push_json_string(&mut out, &self.corrected);
        out.push_str(",\"changed\":");
        out.push_str(if self.changed { "true" } else { "false" });
        out.push_str(",\"language\":");
        match &self.language {
            Some(language) => push_json_string(&mut out, language),
            None => out.push_str("null"),
        }
        out.push_str(",\"edits\":[");
        for (index, edit) in self.edits.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            push_edit_json(&mut out, edit);
        }
        out.push_str("],\"alternatives\":[");
        for (index, alternative) in self.alternatives.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            push_json_string(&mut out, alternative);
        }
        out.push_str("]}");
        out
    }
}

fn push_edit_json(out: &mut String, edit: &TokenEdit) {
    out.push_str("{\"token\":");
    push_json_string(out, &edit.token);
    out.push_str(",\"replacement\":");
    push_json_string(out, &edit.replacement);
    out.push_str(",\"start\":");
    out.push_str(&edit.start.to_string());
    out.push_str(",\"end\":");
    out.push_str(&edit.end.to_string());
    out.push_str(",\"char_start\":");
    out.push_str(&edit.char_start.to_string());
    out.push_str(",\"char_end\":");
    out.push_str(&edit.char_end.to_string());
    out.push_str(",\"distance\":");
    out.push_str(&edit.distance.to_string());
    out.push_str(",\"confidence\":");
    push_json_number(out, edit.confidence);
    out.push_str(",\"source\":");
    push_json_string(out, edit.source.as_str());
    out.push_str(",\"alternatives\":[");
    for (index, candidate) in edit.alternatives.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        push_candidate_json(out, candidate);
    }
    out.push_str("]}");
}

fn push_candidate_json(out: &mut String, candidate: &Candidate) {
    out.push_str("{\"word\":");
    push_json_string(out, &candidate.word);
    out.push_str(",\"distance\":");
    out.push_str(&candidate.distance.to_string());
    out.push_str(",\"confidence\":");
    push_json_number(out, candidate.confidence);
    out.push_str(",\"source\":");
    push_json_string(out, candidate.source.as_str());
    out.push('}');
}

fn push_json_string(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_json_number(out: &mut String, value: f64) {
    let rounded = round6(value);
    let mut text = format!("{rounded:.6}");
    while text.ends_with('0') {
        text.pop();
    }
    if text.ends_with('.') {
        text.pop();
    }
    if text.is_empty() || text == "-0" {
        text.clear();
        text.push('0');
    }
    out.push_str(&text);
}

// ---------------------------------------------------------------------------
// Ready-made providers (feature `model`): the typo hybrid and the
// semantic embedding tier.
// ---------------------------------------------------------------------------

#[cfg(feature = "model")]
pub mod providers {
    use super::{
        Candidate, CandidateProvider, CandidateSource, clamp_confidence, edit_distance, round6,
    };
    use crate::rerank::int8_model::Int8Model;
    use crate::typo::TypoEngine;

    /// Cosine mapped from `[-1, 1]` onto `[0, 1]`, rounded.
    fn cosine_confidence(score: f64) -> f64 {
        round6(clamp_confidence((score + 1.0) / 2.0))
    }

    /// The typo bi-encoder hybrid as a query candidate source: the
    /// bi-encoder retrieves the top-20 vocabulary candidates and the
    /// fastText full tier rescores them; candidates within `max_edits`
    /// of the token join the slate with their rescored cosine mapped to
    /// `[0, 1]`.
    pub struct TypoHybridProvider<'a> {
        /// The loaded bi-encoder engine.
        pub engine: &'a TypoEngine,
        /// The paired fastText embedding tier.
        pub tier: &'a Int8Model,
    }

    impl CandidateProvider for TypoHybridProvider<'_> {
        fn candidates(&self, token: &str, max_edits: usize) -> Vec<Candidate> {
            let Some(slate) = self.engine.suggest(self.tier, token, 20) else {
                return Vec::new();
            };
            let mut out = Vec::new();
            for (word, score) in slate {
                let Some(distance) = edit_distance(token, &word, max_edits) else {
                    continue;
                };
                if distance == 0 {
                    continue;
                }
                out.push(Candidate {
                    word,
                    distance,
                    confidence: cosine_confidence(score),
                    source: CandidateSource::TypoHybrid,
                });
            }
            out
        }
    }

    /// The semantic embedding tier as a query candidate source: the
    /// nearest `neighbours` vocabulary words by cosine, filtered to
    /// `max_edits` of the token, with the cosine mapped to `[0, 1]`.
    pub struct SemanticProvider<'a> {
        /// The loaded int8 embedding tier.
        pub model: &'a Int8Model,
        /// How many neighbours to request from the tier.
        pub neighbours: usize,
    }

    impl CandidateProvider for SemanticProvider<'_> {
        fn candidates(&self, token: &str, max_edits: usize) -> Vec<Candidate> {
            let mut out = Vec::new();
            for (word, score) in self.model.semantic_neighbors(token, self.neighbours) {
                let Some(distance) = edit_distance(token, &word, max_edits) else {
                    continue;
                };
                if distance == 0 {
                    continue;
                }
                out.push(Candidate {
                    word,
                    distance,
                    confidence: cosine_confidence(score),
                    source: CandidateSource::Semantic,
                });
            }
            out
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const AFF: &str = "SET UTF-8\nTRY esianrtolcdugmphbyfvkwz\n";
    const DIC: &str = "16\nhello\nworld\nhelp\nheld\nheap\ncat\ncot\ncut\ncast\ncart\ncoat\nkite\nsite\nthe\nstop\ncafé\n";

    fn dictionary() -> Dictionary {
        Dictionary::load_from_sources(AFF, DIC).expect("fixture dictionary loads")
    }

    fn default_result(query: &str) -> QueryCorrection {
        correct_query(&dictionary(), query, &QueryOptions::default())
    }

    #[test]
    fn tokenize_tracks_byte_and_char_offsets() {
        let tokens = tokenize("Teh, wrld! Don't stop.");
        let listed: Vec<(&str, usize, usize, usize, usize)> = tokens
            .iter()
            .map(|t| (t.text, t.start, t.end, t.char_start, t.char_end))
            .collect();
        assert_eq!(
            listed,
            vec![
                ("Teh", 0, 3, 0, 3),
                ("wrld", 5, 9, 5, 9),
                ("Don't", 11, 16, 11, 16),
                ("stop", 17, 21, 17, 21),
            ]
        );
    }

    #[test]
    fn tokenize_handles_non_ascii_offsets() {
        // "café" is 5 bytes / 4 chars; the space is byte 5 / char 4.
        let tokens = tokenize("café hlelo");
        assert_eq!(tokens.len(), 2);
        assert_eq!(
            (tokens[1].text, tokens[1].start, tokens[1].end),
            ("hlelo", 6, 11)
        );
        assert_eq!((tokens[1].char_start, tokens[1].char_end), (5, 10));
    }

    #[test]
    fn corrects_a_single_misspelled_token_with_exact_offsets() {
        let result = default_result("hlelo");
        assert_eq!(result.corrected, "hello");
        assert!(result.changed);
        assert_eq!(result.edits.len(), 1);
        let edit = &result.edits[0];
        assert_eq!(edit.token, "hlelo");
        assert_eq!(edit.replacement, "hello");
        assert_eq!((edit.start, edit.end), (0, 5));
        assert_eq!((edit.char_start, edit.char_end), (0, 5));
        assert_eq!(edit.distance, 1);
        assert_eq!(edit.source, CandidateSource::Dictionary);
        assert!((0.0..=1.0).contains(&edit.confidence));
    }

    #[test]
    fn preserves_punctuation_and_whitespace_around_edits() {
        let result = default_result("  Wrld,  hlelo!");
        assert_eq!(result.corrected, "  World,  hello!");
        assert_eq!(result.edits.len(), 2);
        assert_eq!(result.edits[0].token, "Wrld");
        assert_eq!(result.edits[0].replacement, "World");
        assert_eq!((result.edits[0].start, result.edits[0].end), (2, 6));
        assert_eq!(result.edits[1].token, "hlelo");
        assert_eq!((result.edits[1].start, result.edits[1].end), (9, 14));
    }

    #[test]
    fn edits_are_left_to_right_and_offsets_refer_to_the_original_query() {
        let result = default_result("hlelo wrld");
        assert_eq!(result.corrected, "hello world");
        assert_eq!(result.edits.len(), 2);
        assert_eq!(result.edits[0].start, 0);
        assert_eq!(result.edits[0].end, 5);
        assert_eq!(result.edits[1].start, 6);
        assert_eq!(result.edits[1].end, 10);
    }

    #[test]
    fn non_ascii_token_offsets_are_bytes_and_chars() {
        // Cyrillic: "привт" is 5 chars = 10 bytes; the word "привет" is in
        // a dedicated fixture dictionary.
        let aff = "SET UTF-8\nTRY приветмир\n";
        let dic = "2\nпривет\nмир\n";
        let dict = Dictionary::load_from_sources(aff, dic).expect("cyrillic fixture loads");
        let result = correct_query(&dict, "привт мир", &QueryOptions::default());
        assert_eq!(result.corrected, "привет мир");
        assert_eq!(result.edits.len(), 1);
        let edit = &result.edits[0];
        assert_eq!(edit.token, "привт");
        assert_eq!(edit.replacement, "привет");
        assert_eq!((edit.start, edit.end), (0, 10));
        assert_eq!((edit.char_start, edit.char_end), (0, 5));
    }

    #[test]
    fn ascii_prefix_before_non_ascii_token_keeps_byte_offsets() {
        let result = default_result("café hlelo");
        assert_eq!(result.corrected, "café hello");
        assert_eq!(result.edits.len(), 1);
        assert_eq!(result.edits[0].token, "hlelo");
        assert_eq!((result.edits[0].start, result.edits[0].end), (6, 11));
        assert_eq!(
            (result.edits[0].char_start, result.edits[0].char_end),
            (5, 10)
        );
    }

    #[test]
    fn accepted_query_is_unchanged_with_no_edits_or_alternatives() {
        let result = default_result("hello world");
        assert_eq!(result.corrected, "hello world");
        assert!(!result.changed);
        assert!(result.edits.is_empty());
        assert!(result.alternatives.is_empty());
    }

    #[test]
    fn short_and_digit_tokens_are_never_corrected() {
        let result = default_result("a 12345 hlelo");
        assert_eq!(result.corrected, "a 12345 hello");
        assert_eq!(result.edits.len(), 1);
        assert_eq!(result.edits[0].token, "hlelo");
    }

    #[test]
    fn apostrophe_token_is_single_and_correctable() {
        let dict = Dictionary::load_from_sources(AFF, "2\ndon't\nstop\n").expect("loads");
        let result = correct_query(&dict, "dont stop", &QueryOptions::default());
        assert_eq!(result.corrected, "don't stop");
        assert_eq!(result.edits.len(), 1);
        assert_eq!((result.edits[0].start, result.edits[0].end), (0, 4));
        // A trailing apostrophe is not part of the token.
        let tokens = tokenize("dont' stop");
        assert_eq!(tokens[0].text, "dont");
        assert_eq!(tokens[0].end, 4);
    }

    #[test]
    fn vocabulary_protects_terms_and_supplies_candidates() {
        let mut vocab = QueryVocabulary::new();
        vocab.add("kotoshu", 100.0);
        vocab.add("fasttext", 50.0);
        let dict = dictionary();
        let options = QueryOptions {
            vocabulary: Some(&vocab),
            ..QueryOptions::default()
        };

        // A vocabulary term the dictionary does not know is protected.
        let protected = correct_query(&dict, "kotoshu", &options);
        assert_eq!(protected.corrected, "kotoshu");
        assert!(!protected.changed);
        // Protection is case-insensitive.
        let upper = correct_query(&dict, "KOTOSHU", &options);
        assert!(!upper.changed);

        // A typo of a vocabulary term is corrected from the vocabulary.
        let typo = correct_query(&dict, "kotosuh", &options);
        assert_eq!(typo.corrected, "kotoshu");
        assert_eq!(typo.edits.len(), 1);
        assert_eq!(typo.edits[0].source, CandidateSource::Vocabulary);

        // The vocabulary's spelling and frequency weigh into the slate.
        let freq_typo = correct_query(&dict, "fasttxt", &options);
        assert_eq!(freq_typo.corrected, "fasttext");
        assert_eq!(freq_typo.edits[0].source, CandidateSource::Vocabulary);
    }

    #[test]
    fn vocabulary_respects_max_edits() {
        let mut vocab = QueryVocabulary::new();
        vocab.add("kotoshu", 1.0);
        let dict = dictionary();
        let options = QueryOptions {
            vocabulary: Some(&vocab),
            max_edits: 1,
            ..QueryOptions::default()
        };
        // "kotosu" is one edit away; "kotsuh" is two.
        let near = correct_query(&dict, "kotosu", &options);
        assert_eq!(near.corrected, "kotoshu");
        let far = correct_query(&dict, "kotsuh", &options);
        assert!(!far.changed);
    }

    #[test]
    fn vocabulary_parse_handles_comments_frequencies_and_duplicates() {
        let text = "# domain terms\nGitHub\t100\n\ntokenizer\nkotoshu\t10\nKOTOSHU\t50\n";
        let vocab = QueryVocabulary::parse(text).expect("parses");
        assert_eq!(vocab.len(), 3);
        assert!(vocab.contains("github"));
        assert_eq!(vocab.frequency("github"), Some(100.0));
        assert_eq!(vocab.frequency("tokenizer"), Some(1.0));
        // Duplicate keeps the first spelling and the maximum frequency.
        assert_eq!(vocab.frequency("kotoshu"), Some(50.0));
        let entries = vocab.entries();
        assert_eq!(entries[2].term, "kotoshu");
        assert_eq!(entries[2].frequency, 50.0);
    }

    #[test]
    fn vocabulary_parse_reports_line_errors() {
        let err = QueryVocabulary::parse("ok\t1\nbad\tnot-a-number\n").unwrap_err();
        match err {
            VocabularyError::Line { line, message } => {
                assert_eq!(line, 2);
                assert!(message.contains("invalid frequency"));
            }
            VocabularyError::Io(_) => panic!("expected a line error"),
        }
        let neg = QueryVocabulary::parse("ok\t-1\n").unwrap_err();
        assert!(matches!(neg, VocabularyError::Line { line: 1, .. }));
    }

    #[test]
    fn alternatives_are_distinct_capped_and_distinct_from_corrected() {
        // Many equal-distance candidates ("kat" is one substitution away
        // from cat, cot, cut, kite? no — from cat/cot/cut and site? no).
        let aff = "SET UTF-8\nTRY abcdefghijklmnopqrstuvwxyz\n";
        let dic = "8\ncat\ncot\ncut\nbat\nhat\nmat\nrat\nsat\n";
        let dict = Dictionary::load_from_sources(aff, dic).expect("loads");
        let result = correct_query(&dict, "kat", &QueryOptions::default());
        assert!(result.changed);
        assert_eq!(result.edits.len(), 1);
        assert_eq!(result.edits[0].alternatives.len(), 3);
        assert_eq!(result.alternatives.len(), 3);
        let mut all = vec![result.corrected.clone()];
        all.extend(result.alternatives.iter().cloned());
        let unique: HashSet<&String> = all.iter().collect();
        assert_eq!(unique.len(), 4);
        for alternative in &result.alternatives {
            assert_ne!(alternative, &result.corrected);
        }
        // Every alternative is a real dictionary word.
        for alternative in &result.alternatives {
            assert!(dict.correct(alternative));
        }
    }

    #[test]
    fn multi_token_alternatives_only_substitute_a_runner_up() {
        let result = default_result("hlelo wrld");
        assert_eq!(result.corrected, "hello world");
        assert!(!result.alternatives.is_empty());
        assert!(result.alternatives.len() <= 3);
        for alternative in &result.alternatives {
            let words: Vec<&str> = alternative.split(' ').collect();
            assert_eq!(words.len(), 2);
            // Exactly one side differs from the corrected query.
            assert!(words[0] != "hello" || words[1] != "world");
            assert_ne!(alternative, "hello world");
        }
    }

    #[test]
    fn max_alternatives_zero_suppresses_runner_ups() {
        let options = QueryOptions {
            max_alternatives: 0,
            ..QueryOptions::default()
        };
        let result = correct_query(&dictionary(), "hlelo", &options);
        assert_eq!(result.corrected, "hello");
        assert!(result.alternatives.is_empty());
    }

    #[test]
    fn uppercase_tokens_are_retried_lowercased_and_keep_their_case() {
        let result = default_result("HLELO");
        assert_eq!(result.corrected, "HELLO");
        let capitalized = default_result("Hlelo");
        assert_eq!(capitalized.corrected, "Hello");
    }

    struct FixedProvider;

    impl CandidateProvider for FixedProvider {
        fn candidates(&self, token: &str, max_edits: usize) -> Vec<Candidate> {
            if token == "zxqv" && max_edits >= 1 {
                vec![Candidate {
                    word: "semantic".to_owned(),
                    distance: 1,
                    confidence: 0.5,
                    source: CandidateSource::Semantic,
                }]
            } else {
                Vec::new()
            }
        }
    }

    #[test]
    fn provider_candidates_merge_into_the_slate() {
        let options = QueryOptions {
            provider: Some(&FixedProvider),
            ..QueryOptions::default()
        };
        let result = correct_query(&dictionary(), "zxqv", &options);
        assert_eq!(result.corrected, "semantic");
        assert_eq!(result.edits[0].source, CandidateSource::Semantic);
        assert_eq!(result.edits[0].confidence, 0.5);
    }

    #[test]
    fn json_rendering_is_canonical_and_deterministic() {
        let result = default_result("hlelo wrld");
        let json = result.to_json();
        let expected_prefix = concat!(
            "{\"query\":\"hlelo wrld\",\"corrected\":\"hello world\",\"changed\":true,",
            "\"language\":null,\"edits\":[{\"token\":\"hlelo\",\"replacement\":\"hello\",",
            "\"start\":0,\"end\":5,\"char_start\":0,\"char_end\":5,\"distance\":1,",
            "\"confidence\":"
        );
        assert!(json.starts_with(expected_prefix), "unexpected JSON: {json}");
        assert!(json.contains("\"source\":\"dictionary\""));
        assert!(json.contains("\"alternatives\":["));
        assert_eq!(json, result.to_json());
        // Confidence numbers never carry float noise.
        assert!(!json.contains("000000"));
    }

    #[test]
    fn json_renders_language_and_unchanged_queries() {
        let options = QueryOptions {
            language: Some("en"),
            ..QueryOptions::default()
        };
        let result = correct_query(&dictionary(), "hello", &options);
        assert_eq!(
            result.to_json(),
            "{\"query\":\"hello\",\"corrected\":\"hello\",\"changed\":false,\"language\":\"en\",\"edits\":[],\"alternatives\":[]}"
        );
    }

    #[test]
    fn edit_distance_helper_is_bounded() {
        assert_eq!(edit_distance("hlelo", "hello", 2), Some(1));
        assert_eq!(edit_distance("hlelo", "hello", 0), None);
        assert_eq!(edit_distance("teh", "the", 1), Some(1));
        assert_eq!(edit_distance("abc", "xyz", 2), None);
    }

    #[test]
    fn confidence_is_rounded_to_six_decimals() {
        let mut vocab = QueryVocabulary::new();
        vocab.add("abcdef", 1.0);
        vocab.add("abcdeg", 2.0);
        let dict = Dictionary::load_from_sources(AFF, "1\nzzzzzz\n").expect("loads");
        let options = QueryOptions {
            vocabulary: Some(&vocab),
            ..QueryOptions::default()
        };
        let result = correct_query(&dict, "abcdeh", &options);
        assert!(result.changed);
        let confidence = result.edits[0].confidence;
        assert_eq!(confidence, round6(confidence));
    }
}
