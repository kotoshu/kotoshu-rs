//! Query-correction evaluation harness (issue #528).
//!
//! Reports success@1, MRR and per-query latency for `kotoshu::query`
//! on three sets:
//!
//! - `--synthetic N` — deterministic keyboard-noise single-token queries
//!   built from the dictionary's words: one typo per word (45%
//!   substitution with a QWERTY-adjacent key, 15% insertion of an
//!   adjacent key, 15% deletion, 15% adjacent transposition, 10%
//!   doubled letter). The QWERTY adjacency grid is defined below
//!   (original code: three staggered rows, neighbours within one key
//!   column on the same or an adjacent row).
//! - `--queries N` — multi-word synthetic queries: three dictionary
//!   words with one typo injected into one of them; success@1 means the
//!   corrected query equals the clean query, and offset-exact means the
//!   single edit's byte span equals the injected token's span.
//! - `--pairs FILE` — a JSON pair set `{"source": "...", "pairs":
//!   [{"typo": "...", "correction": "..."}]}` (for example the MIT
//!   GitHub Typo Corpus pair set). Reports coverage (share of pairs
//!   whose typo is a non-word the dictionary flags), success@1 and MRR
//!   on flagged pairs and on all pairs.
//! - `--domain N` (with `--vocabulary FILE`) — typo queries over the domain
//!   vocabulary's terms, plus the share of clean terms left unchanged
//!   (protected).
//!
//! Optional provider artifacts (need a build with `--features model`):
//! `--typo-model/--typo-vocab/--tier/--tier-vocab/--typo-matrix` wire
//! the typo bi-encoder hybrid; `--semantic-tier/--semantic-vocab` wire
//! the semantic embedding tier.
//!
//! ```text
//! cargo run --release --example query_bench -- \
//!   --aff en.aff --dic en.dic --synthetic 1000 --queries 250 --out report.json
//! ```
//!
//! Determinism: the RNG is xorshift64* seeded by `--seed` (default
//! 20270102); the sample, the injected typos and the query order depend
//! only on the seed and the dictionary word list.

use std::path::PathBuf;
use std::time::Instant;

use kotoshu::dict::Dictionary;
use kotoshu::query::{
    CandidateProvider, QueryCorrection, QueryOptions, QueryVocabulary, correct_query,
};
use serde_json::{Value, json};

/// Staggered QWERTY rows: row 0 top (10 keys), row 1 home (9), row 2
/// bottom (7). The column offset models the physical row stagger.
const QWERTY_ROWS: [(&str, f32); 3] = [("qwertyuiop", 0.0), ("asdfghjkl", 0.25), ("zxcvbnm", 0.75)];

fn key_x(row: usize, column: usize) -> f32 {
    column as f32 + QWERTY_ROWS[row].1
}

/// Keys adjacent to `ch` on the staggered QWERTY grid (same row one
/// column left/right; adjacent row columns within 1.05 key widths).
fn keyboard_neighbours(ch: char) -> Vec<char> {
    let mut out = Vec::new();
    let mut origin = None;
    for (row, (keys, _)) in QWERTY_ROWS.iter().enumerate() {
        if let Some(column) = keys.find(ch) {
            origin = Some((row, column));
            break;
        }
    }
    let Some((origin_row, origin_column)) = origin else {
        return out;
    };
    let origin_x = key_x(origin_row, origin_column);
    for (row, (keys, _)) in QWERTY_ROWS.iter().enumerate() {
        if row.abs_diff(origin_row) > 1 {
            continue;
        }
        for (column, candidate) in keys.chars().enumerate() {
            if candidate == ch {
                continue;
            }
            let same_row_adjacent = row == origin_row && column.abs_diff(origin_column) == 1;
            let staggered = row != origin_row && (key_x(row, column) - origin_x).abs() <= 1.05;
            if same_row_adjacent || staggered {
                out.push(candidate);
            }
        }
    }
    out
}

/// xorshift64* — deterministic, tiny, no dependencies.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

const OP_SUBSTITUTION: &str = "substitution";
const OP_INSERTION: &str = "insertion";
const OP_DELETION: &str = "deletion";
const OP_TRANSPOSITION: &str = "transposition";
const OP_DOUBLING: &str = "doubling";

/// Apply one keyboard-noise edit to an ASCII lowercase word.
fn make_typo(word: &str, rng: &mut Rng) -> (String, &'static str) {
    let chars: Vec<char> = word.chars().collect();
    for _ in 0..64 {
        let op = rng.below(100);
        let candidate: String = if op < 45 {
            let position = rng.below(chars.len());
            let neighbours = keyboard_neighbours(chars[position]);
            if neighbours.is_empty() {
                continue;
            }
            let replacement = neighbours[rng.below(neighbours.len())];
            let mut out = chars.clone();
            out[position] = replacement;
            out.into_iter().collect()
        } else if op < 60 {
            let position = rng.below(chars.len() + 1);
            let anchor = chars[position.min(chars.len() - 1)];
            let neighbours = keyboard_neighbours(anchor);
            if neighbours.is_empty() {
                continue;
            }
            let inserted = neighbours[rng.below(neighbours.len())];
            let mut out = chars.clone();
            out.insert(position, inserted);
            out.into_iter().collect()
        } else if op < 75 {
            if chars.len() <= 3 {
                continue;
            }
            let position = rng.below(chars.len());
            let mut out = chars.clone();
            out.remove(position);
            out.into_iter().collect()
        } else if op < 90 {
            if chars.len() < 2 {
                continue;
            }
            let position = rng.below(chars.len() - 1);
            if chars[position] == chars[position + 1] {
                continue;
            }
            let mut out = chars.clone();
            out.swap(position, position + 1);
            out.into_iter().collect()
        } else {
            if chars.len() >= 12 {
                continue;
            }
            let position = rng.below(chars.len());
            let mut out = chars.clone();
            out.insert(position, chars[position]);
            out.into_iter().collect()
        };
        let op_name = if op < 45 {
            OP_SUBSTITUTION
        } else if op < 60 {
            OP_INSERTION
        } else if op < 75 {
            OP_DELETION
        } else if op < 90 {
            OP_TRANSPOSITION
        } else {
            OP_DOUBLING
        };
        if candidate != word
            && candidate.len() >= 2
            && candidate.chars().all(|c| c.is_ascii_lowercase())
        {
            return (candidate, op_name);
        }
    }
    // Fallback: swap the final two characters (always differs for the
    // sampled words, which have distinct trailing characters).
    let mut out = chars;
    let last = out.len() - 1;
    out.swap(last - 1, last);
    (out.into_iter().collect(), OP_TRANSPOSITION)
}

/// Thread CPU time in microseconds (POSIX `clock_gettime` with
/// `CLOCK_THREAD_CPUTIME_ID`): the per-query cost independent of how
/// busy the shared machine is. `None` off Unix.
#[cfg(unix)]
fn thread_cpu_us() -> Option<f64> {
    use std::ffi::c_long;
    #[repr(C)]
    struct Timespec {
        tv_sec: c_long,
        tv_nsec: c_long,
    }
    unsafe extern "C" {
        fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
    }
    // macOS defines CLOCK_THREAD_CPUTIME_ID = 16; Linux = 3.
    #[cfg(target_os = "macos")]
    const CLOCK_THREAD_CPUTIME_ID: i32 = 16;
    #[cfg(not(target_os = "macos"))]
    const CLOCK_THREAD_CPUTIME_ID: i32 = 3;
    let mut timespec = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    let result = unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut timespec) };
    if result != 0 {
        return None;
    }
    Some(timespec.tv_sec as f64 * 1e6 + timespec.tv_nsec as f64 / 1e3)
}

#[cfg(not(unix))]
fn thread_cpu_us() -> Option<f64> {
    None
}

#[derive(Default)]
struct Latency {
    samples: Vec<f64>,
    cpu_samples: Vec<f64>,
}

impl Latency {
    fn record(&mut self, micros: f64, cpu_micros: Option<f64>) {
        self.samples.push(micros);
        if let Some(cpu) = cpu_micros {
            self.cpu_samples.push(cpu);
        }
    }

    fn summary(&mut self) -> Value {
        if self.samples.is_empty() {
            return json!({"mean": 0.0, "p50": 0.0, "p95": 0.0, "cpu_mean": 0.0});
        }
        let n = self.samples.len();
        let mean = self.samples.iter().sum::<f64>() / n as f64;
        self.samples
            .sort_by(|a, b| a.partial_cmp(b).expect("finite latency"));
        let percentile = |p: f64| -> f64 {
            let index = ((p / 100.0) * (n - 1) as f64).round() as usize;
            self.samples[index.min(n - 1)]
        };
        let cpu_mean = if self.cpu_samples.is_empty() {
            0.0
        } else {
            self.cpu_samples.iter().sum::<f64>() / self.cpu_samples.len() as f64
        };
        json!({
            "mean": round3(mean),
            "p50": round3(percentile(50.0)),
            "p95": round3(percentile(95.0)),
            "cpu_mean": round3(cpu_mean),
        })
    }
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

/// 1-based rank of `target` among `[corrected] + alternatives`; 0 when
/// absent.
fn candidate_rank(result: &QueryCorrection, target: &str) -> usize {
    let target = target.to_lowercase();
    if result.corrected.to_lowercase() == target {
        return 1;
    }
    for (index, alternative) in result.alternatives.iter().enumerate() {
        if alternative.to_lowercase() == target {
            return index + 2;
        }
    }
    0
}

fn mrr(reciprocal_sum: f64, count: usize) -> f64 {
    if count == 0 {
        0.0
    } else {
        round6(reciprocal_sum / count as f64)
    }
}

fn rate(hits: usize, count: usize) -> f64 {
    if count == 0 {
        0.0
    } else {
        round6(hits as f64 / count as f64)
    }
}

#[derive(Default)]
struct CliArgs {
    aff: Option<PathBuf>,
    dic: Option<PathBuf>,
    vocab: Option<PathBuf>,
    pairs: Option<PathBuf>,
    synthetic: Option<usize>,
    queries: Option<usize>,
    domain: Option<usize>,
    seed: u64,
    max_edits: usize,
    label: Option<String>,
    out: Option<PathBuf>,
    typo_model: Option<PathBuf>,
    typo_vocab: Option<PathBuf>,
    tier: Option<PathBuf>,
    tier_vocab: Option<PathBuf>,
    typo_matrix: Option<PathBuf>,
    semantic_tier: Option<PathBuf>,
    semantic_vocab: Option<PathBuf>,
    semantic_neighbours: usize,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = CliArgs {
        seed: 20_270_102,
        max_edits: kotoshu::query::DEFAULT_MAX_EDITS,
        semantic_neighbours: 20,
        ..CliArgs::default()
    };
    let mut iter = std::env::args().skip(1);
    while let Some(argument) = iter.next() {
        let mut value = |flag: &str| -> Result<String, String> {
            iter.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        let number = |flag: &str, value: String| -> Result<usize, String> {
            value
                .parse()
                .map_err(|_| format!("{flag} expects a non-negative integer"))
        };
        match argument.as_str() {
            "--aff" => args.aff = Some(PathBuf::from(value("--aff")?)),
            "--dic" => args.dic = Some(PathBuf::from(value("--dic")?)),
            "--vocabulary" | "--vocab" => args.vocab = Some(PathBuf::from(value("--vocabulary")?)),
            "--pairs" => args.pairs = Some(PathBuf::from(value("--pairs")?)),
            "--synthetic" => args.synthetic = Some(number("--synthetic", value("--synthetic")?)?),
            "--queries" => args.queries = Some(number("--queries", value("--queries")?)?),
            "--domain" => args.domain = Some(number("--domain", value("--domain")?)?),
            "--seed" => {
                args.seed = value("--seed")?
                    .parse()
                    .map_err(|_| "--seed expects an unsigned integer".to_owned())?;
            }
            "--max-edits" => args.max_edits = number("--max-edits", value("--max-edits")?)?,
            "--label" => args.label = Some(value("--label")?),
            "--out" => args.out = Some(PathBuf::from(value("--out")?)),
            "--typo-model" => args.typo_model = Some(PathBuf::from(value("--typo-model")?)),
            "--typo-vocab" => args.typo_vocab = Some(PathBuf::from(value("--typo-vocab")?)),
            "--tier" => args.tier = Some(PathBuf::from(value("--tier")?)),
            "--tier-vocab" => args.tier_vocab = Some(PathBuf::from(value("--tier-vocab")?)),
            "--typo-matrix" => args.typo_matrix = Some(PathBuf::from(value("--typo-matrix")?)),
            "--semantic-tier" => {
                args.semantic_tier = Some(PathBuf::from(value("--semantic-tier")?));
            }
            "--semantic-vocab" => {
                args.semantic_vocab = Some(PathBuf::from(value("--semantic-vocab")?));
            }
            "--semantic-neighbours" => {
                args.semantic_neighbours =
                    number("--semantic-neighbours", value("--semantic-neighbours")?)?;
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    if args.aff.is_none() || args.dic.is_none() {
        return Err("--aff and --dic are required (run --help for usage)".to_owned());
    }
    if args.synthetic.is_none()
        && args.queries.is_none()
        && args.pairs.is_none()
        && args.domain.is_none()
    {
        return Err(
            "choose at least one set: --synthetic N, --queries N, --domain N or --pairs FILE"
                .to_owned(),
        );
    }
    Ok(args)
}

fn run() -> Result<(Value, Option<PathBuf>), String> {
    let args = parse_args()?;
    let dictionary = Dictionary::load(
        args.aff.as_ref().expect("validated"),
        args.dic.as_ref().expect("validated"),
    )
    .map_err(|error| format!("cannot load dictionary: {error}"))?;

    let vocabulary = match &args.vocab {
        Some(path) => Some(
            QueryVocabulary::from_path(path)
                .map_err(|error| format!("cannot read vocabulary {}: {error}", path.display()))?,
        ),
        None => None,
    };

    let wants_provider = args.typo_model.is_some() || args.semantic_tier.is_some();
    if wants_provider && !cfg!(feature = "model") {
        return Err(
            "this harness was built without the model feature; rebuild with --features model"
                .to_owned(),
        );
    }
    if args.domain.is_some() && vocabulary.is_none() {
        return Err("--domain needs --vocabulary FILE".to_owned());
    }

    #[cfg(feature = "model")]
    let mut hybrid: Option<(
        kotoshu::typo::TypoEngine,
        kotoshu::rerank::int8_model::Int8Model,
    )> = None;
    #[cfg(feature = "model")]
    let mut semantic: Option<kotoshu::rerank::int8_model::Int8Model> = None;

    #[cfg(feature = "model")]
    {
        use kotoshu::rerank::int8_model::Int8Model;
        use kotoshu::typo::{TypoEngine, TypoModel};
        let read = |path: &PathBuf| {
            std::fs::read(path).map_err(|error| format!("cannot read {}: {error}", path.display()))
        };
        if let (Some(model_path), Some(vocab_path), Some(tier_path), Some(tier_vocab_path)) = (
            &args.typo_model,
            &args.typo_vocab,
            &args.tier,
            &args.tier_vocab,
        ) {
            let typo_model = TypoModel::parse(&read(model_path)?, &read(vocab_path)?)
                .map_err(|error| error.to_string())?;
            let tier = Int8Model::parse(&read(tier_path)?, &read(tier_vocab_path)?)
                .map_err(|error| error.to_string())?;
            let engine = match &args.typo_matrix {
                Some(matrix_path) => {
                    TypoEngine::from_matrix(typo_model, &tier, &read(matrix_path)?)?
                }
                None => TypoEngine::new(typo_model),
            };
            hybrid = Some((engine, tier));
        }
        if let (Some(tier_path), Some(vocab_path)) = (&args.semantic_tier, &args.semantic_vocab) {
            let tier = Int8Model::parse(&read(tier_path)?, &read(vocab_path)?)
                .map_err(|error| error.to_string())?;
            semantic = Some(tier);
        }
    }

    #[cfg(feature = "model")]
    let provider: Option<Box<dyn CandidateProvider + '_>> = match (&hybrid, &semantic) {
        (Some((engine, tier)), None) => {
            Some(Box::new(kotoshu::query::providers::TypoHybridProvider {
                engine,
                tier,
            }))
        }
        (None, Some(model)) => Some(Box::new(kotoshu::query::providers::SemanticProvider {
            model,
            neighbours: args.semantic_neighbours,
        })),
        _ => None,
    };
    #[cfg(not(feature = "model"))]
    let provider: Option<Box<dyn CandidateProvider + '_>> = None;

    let options = QueryOptions {
        language: Some("en"),
        vocabulary: vocabulary.as_ref(),
        max_edits: args.max_edits,
        max_alternatives: kotoshu::query::DEFAULT_MAX_ALTERNATIVES,
        provider: provider.as_deref(),
    };

    #[cfg(feature = "model")]
    let provider_label = if hybrid.is_some() {
        "typo_hybrid"
    } else if semantic.is_some() {
        "semantic"
    } else {
        "none"
    };
    #[cfg(not(feature = "model"))]
    let provider_label = "none";
    let label = args.label.clone().unwrap_or_else(|| {
        let mut parts = vec!["dictionary".to_owned()];
        if vocabulary.is_some() {
            parts.push("vocabulary".to_owned());
        }
        if provider_label != "none" {
            parts.push(provider_label.to_owned());
        }
        parts.join("+")
    });

    // The dictionary's lowercase ASCII words are the sampling pool.
    let mut seen = std::collections::HashSet::new();
    let pool: Vec<String> = dictionary
        .words()
        .iter()
        .filter(|word| {
            (4..=12).contains(&word.chars().count())
                && word.chars().all(|c| c.is_ascii_lowercase())
                && dictionary.correct(word)
        })
        .filter(|word| seen.insert((*word).clone()))
        .cloned()
        .collect();

    if (args.synthetic.unwrap_or(0) > 0 || args.queries.unwrap_or(0) > 0) && pool.is_empty() {
        return Err(
            "the dictionary has no lowercase ASCII words in the 4..=12 character window".to_owned(),
        );
    }

    let mut report = json!({
        "label": label,
        "dictionary_words": dictionary.words().len(),
        "sampling_pool": pool.len(),
        "vocabulary_terms": vocabulary.as_ref().map_or(0, QueryVocabulary::len),
        "provider": provider_label,
        "max_edits": args.max_edits,
        "seed": args.seed,
    });

    // Warm up the lazy dictionary sweep index on words outside any set.
    for warmup in ["warmuup", "warmpup", "zzqxjk"] {
        let _ = correct_query(&dictionary, warmup, &options);
    }

    if let Some(n) = args.synthetic {
        let mut rng = Rng::new(args.seed);
        let mut hits = 0usize;
        let mut reciprocal_sum = 0.0f64;
        let mut nonword_n = 0usize;
        let mut nonword_hits = 0usize;
        let mut nonword_reciprocal = 0.0f64;
        let mut latency = Latency::default();
        let mut op_counts = serde_json::Map::new();
        let mut examples = Vec::new();
        for _ in 0..n {
            let clean = &pool[rng.below(pool.len())];
            let (typo, op) = make_typo(clean, &mut rng);
            let count = op_counts.get(op).and_then(Value::as_u64).unwrap_or(0);
            op_counts.insert(op.to_owned(), json!(count + 1));
            let typo_is_word = dictionary.correct(&typo);
            let cpu_started = thread_cpu_us();
            let started = Instant::now();
            let result = correct_query(&dictionary, &typo, &options);
            latency.record(
                started.elapsed().as_secs_f64() * 1e6,
                cpu_started.zip(thread_cpu_us()).map(|(a, b)| b - a),
            );
            let rank = candidate_rank(&result, clean);
            if rank == 1 {
                hits += 1;
            }
            if rank > 0 {
                reciprocal_sum += 1.0 / rank as f64;
            }
            if !typo_is_word {
                nonword_n += 1;
                if rank == 1 {
                    nonword_hits += 1;
                }
                if rank > 0 {
                    nonword_reciprocal += 1.0 / rank as f64;
                }
            }
            if examples.len() < 5 {
                examples.push(json!({
                    "clean": clean,
                    "typo": typo,
                    "op": op,
                    "corrected": result.corrected,
                    "rank": rank,
                }));
            }
        }
        report["synthetic"] = json!({
            "n": n,
            "ops": Value::Object(op_counts),
            "typo_is_dictionary_word": n - nonword_n,
            "success_at_1": rate(hits, n),
            "mrr": mrr(reciprocal_sum, n),
            "success_at_1_nonword": rate(nonword_hits, nonword_n),
            "mrr_nonword": mrr(nonword_reciprocal, nonword_n),
            "latency_us": latency.summary(),
            "examples": examples,
        });
    }

    if let Some(n) = args.queries {
        let mut rng = Rng::new(args.seed.wrapping_add(0x5157));
        let mut hits = 0usize;
        let mut offset_exact = 0usize;
        let mut reciprocal_sum = 0.0f64;
        let mut nonword_n = 0usize;
        let mut nonword_hits = 0usize;
        let mut latency = Latency::default();
        for _ in 0..n {
            let clean_words: Vec<&String> = (0..3).map(|_| &pool[rng.below(pool.len())]).collect();
            let error_index = rng.below(clean_words.len());
            let (typo, _op) = make_typo(clean_words[error_index], &mut rng);
            let typo_is_word = dictionary.correct(&typo);
            let mut expected_words: Vec<String> =
                clean_words.iter().map(|word| (*word).clone()).collect();
            expected_words[error_index] = typo.clone();
            let query = expected_words.join(" ");
            let expected_offset: usize = expected_words[..error_index]
                .iter()
                .map(|word| word.len() + 1)
                .sum();
            let expected_span = (expected_offset, expected_offset + typo.len());
            let expected_corrected = clean_words
                .iter()
                .map(|word| (*word).as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let cpu_started = thread_cpu_us();
            let started = Instant::now();
            let result = correct_query(&dictionary, &query, &options);
            latency.record(
                started.elapsed().as_secs_f64() * 1e6,
                cpu_started.zip(thread_cpu_us()).map(|(a, b)| b - a),
            );
            let rank = candidate_rank(&result, &expected_corrected);
            if rank == 1 {
                hits += 1;
            }
            if rank > 0 {
                reciprocal_sum += 1.0 / rank as f64;
            }
            if !typo_is_word {
                nonword_n += 1;
                if rank == 1 {
                    nonword_hits += 1;
                }
            }
            if result.edits.len() == 1
                && (result.edits[0].start, result.edits[0].end) == expected_span
            {
                offset_exact += 1;
            }
        }
        report["queries"] = json!({
            "n": n,
            "typo_is_dictionary_word": n - nonword_n,
            "success_at_1": rate(hits, n),
            "success_at_1_nonword": rate(nonword_hits, nonword_n),
            "offset_exact": rate(offset_exact, n),
            "mrr": mrr(reciprocal_sum, n),
            "latency_us": latency.summary(),
        });
    }

    if let Some(n) = args.domain {
        let vocabulary = vocabulary.as_ref().expect("checked");
        let terms: Vec<&str> = vocabulary
            .entries()
            .iter()
            .map(|entry| entry.term.as_str())
            .filter(|term| term.len() >= 2 && term.chars().all(|c| c.is_ascii_alphabetic()))
            .collect();
        if terms.is_empty() || n == 0 {
            report["domain"] =
                json!({"n": 0, "note": "no ASCII alphabetic terms in the vocabulary"});
        } else {
            let without_vocabulary = QueryOptions {
                language: Some("en"),
                vocabulary: None,
                max_edits: args.max_edits,
                max_alternatives: kotoshu::query::DEFAULT_MAX_ALTERNATIVES,
                provider: provider.as_deref(),
            };
            let mut rng = Rng::new(args.seed.wrapping_add(0xd0a1));
            let mut hits = 0usize;
            let mut reciprocal_sum = 0.0f64;
            let mut hits_without = 0usize;
            let mut reciprocal_without = 0.0f64;
            let mut latency = Latency::default();
            for _ in 0..n {
                let term = terms[rng.below(terms.len())].to_lowercase();
                let (typo, _op) = make_typo(&term, &mut rng);
                let cpu_started = thread_cpu_us();
                let started = Instant::now();
                let result = correct_query(&dictionary, &typo, &options);
                latency.record(
                    started.elapsed().as_secs_f64() * 1e6,
                    cpu_started.zip(thread_cpu_us()).map(|(a, b)| b - a),
                );
                let rank = candidate_rank(&result, &term);
                if rank == 1 {
                    hits += 1;
                }
                if rank > 0 {
                    reciprocal_sum += 1.0 / rank as f64;
                }
                let bare = correct_query(&dictionary, &typo, &without_vocabulary);
                let bare_rank = candidate_rank(&bare, &term);
                if bare_rank == 1 {
                    hits_without += 1;
                }
                if bare_rank > 0 {
                    reciprocal_without += 1.0 / bare_rank as f64;
                }
            }
            let mut protected = 0usize;
            let mut protected_without = 0usize;
            for term in &terms {
                let result = correct_query(&dictionary, term, &options);
                if !result.changed && result.corrected == *term {
                    protected += 1;
                }
                let bare = correct_query(&dictionary, term, &without_vocabulary);
                if !bare.changed && bare.corrected == *term {
                    protected_without += 1;
                }
            }
            report["domain"] = json!({
                "n": n,
                "terms_checked_for_protection": terms.len(),
                "success_at_1": rate(hits, n),
                "success_at_1_without_vocabulary": rate(hits_without, n),
                "mrr": mrr(reciprocal_sum, n),
                "mrr_without_vocabulary": mrr(reciprocal_without, n),
                "protected_unchanged": rate(protected, terms.len()),
                "protected_unchanged_without_vocabulary": rate(protected_without, terms.len()),
                "latency_us": latency.summary(),
            });
        }
    }

    if let Some(path) = &args.pairs {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("cannot read pairs {}: {error}", path.display()))?;
        let document: Value = serde_json::from_str(&text)
            .map_err(|error| format!("cannot parse pairs {}: {error}", path.display()))?;
        let pairs = document["pairs"]
            .as_array()
            .ok_or_else(|| "pairs file has no `pairs` array".to_owned())?;
        let total = pairs.len();
        let mut flagged = 0usize;
        let mut flagged_hits = 0usize;
        let mut flagged_reciprocal = 0.0f64;
        let mut all_hits = 0usize;
        let mut all_reciprocal = 0.0f64;
        let mut correction_in_dictionary = 0usize;
        let mut latency = Latency::default();
        for pair in pairs {
            let typo = pair["typo"].as_str().unwrap_or_default();
            let correction = pair["correction"].as_str().unwrap_or_default();
            if typo.is_empty() || correction.is_empty() {
                continue;
            }
            if dictionary.correct(correction) {
                correction_in_dictionary += 1;
            }
            let is_flagged = !dictionary.correct(typo);
            let cpu_started = thread_cpu_us();
            let started = Instant::now();
            let result = correct_query(&dictionary, typo, &options);
            latency.record(
                started.elapsed().as_secs_f64() * 1e6,
                cpu_started.zip(thread_cpu_us()).map(|(a, b)| b - a),
            );
            let rank = candidate_rank(&result, correction);
            if rank == 1 {
                all_hits += 1;
            }
            if rank > 0 {
                all_reciprocal += 1.0 / rank as f64;
            }
            if is_flagged {
                flagged += 1;
                if rank == 1 {
                    flagged_hits += 1;
                }
                if rank > 0 {
                    flagged_reciprocal += 1.0 / rank as f64;
                }
            }
        }
        report["pairs"] = json!({
            "path": path.display().to_string(),
            "source": document["source"].as_str().unwrap_or(""),
            "n": total,
            "typo_flagged": flagged,
            "typo_flagged_rate": rate(flagged, total),
            "correction_in_dictionary": correction_in_dictionary,
            "success_at_1_flagged": rate(flagged_hits, flagged),
            "mrr_flagged": mrr(flagged_reciprocal, flagged),
            "success_at_1_all": rate(all_hits, total),
            "mrr_all": mrr(all_reciprocal, total),
            "latency_us": latency.summary(),
        });
    }

    Ok((report, args.out))
}

fn main() {
    match run() {
        Ok((report, out)) => {
            let text = serde_json::to_string_pretty(&report).expect("serialize report");
            if let Some(path) = out
                && let Err(error) = std::fs::write(&path, format!("{text}\n"))
            {
                eprintln!("query_bench: cannot write {}: {error}", path.display());
                std::process::exit(2);
            }
            println!("{text}");
        }
        Err(message) => {
            eprintln!("query_bench: {message}");
            std::process::exit(2);
        }
    }
}
