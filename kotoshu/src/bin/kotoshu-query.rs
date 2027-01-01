//! `kotoshu-query` — query correction for search.
//!
//! Corrects a search query word by word against a Hunspell dictionary,
//! an optional domain vocabulary and (with the `model` feature) the typo
//! bi-encoder hybrid or the semantic embedding tier. The library contract
//! is documented in `kotoshu::query`; this binary is the command-line
//! surface with the same results and the canonical JSON rendering.
//!
//! ```text
//! kotoshu-query --aff en.aff --dic en.dic "teh wrld"
//! # => the world
//! kotoshu-query --aff en.aff --dic en.dic --format json "teh wrld"
//! kotoshu-query --aff en.aff --dic en.dic --vocabulary domain.txt -- hlelo
//! ```
//!
//! Exit codes: 0 on success (whether or not the query changed), 2 on
//! usage or input errors.

use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;

use kotoshu::dict::Dictionary;
use kotoshu::query::{
    CandidateProvider, QueryOptions, QueryVocabulary, VocabularyError, correct_query,
};

const USAGE: &str = "\
usage: kotoshu-query --aff FILE --dic FILE [options] [QUERY ...]
       kotoshu-query --aff FILE --dic FILE [options] -- < QUERY

Corrects a search query word by word against a Hunspell dictionary, a
domain vocabulary and (built with the model feature) the typo hybrid or
semantic tier.

Options:
  --aff FILE             Hunspell .aff file (required)
  --dic FILE             Hunspell .dic file (required)
  --vocabulary FILE      domain vocabulary: term or term<TAB>frequency per
                         line; terms are protected and join the slate
  --language LANG        language label recorded in the result (default: en)
  --max-edits N          maximum edit distance of a correction (default: 2)
  --max-alternatives N   runner-up whole queries to return (default: 3)
  --format text|json     output format (default: text)
  -h, --help             print this help
  -V, --version          print the engine version

Hybrid / semantic provider options (need a build with --features model):
  --typo-model FILE --typo-vocab FILE --tier FILE --tier-vocab FILE
  [--typo-matrix FILE]   typo bi-encoder + fastText tier (+ KTM1 matrix)
  --semantic-tier FILE --semantic-vocab FILE [--semantic-neighbours N]
                         int8 embedding tier semantic neighbours

QUERY is the remaining positional text (arguments are joined with a
single space); with no positional arguments the query is read from
stdin. Without --format json, prints the corrected query only.
";

#[derive(Default)]
struct Args {
    aff: Option<PathBuf>,
    dic: Option<PathBuf>,
    vocabulary: Option<PathBuf>,
    language: String,
    max_edits: usize,
    max_alternatives: usize,
    format: String,
    query_parts: Vec<String>,
    typo_model: Option<PathBuf>,
    typo_vocab: Option<PathBuf>,
    tier: Option<PathBuf>,
    tier_vocab: Option<PathBuf>,
    typo_matrix: Option<PathBuf>,
    semantic_tier: Option<PathBuf>,
    semantic_vocab: Option<PathBuf>,
    semantic_neighbours: usize,
}

fn parse_args(raw: Vec<String>) -> Result<Args, String> {
    let mut args = Args {
        language: "en".to_owned(),
        max_edits: kotoshu::query::DEFAULT_MAX_EDITS,
        max_alternatives: kotoshu::query::DEFAULT_MAX_ALTERNATIVES,
        format: "text".to_owned(),
        semantic_neighbours: 20,
        ..Args::default()
    };
    let mut iter = raw.into_iter();
    let mut positional_only = false;
    while let Some(argument) = iter.next() {
        if positional_only {
            args.query_parts.push(argument);
            continue;
        }
        match argument.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            "-V" | "--version" => {
                println!("kotoshu-query {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "--" => positional_only = true,
            "--aff" => args.aff = Some(PathBuf::from(next_value(&mut iter, "--aff")?)),
            "--dic" => args.dic = Some(PathBuf::from(next_value(&mut iter, "--dic")?)),
            "--vocabulary" => {
                args.vocabulary = Some(PathBuf::from(next_value(&mut iter, "--vocabulary")?));
            }
            "--language" => args.language = next_value(&mut iter, "--language")?,
            "--max-edits" => {
                args.max_edits = next_value(&mut iter, "--max-edits")?
                    .parse()
                    .map_err(|_| "--max-edits expects a non-negative integer".to_owned())?;
            }
            "--max-alternatives" => {
                args.max_alternatives = next_value(&mut iter, "--max-alternatives")?
                    .parse()
                    .map_err(|_| "--max-alternatives expects a non-negative integer".to_owned())?;
            }
            "--format" => {
                args.format = next_value(&mut iter, "--format")?;
                if args.format != "text" && args.format != "json" {
                    return Err(format!(
                        "unknown format `{}` (expected text or json)",
                        args.format
                    ));
                }
            }
            "--typo-model" => {
                args.typo_model = Some(PathBuf::from(next_value(&mut iter, "--typo-model")?))
            }
            "--typo-vocab" => {
                args.typo_vocab = Some(PathBuf::from(next_value(&mut iter, "--typo-vocab")?))
            }
            "--tier" => args.tier = Some(PathBuf::from(next_value(&mut iter, "--tier")?)),
            "--tier-vocab" => {
                args.tier_vocab = Some(PathBuf::from(next_value(&mut iter, "--tier-vocab")?))
            }
            "--typo-matrix" => {
                args.typo_matrix = Some(PathBuf::from(next_value(&mut iter, "--typo-matrix")?));
            }
            "--semantic-tier" => {
                args.semantic_tier = Some(PathBuf::from(next_value(&mut iter, "--semantic-tier")?));
            }
            "--semantic-vocab" => {
                args.semantic_vocab =
                    Some(PathBuf::from(next_value(&mut iter, "--semantic-vocab")?));
            }
            "--semantic-neighbours" => {
                args.semantic_neighbours = next_value(&mut iter, "--semantic-neighbours")?
                    .parse()
                    .map_err(|_| {
                        "--semantic-neighbours expects a non-negative integer".to_owned()
                    })?;
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown option `{other}`"));
            }
            other => args.query_parts.push(other.to_owned()),
        }
    }
    if args.aff.is_none() {
        return Err("--aff is required".to_owned());
    }
    if args.dic.is_none() {
        return Err("--dic is required".to_owned());
    }
    let wants_hybrid = args.typo_model.is_some()
        || args.typo_vocab.is_some()
        || args.tier.is_some()
        || args.tier_vocab.is_some()
        || args.typo_matrix.is_some();
    let wants_semantic = args.semantic_tier.is_some() || args.semantic_vocab.is_some();
    if wants_hybrid && wants_semantic {
        return Err(
            "pass either the typo-hybrid artifacts or the semantic tier, not both".to_owned(),
        );
    }
    if wants_hybrid
        && (args.typo_model.is_none()
            || args.typo_vocab.is_none()
            || args.tier.is_none()
            || args.tier_vocab.is_none())
    {
        return Err(
            "the typo hybrid needs --typo-model, --typo-vocab, --tier and --tier-vocab".to_owned(),
        );
    }
    if wants_semantic && (args.semantic_tier.is_none() || args.semantic_vocab.is_none()) {
        return Err("the semantic tier needs --semantic-tier and --semantic-vocab".to_owned());
    }
    Ok(args)
}

fn next_value(iter: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    iter.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn read_query(args: &Args) -> Result<String, String> {
    if !args.query_parts.is_empty() {
        return Ok(args.query_parts.join(" "));
    }
    let mut buffer = String::new();
    std::io::stdin()
        .read_to_string(&mut buffer)
        .map_err(|error| format!("cannot read stdin: {error}"))?;
    if buffer.ends_with('\n') {
        buffer.pop();
        if buffer.ends_with('\r') {
            buffer.pop();
        }
    }
    Ok(buffer)
}

fn fail(message: &str) -> ExitCode {
    eprintln!("kotoshu-query: {message}");
    ExitCode::from(2)
}

fn run() -> Result<String, String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let args = parse_args(raw)?;
    let query = read_query(&args)?;

    let aff = args.aff.as_ref().expect("validated");
    let dic = args.dic.as_ref().expect("validated");
    let dictionary =
        Dictionary::load(aff, dic).map_err(|error| format!("cannot load dictionary: {error}"))?;

    let vocabulary = match &args.vocabulary {
        Some(path) => Some(
            QueryVocabulary::from_path(path).map_err(|error| match error {
                VocabularyError::Io(io) => {
                    format!("cannot read vocabulary {}: {io}", path.display())
                }
                line @ VocabularyError::Line { .. } => format!("{}: {line}", path.display()),
            })?,
        ),
        None => None,
    };

    let wants_hybrid = args.typo_model.is_some();
    let wants_semantic = args.semantic_tier.is_some();
    if (wants_hybrid || wants_semantic) && !cfg!(feature = "model") {
        return Err(
            "this binary was built without the model feature; rebuild with --features model \
             to use the typo hybrid or the semantic tier"
                .to_owned(),
        );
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
        language: Some(args.language.as_str()),
        vocabulary: vocabulary.as_ref(),
        max_edits: args.max_edits,
        max_alternatives: args.max_alternatives,
        provider: provider.as_deref(),
    };
    let result = correct_query(&dictionary, &query, &options);
    Ok(if args.format == "json" {
        result.to_json()
    } else {
        result.corrected
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(output) => {
            println!("{output}");
            ExitCode::SUCCESS
        }
        Err(message) => fail(&message),
    }
}
