# Query correction: `correct_query` and `kotoshu-query`

Issue #528 (A9). A typo-tolerant query corrector for search boxes: the
existing `kotoshu-rs` dictionary sweep, a plain-text domain vocabulary and
— opt-in, behind the `model` feature — the typo bi-encoder hybrid or the
semantic embedding tier. It returns the corrected query, per-token edits
with original-query offsets and confidence, and up to three "did you mean"
alternatives.

## Contract

```rust
use kotoshu::dict::Dictionary;
use kotoshu::query::{correct_query, QueryOptions, QueryVocabulary};

let dictionary = Dictionary::load(Path::new("en.aff"), Path::new("en.dic"))?;
let vocabulary = QueryVocabulary::from_path(Path::new("domain.txt")).ok();

let result = correct_query(
    &dictionary,
    "hlelo wrld",
    &QueryOptions {
        language: Some("en"),
        vocabulary: vocabulary.as_ref(),
        max_edits: 2,
        max_alternatives: 3,
        provider: None,
    },
);
// result.corrected     == "hello world"
// result.changed       == true
// result.edits[0].token == "hlelo", start 0, end 5, char_start 0, char_end 5
// result.alternatives  == up to three runner-up whole queries
```

`QueryOptions` fields (all optional, `Default` gives `max_edits = 2`,
`max_alternatives = 3`, no vocabulary/provider/language):

| field | meaning |
|---|---|
| `language` | label recorded in the result; the loaded dictionary determines behaviour — no per-language model is loaded by the query module |
| `vocabulary` | `QueryVocabulary`: protected terms and extra candidates |
| `max_edits` | maximum edit distance of an accepted correction (`1..=2`; the dictionary sweep reaches distance 2, a larger value is bounded by that) |
| `max_alternatives` | maximum number of runner-up whole queries (default 3) |
| `provider` | `&dyn CandidateProvider`, wired to the typo hybrid or the semantic tier |

`QueryCorrection` carries `query`, `corrected`, `changed`, `language`,
`edits` (one `TokenEdit` per edited token, left to right in the original
query) and `alternatives` (runner-up whole queries). Each `TokenEdit`
carries `token`, `replacement`, `start`, `end`, `char_start`, `char_end`,
`distance`, `confidence`, `source` and `alternatives` (the token's
runner-up `Candidate`s, up to three). Each `Candidate` carries `word`,
`distance`, `confidence` and `source` (`dictionary`, `vocabulary`,
`typo_hybrid` or `semantic`).

### Tokenisation and protection

- A token starts at a Unicode alphabetic character, continues over
  alphanumeric characters, and admits an apostrophe only when immediately
  followed by another alphabetic character (`don't`). Whitespace,
  punctuation and every untouched byte pass through verbatim.
- Tokens shorter than two characters, and tokens with no letter, are never
  corrected.
- A token the dictionary accepts (`Dictionary::correct`) is left untouched.
- A token matching a domain-vocabulary term (case-insensitively) is
  protected from correction, even when the dictionary does not know it.
- Adjacent tokens are never merged or split; no query is rewritten
  semantically.

### Offsets

Every edit carries UTF-8 byte offsets into the ORIGINAL query (`start`
inclusive, `end` exclusive) and the matching character offsets
(`char_start`, `char_end`). Replacements are applied left to right using
the original offsets. Both are tested on non-ASCII queries (Cyrillic
tokens, accented Latin prefixes) in `kotoshu/src/query.rs` and
`tests/query_cli.rs`.

### Ranking, confidence and alternatives

Candidates from every source are merged, case-folded deduplicated (keeping
the better `(distance, confidence)`), filtered to `1..=max_edits`, and
ordered by `(distance, confidence desc, word asc)`. The first candidate is
the correction; the next up to three are the token's runner-up candidates.

`corrected` is the query with every edited token replaced by its first
candidate. `alternatives` holds up to `max_alternatives` distinct runner-up
whole queries, each obtained by substituting one runner-up candidate for
one edited token while every other edited token keeps its first candidate;
it is empty when nothing was edited.

`confidence` is the source's own score in `[0, 1]`, rounded to six
decimals:

- dictionary sweep: the strategy's normalized confidence (the same value
  `Dictionary::suggest` returns);
- vocabulary: `similarity × (0.5 + 0.5 × frequency / max_frequency)` with
  `similarity = 1 − distance / longest_length`;
- provider: the cosine mapped linearly from `[-1, 1]` to `[0, 1]`.

It is a ranking tie-break and a display value, not a calibrated
probability, and values from different sources are not on one scale.

### Determinism and wasm parity

The dictionary slate comes from `suggest::query_slate` — the same
four-strategy pool as `Dictionary::suggest` (edit distance, phonetic,
keyboard proximity, n-gram) ranked through `rank::suggestion_set`, using
only the embedded frequency tiers (top-50 / top-200 / top-1000) and not
the SymSpell frequency channel. The wasm payload compiles that channel out
for its memory ceiling (en: 64 MB) and the native ranked composite embeds
a 42k-word rank map, so pinning the query path to the tier-only pool keeps
the native and wasm results byte-identical. `QueryCorrection::to_json` is
the canonical compact rendering (fixed key order, confidence rounded to
six decimals) used by the CLI and compared against the wasm object in
`scripts/wasm_node_smoke.mjs`.

### Limits

- Word-level correction only: no semantic rewriting of the query, no
  cross-token merge or split.
- A real-word typo (a valid word typed for another valid word) is
  invisible to the dictionary gate. The typo-hybrid and semantic providers
  can supply such candidates only if the candidate is within `max_edits`
  of the token.
- Vocabulary terms are matched per token; a multi-word term is stored but
  never matches.
- One runner-up whole query differs from `corrected` in one edited token.
- Latency is dominated by the engine's candidate sweep (measured below);
  the hybrid and semantic providers add about 1–3 ms per unrecognised
  token.

## Domain vocabulary file

Plain text, one term per line, optionally followed by a tab and a
frequency:

```text
# domain terms
kotoshu	100
hunspell	90
tokenizer	45
```

Blank lines and lines whose first non-space character is `#` are ignored;
a missing frequency defaults to `1.0`; a malformed frequency or an empty
term is an error naming the 1-based line number
(`VocabularyError::Line`). Duplicate terms (case-insensitive) keep the
first-seen spelling and the maximum frequency. Terms are protected
case-insensitively and suggested with the vocabulary's own casing.
`QueryVocabulary::parse` / `from_path` / `add` / `contains` / `frequency`
are the library API; the CLI takes `--vocabulary FILE`; the wasm binding
takes the file's text contents.

## CLI: `kotoshu-query`

Built from `kotoshu/src/bin/kotoshu-query.rs`. The default build has no
third-party dependencies and supports the dictionary sweep and the domain
vocabulary; `--features model` adds the provider flags.

```text
kotoshu-query --aff FILE --dic FILE [--vocabulary FILE] [--language LANG]
              [--max-edits N] [--max-alternatives N] [--format text|json]
              [QUERY ... | < stdin]

  --format text   prints the corrected query (default)
  --format json   prints the canonical compact JSON rendering
  -h/--help       usage;  -V/--version  engine version
```

With the `model` feature:

```text
  --typo-model FILE --typo-vocab FILE --tier FILE --tier-vocab FILE
  [--typo-matrix FILE]          typo bi-encoder + fastText full tier (+ KTM1)
  --semantic-tier FILE --semantic-vocab FILE [--semantic-neighbours N]
                                int8 embedding tier semantic neighbours
```

Exit codes: `0` on success (whether or not the query changed), `2` on
usage or input errors. Examples:

```bash
kotoshu-query --aff en.aff --dic en.dic "teh wrld"          # => the world
kotoshu-query --aff en.aff --dic en.dic --format json "teh wrld"
kotoshu-query --aff en.aff --dic en.dic --vocabulary domain.txt "kotosuh"
printf 'hlelo wrld\n' | kotoshu-query --aff en.aff --dic en.dic
```

## wasm (`@kotoshu/wasm`)

`KotoshuWasm` gains two methods on the wasm feature:

```js
dictionary.correctQuery("hlelo wrld", vocabularyText, 2, "en");
// => { query, corrected, changed, language,
//      edits: [{ token, replacement, start, end, char_start, char_end,
//                distance, confidence, source, alternatives: [...] }],
//      alternatives: [...] }
dictionary.correctQueryJson("hlelo wrld", vocabularyText, 2, "en");
// => the canonical JSON string, byte-identical to the CLI --format json
```

`vocabularyText` is the vocabulary file's contents (or `undefined`),
`maxEdits` defaults to 2, `language` defaults to `null`. A malformed
vocabulary rejects with the Rust error message.
`scripts/wasm_node_smoke.mjs` asserts that the JSON string, the
`JSON.stringify` of the object and the frozen native rendering for the gem
`test` fixture dictionary are identical byte for byte.

## Providers (`--features model`)

`kotoshu::query::providers` holds the two `CandidateProvider` adapters:

- `TypoHybridProvider { engine, tier }` — `TypoEngine::suggest` (bi-encoder
  top-20 retrieval, fastText full-tier rescore); candidates within
  `max_edits` join the slate with `confidence = (cosine + 1) / 2`.
- `SemanticProvider { model, neighbours }` — `Int8Model::semantic_neighbors`
  nearest vocabulary words within `max_edits`, same cosine mapping.

The CLI loads them from the registry artifacts (`--typo-*`, `--tier*`,
`--semantic-*` flags); the KTM1 matrix makes arming the hybrid a load
instead of a ~25 s derivation.

## Evaluation

### Data and method

Harness: `kotoshu/examples/query_bench.rs` (deterministic; xorshift64*
seeded by `--seed`, default `20270102`). Raw reports are committed under
`docs/query-eval/` (`bench_*.json`); the domain vocabulary is
`docs/query-eval/domain-vocabulary.tsv`.

- **Dictionary**: `dictionary-en` from `wooorm/dictionaries` (generated
  from the SCOWL/aspell wordlist; MIT AND BSD), 49,568 `.dic` lines,
  parsed to 48,262 dictionary words, 35,306 lowercase ASCII words of
  length 4–12 accepted by the dictionary (the sampling pool). Not
  redistributed here. `.aff` sha256
  `8ae1f19d4840d957728ad90555d5a8dff6cc5c046279c95ff0c00fc0a0136c7b`,
  `.dic` sha256
  `f0b1a234bd178bdd01875b2a392a9647f888b8fe879f79c52aae62c2759b3647`.
- **Synthetic keyboard-noise set** (`--synthetic 1000`): each sample picks
  a pool word and applies exactly one typo — 45% substitution with a
  QWERTY-adjacent key, 15% insertion of an adjacent key, 15% deletion,
  15% adjacent transposition, 10% doubled letter (the staggered three-row
  QWERTY grid is defined in the harness; observed counts: 452 / 153 / 146
  / 149 / 100). The typo is regenerated until it differs from the word.
  21 of the 1,000 typos happened to be dictionary words themselves
  (real-word typos, invisible to the dictionary gate) and are reported
  both in the all-sample and non-word (n=979) figures.
- **Multi-word queries** (`--queries 250`): three pool words joined by
  spaces with one typo injected into one word. `success@1` is exact
  corrected-query equality with the clean query; `offset_exact` is a
  single edit whose byte span equals the injected token's span; `MRR`
  ranks the clean query among `[corrected] + alternatives`.
- **Public pair set** (`--pairs`):
  `kotoshu/kotoshu/eval/realword/en.github-typo.json` — 2,000
  typo/correction pairs from the GitHub Typo Corpus
  (`mhagiwara/github-typo-corpus`, MIT) via word-level alignment; sha256
  `5dc1a4e600815dc74e1f8ad726496172fc9ea1f69389d49def3811a54af6413c`.
  `typo_flagged` is the share of pairs whose typo the dictionary rejects
  (1,648 of 2,000, 82.4%); `success@1_flagged` and `mrr_flagged` use
  those flagged pairs as the denominator (a real-word typo cannot be
  corrected and is not counted against the corrector there), while
  `success@1_all` and `mrr_all` use all 2,000 pairs (unchanged real-word
  queries count as misses). 1,592 of the 2,000 corrections are in the
  dictionary.
- **Domain vocabulary set** (`--domain 200 --vocabulary ...`): 200 typo
  queries sampled over the 28 terms of the original domain vocabulary
  (same keyboard-noise generator), run with and without the vocabulary
  loaded, plus protection over the 28 clean terms.
- **Metrics**: `success@1` = share of queries whose corrected query equals
  the clean query (case-insensitive); `MRR` = mean reciprocal rank over
  `[corrected] + alternatives` (rank 0 when absent); latency excludes
  dictionary/model load and is reported as the mean thread CPU time per
  `correct_query` call (`clock_gettime(CLOCK_THREAD_CPUTIME_ID)`) and wall
  time mean / p50 / p95. Runs were serial on the shared 18-core Apple
  Silicon machine on 2027-01-02 while other builds were running (load
  average 52–109 at run boundaries); wall latency is therefore an upper
  bound and varies between runs, which is why the CPU mean is reported
  beside it. The dictionary is loaded once per run; a three-token warm-up
  primes the lazy sweep index before timing.

Provider artifacts (all from `kotoshu/models-fasttext-onnx` release
v1.8.0): `typo.biencoder.onnx` sha256
`9fc0f58da83367637d10d7ccba3bb9c020c5d4d1020d98b4f5bdff27643e7580`,
`typo.biencoder.vocab.json`
`b02ac6228087fa6687ae2a7c828aa40a22bf792100bf429730d9a154030d7da1`,
`fasttext.en.onnx` (full tier, 100,000 words)
`cf826747600aa353d9be18a47e63cbd3929e742088af338096edcf54aad17d36`,
`fasttext.en.vocab.json`
`0f5b80cfa369c52678eafd01273799b43706e80108ea669cf5af036fabc696b4`,
`typo.matrix.en.ktm1`
`df1a7b2cd55015efcd9639794c2c9cdd34ce2e2f42c764d3e0c40a873ad89321`,
`fasttext.en.mini.onnx`
`a51ed7d8b8d7f25044569d50748261e01e5d95ab166e7dcef6cecf7a8bc62100`,
`fasttext.en.mini.vocab.json`
`d9173eee9958f5f29a60776c1ec8d76e752ab5fc64d939fb4b22dbf6522bf0c9`.

### Results

#### Synthetic keyboard-noise single-token set (n = 1,000; 21 real-word typos)

| configuration | success@1 | success@1 non-word (n=979) | MRR | MRR non-word | CPU µs/query | wall µs mean / p50 / p95 |
|---|---:|---:|---:|---:|---:|---|
| dictionary | 0.899 | 0.9183 | 0.9303 | 0.9503 | 19,078 | 41,038 / 23,786 / 135,286 |
| dictionary + vocabulary | 0.899 | 0.9183 | 0.9303 | 0.9503 | 18,732 | 42,502 / 24,639 / 125,014 |
| dictionary + typo hybrid | 0.899 | 0.9183 | 0.9303 | 0.9503 | 19,507 | 33,184 / 24,189 / 90,067 |
| dictionary + vocabulary + typo hybrid | 0.899 | 0.9183 | 0.9303 | 0.9503 | 18,356 | 24,617 / 20,477 / 58,391 |
| dictionary + semantic (mini) | 0.897 | 0.9162 | 0.9293 | 0.9493 | 21,596 | 31,782 / 24,656 / 87,576 |

#### Synthetic multi-word queries (n = 250; 3 words, one injected typo)

| configuration | success@1 | success@1 non-word | offset exact | MRR | CPU µs/query | wall µs mean / p50 / p95 |
|---|---:|---:|---:|---:|---:|---|
| dictionary | 0.932 | 0.9357 | 0.996 | 0.9520 | 19,762 | 21,974 / 22,192 / 29,845 |
| dictionary + vocabulary | 0.932 | 0.9357 | 0.996 | 0.9520 | 18,998 | 41,315 / 22,950 / 133,885 |
| dictionary + typo hybrid | 0.932 | 0.9357 | 0.996 | 0.9520 | 19,574 | 28,232 / 21,608 / 59,547 |
| dictionary + vocabulary + typo hybrid | 0.932 | 0.9357 | 0.996 | 0.9520 | 17,319 | 17,486 / 18,309 / 22,490 |
| dictionary + semantic (mini) | 0.936 | 0.9398 | 0.996 | 0.9537 | 22,515 | 43,145 / 38,946 / 84,355 |

#### GitHub Typo Corpus pairs (n = 2,000; 1,648 flagged = 82.4%)

| configuration | success@1 flagged | MRR flagged | success@1 all | MRR all | CPU µs/query | wall µs mean / p50 / p95 |
|---|---:|---:|---:|---:|---:|---|
| dictionary | 0.5965 | 0.6371 | 0.4915 | 0.5250 | 16,610 | 18,991 / 18,940 / 47,036 |
| dictionary + vocabulary | 0.5965 | 0.6369 | 0.4915 | 0.5248 | 17,399 | 43,217 / 24,417 / 140,014 |
| dictionary + typo hybrid | 0.5971 | 0.6382 | 0.4920 | 0.5259 | 17,586 | 28,263 / 20,619 / 93,583 |
| dictionary + vocabulary + typo hybrid | 0.5971 | 0.6380 | 0.4920 | 0.5258 | 15,523 | 16,540 / 17,648 / 36,768 |
| dictionary + semantic (mini) | 0.5959 | 0.6375 | 0.4910 | 0.5253 | 16,582 | 16,697 / 18,915 / 29,631 |

#### Domain vocabulary set (n = 200 typo queries over 28 terms; 28 clean terms)

| configuration | success@1 | MRR | protected unchanged |
|---|---:|---:|---:|
| dictionary only (vocabulary not loaded) | 0.140 | 0.1600 | 0.500 (14/28) |
| dictionary + vocabulary | 0.760 | 0.8246 | 1.000 (28/28) |
| dictionary + vocabulary + typo hybrid | 0.760 | 0.8246 | 1.000 (28/28) |

The dictionary-only baseline corrects 14% of domain-term typos and leaves
only the 14 terms that happen to be English dictionary words unchanged;
the vocabulary lifts correction to 76% and protects all 28 terms. The
typo hybrid does not add vocabulary candidates beyond the vocabulary
itself (identical numbers).

### Reading the numbers

- The dictionary sweep alone reaches success@1 0.899 on the synthetic
  keyboard-noise set (0.918 on non-word typos) and 0.932 on three-word
  queries, with exact edit offsets for 99.6% of queries.
- The typo hybrid changes the public pair set by +0.06 points success@1
  flagged (0.5965 → 0.5971) and +0.11 points MRR flagged at about +1 ms
  CPU per query; it does not change the synthetic sets. That is a small
  measured gain on real pairs, not a new tier of quality.
- The semantic mini tier is neutral within noise on the synthetic sets
  (0.899 → 0.897; queries 0.932 → 0.936) and adds ~2 ms CPU per query;
  it supplies no real-word corrections under the `max_edits = 2` filter.
- On the public pair set, the corrector fixes 59.7% of the pairs whose
  typo the dictionary rejects; the remaining 17.6% of pairs are real-word
  typos by construction (both sides are words), which a dictionary-gated
  word-level corrector leaves alone. The dictionary-sweep numbers are not
  comparable to the models repo's hybrid C-benchmark hit rates: that bench
  scores the typo channel alone on its own frozen component, while this
  harness measures the full query contract (dictionary gate + merged
  slate + ranking + its own pair selection).
- Latency: the per-query cost is dominated by the engine's candidate
  sweep (about 15–22 ms thread CPU on a 48k-word dictionary, single
  thread). The absolute wall numbers vary with the shared machine's load
  (see above). The query path does not cache the per-dictionary word
  index or n-gram tables across calls; that is an engine-level
  optimisation left open.

### Reproduce

Set up first:

```bash
# fixture dictionaries for the unit/CLI/wasm tests (from the gem repo)
KOTOSHU_GEM_DIR=../kotoshu scripts/sync_conformance.sh

# public pair set, dictionary, and model artifacts (not redistributed here)
# pairs:   kotoshu/kotoshu eval/realword/en.github-typo.json
# dict:    wooorm/dictionaries en spelling index.{aff,dic}
# models:  kotoshu/models-fasttext-onnx release v1.8.0
#          typo.biencoder.onnx, typo.biencoder.vocab.json,
#          fasttext.en.onnx, fasttext.en.vocab.json, typo.matrix.en.ktm1,
#          fasttext.en.mini.onnx, fasttext.en.mini.vocab.json
```

Then, one configuration per run (serial):

```bash
cargo run --release --example query_bench --features model -- \
  --aff index.aff --dic index.dic \
  --synthetic 1000 --queries 250 \
  --pairs en.github-typo.json \
  --typo-model typo.biencoder.onnx --typo-vocab typo.biencoder.vocab.json \
  --tier fasttext.en.onnx --tier-vocab fasttext.en.vocab.json \
  --typo-matrix typo.matrix.en.ktm1 \
  --label dictionary+typo_hybrid --out report.json
```

- dictionary only: omit `--typo-*`, `--tier*`, `--semantic-*` and
  `--vocabulary`.
- dictionary + vocabulary: add
  `--vocabulary docs/query-eval/domain-vocabulary.tsv --domain 200`.
- dictionary + typo hybrid: as above without `--vocabulary`.
- dictionary + vocabulary + typo hybrid: as above with `--vocabulary`
  and `--domain 200`.
- dictionary + semantic: replace the typo flags with
  `--semantic-tier fasttext.en.mini.onnx --semantic-vocab fasttext.en.mini.vocab.json`
  (run with `--synthetic 1000 --queries 250` for `bench_semantic.json` and
  with `--pairs en.github-typo.json` for `bench_semantic_pairs.json`).

The synthetic, query and domain sets depend only on the dictionary word
list and `--seed`; the pair set depends only on the pairs file.
