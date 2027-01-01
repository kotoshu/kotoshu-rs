# kotoshu-rs

Kotoshu Rust core: **one engine, every language.**

Kotoshu 「言修」 is a semantic spell checker: Hunspell-style dictionaries and
affixes, ranked suggestions (edit distance, phonetic, keyboard proximity,
n-gram, frequency), and context-aware reranking with FastText-style word
embeddings. This repository is the pure-Rust engine behind every Kotoshu
surface — the Ruby gem, Python and JS packages, WASM, CLI, and LSP — exposed
through a stable C ABI plus feature-gated bindings.

## Parsanol blueprint

The approach is copied wholesale from [`parsanol-rs`][parsanol-rs] +
`parsanol-ruby` (Ribose, in production), because it demonstrably works:
**one pure-Rust core; all FFI feature-gated *inside* the core; per-language
packages as thin cdylib shims; a pure-Ruby fallback retained; a dual-backend
conformance suite.** The batch FFI wire format in `kotoshu/src/ffi/shared.rs`
(one serialization, all bindings; measured 3-5x over object-by-object FFI in
parsanol) is the load-bearing pattern: every binding and the conformance
vectors speak the same bytes.

[parsanol-rs]: https://github.com/parsanol/parsanol-rs

## Status: P4d (Python bindings, build half) on top of P4a–P4c/P3

Everything from P3 (reranking, resources, onnx) plus the first P4 shims,
the `ruby` and `wasm` features and the new `python` feature in
`kotoshu/src/ffi/python/`:

- `python` feature (P4d): the `kotoshu_native` module over pyo3 0.29
  (released crates.io; 0.29.2 verified by the smoke below) — `VERSION`,
  `available()`, and a `Dictionary` class (`load(aff_path, dic_path)`
  instance with `correct(word)` and `suggest(word, limit = 5)` returning
  dicts of the conformance `SUGGESTION_KEYS`
  (`word`/`distance`/`confidence`/`source`)); errors raise
  `KotoshuNativeError` carrying the Rust message. Engine calls run under
  `Python::detach` (pyo3 ≥ 0.26's rename of `allow_threads`) so the GIL
  is released for loads and lookups. The `kotoshu-python` workspace
  member (mixed maturin project: the `#[pymodule]` cdylib plus the Python
  API, its own opt-in `python` feature with pyo3's abi3 floor) is the
  PyPI package `kotoshu`: module `kotoshu.kotoshu_native` inside the
  package, a top-level `kotoshu_native` compat shim, one abi3 wheel per
  platform for every CPython from 3.10 (the retired `kotoshu-native`
  wheel and the HTTP-only `kotoshu` 0.1.0 client are superseded). CI
  builds the wheels — linux x86_64/aarch64 (manylinux), macOS
  x86_64/arm64 and windows x64 — and smoke-tests each under CPython 3.10
  and 3.13; the emulated cross-arch linux legs (i686 / armv7 / ppc64le /
  s390x / riscv64, QEMU on the x86_64 runner; leptris-py#346 pattern)
  build one wheel each — via
  `python-wheels.yml`, published keyless by `release-pypi.yml` behind the
  `kotoshu-py-v*` tag; the procedure and the owner-side PyPI
  trusted-publisher registration live in `kotoshu-python/RELEASING.md`,
  which also documents how the PyPI `kotoshu` package consumes the wheel.
  Conformance chain: `scripts/python_smoke.sh` +
  `scripts/python_smoke.py` (real fixtures, frozen `hlelo` row) in
  `python-ffi.yml` (Python 3.12); per-wheel install smoke:
  `scripts/python_wheel_smoke.py` in the matrix.
- `wasm` feature (P4c): the `KotoshuWasm` JS class in `ffi/wasm` over
  wasm-bindgen — `VERSION`, `new(affSrc, dicSrc)` taking source STRING
  contents (wasm has no fs; byte-symmetric with a path load via the new
  `Dictionary::load_from_sources`), `correct(word)`, `suggest(word,
  limit = 5)` returning plain objects of the conformance
  `SUGGESTION_KEYS` (`word`/`distance`/`confidence`/`source`),
  `JsError` rejections carrying the Rust message, and
  console_error_panic_hook at module start + in the constructor so
  panics are never swallowed. The `kotoshu-wasm` workspace member (thin
  cdylib re-export, its own opt-in `wasm` feature — default workspace
  builds stay dependency-free) is the wasm-pack package: `@kotoshu/wasm`,
  version 0.2.0 LIVE on npm — published keyless via trusted publishing
  with provenance (tag `@kotoshu/wasm-v0.2.0`; see
  `kotoshu-wasm/RELEASING.md`), built by
  `scripts/wasm_build.sh` (bundler default, `web` documented) and smoked
  by `scripts/wasm_node_smoke.mjs` (real fixtures, frozen `hlelo` row);
  CI runs the whole chain (`wasm.yml`).
- `ruby` feature: magnus 0.9.5 (released crates.io; carries `rb_len_t`
  for Ruby 4.1 — verified by the smoke below). The core
  stays an `rlib`; `ffi::ruby::init(&Ruby)` defines `Kotoshu::Native`
  (`VERSION`, `available?`, `Dictionary.load(aff, dic)` → instance with
  `correct?(word)` and `suggest(word, limit = 5)` returning hashes of the
  gem's Suggestion fields; errors raise `Kotoshu::Native::Error`). The
  per-language gem's future `ext/kotoshu_native` is a cdylib whose
  `#[magnus::init]` just forwards to that `init`.
- `tests/ruby_ext/` is that shim, exactly, kept as the smoke test: the
  reference extension builds against the workspace, loads into a real MRI
  (`scripts/ruby_ffi_smoke.sh`), and asserts the engine against the synced
  conformance fixtures (including the canonical `suggest("hlelo")` →
  `hello/1/1.0/edit_distance` vector). CI runs it on Ruby 3.3 and 3.4
  (`ruby-ffi.yml`). The gem-side scaffold (extconf.rb, `KOTOSHU_BACKEND`,
  `rake compat:*`) is the separate P4b PR in the gem repo.

Everything from P2/P3 remains:

- `rerank/` (always compiled, zero dependencies): the
  `EmbeddingProvider` trait (inference is host-injected — the rerank
  math works on vectors the host supplies), cosine similarity and the
  `CosineReranker` ported from the gem's `SemanticAnalyzer`
  (`rank_by_context` / `context_boost`: each suggestion's confidence
  gains `0.02 × Σ cosine(suggestion, context_word)`, capped at 1.0,
  then sorted descending). The gem's context wiring — which boosts
  candidates against the misspelling's own OOV form, a no-op — is
  fixed by building the surrounding words from the neighbors; the
  deviation is documented in the module docs.
- `rerank/dequant.rs` (B1 groundwork, dequant math only): the
  int8-per-row dequant the tier graphs run in-graph, plus a
  documented int4-per-row packing contract (format byte + metadata
  string) accepted ahead of the models-repo artifacts.
- `rerank/oov.rs` (B2): fastText's FNV-1a n-gram hash (with the
  sign-extended `int8` byte quirk) for the future bucket-table
  artifacts, and the honest OOV fallback over today's word-only
  artifacts — the L2-normalized sum of a word's in-vocab character
  n-gram substrings (`SubwordFallback` provider wrapper).
- `onnx` feature: `OrtProvider` over `ort` 2.0.0-rc.13 with
  `load-dynamic` only (a bundled onnxruntime is never linked); the
  library path comes from `KOTOSHU_ORT_DYLIB` or ort's default search.
  Tests skip cleanly with a clear message when no dylib is loadable.
- `resources` feature: the models registry (`kotoshu.resources/v1`)
  parsed with serde, `(language, tier)` resolution, sha256 verification
  (sha2), and a local cache honoring `KOTOSHU_CACHE_PATH`; downloads
  go primary-then-mirror through an injectable fetcher (system `curl`
  by default — no HTTP stack enters the dependency budget) and are
  checksum-verified before an atomic on-disk replace.
- `lid/` (feature `model`, plan 102): the pure-Rust
  language-identification model reader — the registry's
  `kotoshu://models/lid/lid-176` artifact pair (the fastText lid.176
  conversion, int8-per-row ONNX + vocab sidecar) parsed with no
  runtime, scored bit-faithfully to the fastText bindings
  (sign-extended FNV-1a subword hashing, pruned-ngram mapping,
  hierarchical softmax with the exact sigmoid / `log(x + 1e-5)` math).
  `LidModel::detect(text)` returns `{ code, score }`, matching the gem's
  `LanguageIdentifier` on the frozen parity corpus (labels equal,
  scores within the int8 drift). The wasm surface exposes it as
  `loadLid` + `detectLanguage`; the shared ONNX protobuf walker lives
  in `rerank/onnx_wire.rs` (extracted from `int8_model`, MECE: the
  wire format is one concern in one place).
- `pack.rs` (feature `model`, plan 113): the language-pack reader —
  `kotoshu://packs/{lang}` artifacts (one length-prefixed `KPK1`
  section stream: dict aff+dic + tier model/vocab + the buckets
  sibling, per-section sha256 footers) parsed zero-copy with every
  footer verified before anything constructs, then handed to the
  ordinary per-artifact loaders, so `pack::load(bytes)` yields the
  same `{ dictionary, model }` the per-artifact path builds from the
  same bytes. The wasm surface exposes it as `loadPack(bytes)`; the
  framing is pinned against the models-repo builder
  (`scripts/build_packs.py`) by a shared golden sha256, and the
  `@kotoshu/worker` package gains an opt-in `pack: true` mode that
  loads a language with one fetch and degrades to the per-resource
  path on any miss.
- The ignored integration test (`tests/rerank_integration.rs`) runs
  the real thing: the committed registry fixture (release v1.0.1), a
  real en/mini download (~3 MB) sha-verified through the resource
  layer, golden cosines precomputed against the artifact with
  python + onnxruntime (1e-4 tolerance, regeneration documented), and
  `suggest("helo")` reranked with "hello" kept at rank 1. The LID
  sibling (`tests/lid_parity.rs`, `--features model -- --include-ignored`)
  asserts the gem's frozen detection outputs (55-sample multilingual
  corpus, codes exact, scores within 1e-3) over the committed artifact
  pair (`kotoshu/tests/fixtures/lid/`, regenerated by
  `scripts/make_lid_fixture.py`).

All 2630 conformance vectors remain green (1315 `correct` + 1315
`suggest`, engine and C ABI). Remaining phases — see
[`TODO.impl/`](TODO.impl/) and the authoritative plan in the gem repo,
[plan 66 — kotoshu-rs: the Rust core][plan-66].

[plan-66]: https://github.com/kotoshu/kotoshu/blob/main/TODO.impl/66-kotoshu-core.md

## Layout

```
kotoshu/            core crate (rlib): dict/{aff,dic,casing,encoding,lookup},
                    suggest/{edit_distance,phonetic,keyboard,ngram,frequency,rank,...},
                    rerank/{dequant,oov,onnx}, resource/,
                    query.rs (query correction) + bin/kotoshu-query.rs (CLI),
                    ffi/{shared,registry,c,ruby,wasm,python}
docs/query-correction.md  query-correction contract, method and measured table
kotoshu-wasm/       @kotoshu/wasm packaging member (thin cdylib over ffi/wasm,
                    own opt-in wasm feature — wasm-pack builds it)
kotoshu-python/ the PyPI kotoshu package (mixed maturin project: #[pymodule] shim over
                    ffi/python + the Python API under python/, own opt-in python feature —
                    provides kotoshu.kotoshu_native and the kotoshu_native compat shim)
kotoshu-native-stub/ the retired kotoshu-native name: a one-off stub depending on kotoshu
tests/              conformance-vector runner + golden JSONL pack (+ synced fixtures, gitignored),
                    rerank_integration.rs (#[ignore]; real model, network + dylib) + registry.json,
                    ruby_ext/ (reference gem-shim cdylib, workspace-excluded) + ruby_ffi_smoke.rb
scripts/            sync_conformance.sh (vectors + fixture dictionaries from the gem repo),
                    ruby_ffi_smoke.sh (build the shim, run the smoke under MRI),
wasm_build.sh (wasm-pack package build for @kotoshu/wasm),
wasm_node_smoke.mjs (Node smoke test over real fixtures),
python_smoke.sh + python_smoke.py (venv + maturin wheel + Python smoke)
.github/workflows/  ci.yml, ruby-ffi.yml, wasm.yml, python-ffi.yml,
                    python-wheels.yml (kotoshu abi3 wheel matrix),
                    release-plz.yml, release-crate.yml, release-npm.yml,
                    release-pypi.yml (keyless kotoshu publish; the kotoshu-native stub by dispatch)
```

## Typo retrieval (plan 131/136, crate 0.2.1)

`typo/` holds the hybrid typo-retrieval engine: a frozen 0.481 MB
character bi-encoder (hand-rolled ONNX reader, cosine 1.0 vs
onnxruntime) retrieves the twenty vocabulary entries nearest a
misspelling's character shape, and the language's int8 FastText full
tier rescores the slate exactly. `TypoEngine::suggest` applies the
benchmark's in-vocab rule — a word outside the tier vocabulary has no
retrievable neighborhood and gets an honest `None`.

Arming derives the index over the tier vocabulary (~25 s for 100k
words, thread-parallel). The prebuilt-matrix path (crate 0.2.1) makes
arming a load instead: the model registry ships per-language KTM1
artifacts — `magic | version | count | dims | int8 rows | f32 scales`,
rows index-parallel to the tier vocab — and:

```rust
let index = TypoIndex::parse_ktm1(&matrix_bytes)?;   // structural validation
let engine = TypoEngine::from_matrix(model, &tier, &matrix_bytes)?; // ~0.5 s, slates identical to derived
```

`TypoIndex::write_rows` serializes the derived index back to KTM1
(the `matrix_export` example is the exporter the model registry's bulk
builder drives). The Ruby binding exposes the same arm as
`Kotoshu::Native::TypoEngine.matrix(model, tier, path)`.

## Query correction (issue #528)

The `query` module is the search-query corrector: `correct_query(&dictionary,
query, &QueryOptions::default())` splits the query into letter-initial word
tokens, leaves dictionary-accepted and domain-vocabulary-protected tokens
untouched, and replaces an unrecognised token with the best candidate from
the dictionary sweep, a plain-text domain vocabulary and an optional provider
(the typo hybrid or the semantic tier). It returns the corrected query,
per-edit byte and character offsets, confidence and up to three whole-query
runner-up alternatives; `QueryCorrection::to_json` is the canonical compact
rendering (byte-identical between the native and wasm builds).

The CLI is the `kotoshu-query` binary — the default build has no third-party
dependencies, and `--features model` adds the typo-hybrid and semantic
provider flags:

```bash
cargo run --bin kotoshu-query -- --aff en.aff --dic en.dic "teh wrld"
cargo run --bin kotoshu-query -- --aff en.aff --dic en.dic --format json "teh wrld"
cargo run --bin kotoshu-query -- --aff en.aff --dic en.dic --vocabulary domain.txt "kotosuh"
```

The wasm class gains `correctQuery(query, vocabularyText?, maxEdits?,
language?)` and `correctQueryJson(...)`. The contract, vocabulary file
format, provider wiring, evaluation method and measured table are in
[`docs/query-correction.md`](docs/query-correction.md).

## Features

The DEFAULT feature set stays empty (P0 policy): without features the
core has zero third-party dependencies. Optional deps attach per phase:

| Feature    | Attaches | Purpose |
|------------|----------|---------|
| `onnx`     | ort `load-dynamic` + serde/serde_json (P3) | embedding inference over the tier `.onnx` artifacts |
| `resources`| serde/serde_json + sha2 (P3) | registry parse, sha256 verify, model cache |
| `ruby`     | magnus 0.9.5 (P4) | `Kotoshu::Native` bindings inside the core; the gem's ext cdylib forwards to `ffi::ruby::init` |
| `wasm`     | wasm-bindgen/js-sys/console_error_panic_hook (P4) | `KotoshuWasm` JS class in `ffi/wasm` (in-memory sources, conformance-row shape); the `kotoshu-wasm` member packages it as `@kotoshu/wasm` (0.1.0 and 0.2.0 live on npm, keyless with provenance) |
| `python`   | pyo3 0.29 (P4) | `kotoshu_native` module in `ffi/python` (`Dictionary.load`/`correct`/`suggest`, conformance-row dicts, GIL released for engine calls); the `kotoshu-py` member builds the `kotoshu-native` maturin wheel (0.1.0 live on PyPI; wheel matrix in `python-wheels.yml`, keyless publish in `release-pypi.yml`) |
| `parallel` | rayon (P2) | parallel batch checking |
| `logging`  | log (P2, deferred from P1) | diagnostics |

`ort` is deliberately `load-dynamic`-only: the library never links or
downloads an onnxruntime; the host supplies `libonnxruntime`
(`KOTOSHU_ORT_DYLIB`, or ort's own `ORT_DYLIB_PATH`/default search).

## JS: `@kotoshu/wasm`

```js
import init, { KotoshuWasm } from "@kotoshu/wasm";

await init(); // with a bundler; or await init(wasmBytes) anywhere

const aff = await (await fetch("/dictionaries/en.aff")).text();
const dic = await (await fetch("/dictionaries/en.dic")).text();
const dictionary = new KotoshuWasm(aff, dic); // source contents, not paths

dictionary.correct("hlelo"); // => false
dictionary.suggest("hlelo", 5);
// => [{ word: "hello", distance: 1, confidence: 1.0, source: "edit_distance" }, ...]
```

Same engine, same frozen conformance vectors, same suggestion-row shape as
the Ruby gem and the C ABI. Publishing is blocked on npm org credentials;
build the package locally with `scripts/wasm_build.sh` and run the same
smoke CI runs with `node scripts/wasm_node_smoke.mjs`.

## Python: `kotoshu_native`

```python
import kotoshu_native

kotoshu_native.VERSION  # "0.1.0" (kotoshu crate version)

dictionary = kotoshu_native.Dictionary.load("en.aff", "en.dic")

dictionary.correct("hlelo")  # False
dictionary.suggest("hlelo", 5)
# [{"word": "hello", "distance": 1, "confidence": 1.0, "source": "edit_distance"}, ...]
```

Same engine, same frozen conformance vectors, same suggestion-row shape as
the Ruby gem, the C ABI and the WASM build; every failure raises
`kotoshu_native.KotoshuNativeError` with the Rust message. The wheel is
the PyPI package `kotoshu` (module `kotoshu.kotoshu_native`; the
top-level `kotoshu_native` name is a compat shim), one abi3 wheel per
platform for every CPython from 3.10 — linux x86_64/aarch64, macOS
x86_64/arm64, windows x64 — published keyless behind the `kotoshu-py-v*`
tag; see `kotoshu-python/RELEASING.md` for the procedure and the
one-time owner-side trusted-publisher registration.
Build and smoke locally with `scripts/python_smoke.sh` (venv + maturin +
the frozen `hlelo` row).

## MSRV

Deliberately **not set**: the minimum supported Rust version is an owner
decision (see plan 67's owner-decision gates). `rust-toolchain.toml` pins
stable for development and CI.

## License

BSD-2-Clause — see [LICENSE](LICENSE).
