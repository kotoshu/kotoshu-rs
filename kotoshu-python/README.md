# kotoshu (Python)

Kotoshu 言修 for Python: one package, two backends. The native Rust engine —
the same engine behind the Ruby gem and the wasm build — ships inside the
wheel as an abi3 extension and is the default; the HTTP client talks to a
[kotoshu-server](https://github.com/kotoshu/kotoshu-server) and needs the
`http` extra. Both return the same result types, so handling is identical
across backends.

## Install

```bash
pip install kotoshu          # the native engine (default backend)
pip install kotoshu[http]    # + the kotoshu-server HTTP client (requests)
```

One abi3 wheel per platform serves every CPython from 3.10: linux x86_64
and aarch64 (manylinux_2_28), macOS x86_64 and arm64, windows x64, plus the
emulated matrix's architectures. On a platform without a prebuilt wheel pip
compiles the sdist, which needs a Rust toolchain.

## Native engine (offline, default)

The engine works on local Hunspell dictionaries — the Kotoshu language
packages live in [kotoshu/dictionaries](https://github.com/kotoshu/dictionaries)
(`{lang}/spelling/index.aff` and `index.dic` on the `v1` branch):

```python
from kotoshu.native import dictionary

d = dictionary("en/spelling/index.aff", "en/spelling/index.dic")
d.correct("hello")                      # True
d.suggest("hlelo", max_suggestions=3)   # [Suggestion(word="hello", ...)]
```

`Dictionary.correct` / `Dictionary.suggest` return a `bool` and
`list[Suggestion]` — exactly the types the HTTP `Client` returns. The
offline engine is word-level only: no document parsing, no language
detection. `NativeBackend()` exposes the engine's `VERSION` and
`available()`; every failure raises `KotoshuError` carrying the Rust
message.

## HTTP client (kotoshu-server)

```python
from kotoshu import Client

client = Client("http://localhost:9292")

result = client.check("helo wrold", language="en")
for err in result.errors:
    print(f"{err.word} -> {err.top_suggestions}")

for sug in client.suggest("helo", max_suggestions=3):
    print(sug.word, sug.confidence)

det = client.detect("bonjour le monde")
print(det.language, det.confidence)
```

`Client(base_url, *, language="en", timeout=30.0, session=None)` with
`health()`, `languages()`, `version()`, `check(text)`, `suggest(word)`,
`detect(text)` and `correct(word)`. Results are `DocumentResult` (`.errors`,
`.success`, `.misspelled_words`), `WordError` (`.word`, `.position`,
`.suggestions`, `.top_suggestions`), `Suggestion` (`.word`, `.distance`,
`.confidence`, `.source`, `.metadata`) and `Detection`. Errors are
`KotoshuError`, with `ResourceNotSetupError` when the server has not set the
language up.

## `KOTOSHU_BACKEND`

- `auto` (default): native when the extension is importable, else HTTP
- `native`: require the native engine (`NativeUnavailableError` when missing)
- `http`: always the HTTP API

`kotoshu.backend()` reports the backend in effect (`"native"` or `"http"`);
`kotoshu.native.available()` whether the extension is importable.

## Importing the extension directly

The extension module is `kotoshu.kotoshu_native`. A top-level
`kotoshu_native` shim ships in the package so that code written against the
retired `kotoshu-native` wheel keeps working; new code should import
`kotoshu`.

## Building from source

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install maturin
cd kotoshu-rs/kotoshu-python
maturin develop
```

Releases are keyless (PyPI trusted publishing) behind the `kotoshu-py-v*`
tag; see [RELEASING.md](RELEASING.md). License: BSD-2-Clause.
