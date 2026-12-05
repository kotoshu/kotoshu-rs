# Releasing the PyPI `kotoshu` package

**State: the `kotoshu` distribution (0.1.0) is the HTTP client published
from the retired kotoshu-python repository; `kotoshu-native` (0.1.1) is
the engine wheel published from here.** Owner decision (2026-12-05): one
package. This directory now builds `kotoshu` itself — the engine wheel
plus the Python API — and the `kotoshu-native` name is retired by a final
stub release that depends on `kotoshu`.

Version lines are independent per package (parsanol policy): the version in
this directory's `Cargo.toml` and `pyproject.toml` (kept in sync — maturin
reads the pyproject) is set by the owner for every release. The first
`kotoshu` release from here must sort above 0.1.0.

## What the package is

A mixed Rust/Python maturin project:

- `kotoshu.kotoshu_native` — the extension module over the same Rust
  engine as the Ruby gem and `@kotoshu/wasm`: `VERSION`, `available()`, and
  a `Dictionary` class (`load(aff_path, dic_path)`, `correct(word)`,
  `suggest(word, limit = 5)` returning dicts of the conformance
  `SUGGESTION_KEYS`), every failure raising `KotoshuNativeError` carrying
  the Rust message. The surface lives in `kotoshu/src/ffi/python`; this
  member is the packaging shim.
- `kotoshu` (the Python API under `python/`) — the HTTP client and the
  native backend behind the `KOTOSHU_BACKEND` guard, ported from the
  kotoshu-python repository unchanged in behavior; `requests` is the
  `http` extra.
- `kotoshu_native` (top-level shim under `python/`) — keeps the old import
  name working.

Wheels are **abi3** (`pyo3/abi3-py310`): one wheel per platform serves
every CPython from 3.10; a new CPython minor version needs no rebuild.

## The wheel matrix (`.github/workflows/python-wheels.yml`)

| Platform | Runner | Build |
|---|---|---|
| linux x86_64 (manylinux_2_28) | `ubuntu-latest` | container, one cp310-abi3 wheel |
| linux aarch64 (manylinux_2_28) | `ubuntu-24.04-arm` | container, one cp310-abi3 wheel |
| linux emulated: i686, armv7l, ppc64le, s390x, riscv64 | `ubuntu-latest` under QEMU | cibuildwheel, one cp310-abi3 wheel each |
| macOS x86_64 | `macos-15-intel` | host, one wheel |
| macOS arm64 | `macos-15` | host, one wheel |
| windows x64 | `windows-latest` | host, one wheel |

Not shipped: windows-on-arm (`windows-arm64` runners cannot build the MSVC
x64 toolchain target and maturin cross-support there is immature) and
32-bit anything — file an issue if a user shows up needing them.

Every wheel is smoke-tested in-matrix before upload: `pip install` the
wheel under CPython 3.10 and 3.13 (the abi3 claim, checked), then
`scripts/python_wheel_smoke.py` (import, VERSION, real
`Dictionary.load`/`correct`/`suggest` over a minimal dictionary — the
fixture-free twin of `scripts/python_smoke.py`). The deep conformance smoke
over the gem fixtures and the package's `tests/` stay in `python-ffi.yml`.

## Build and verify locally (publish-free)

```sh
scripts/python_smoke.sh                 # venv + maturin build + conformance smoke + tests
# or, per-wheel:
python3 -m venv .venv && . .venv/bin/activate
pip install maturin
maturin develop                         # dev loop
maturin build --release --out dist      # one abi3 wheel into dist/
python -m pip install dist/*.whl && python ../scripts/python_wheel_smoke.py
```

## Publish (keyless, tag-gated)

1. Owner sets the version in BOTH this directory's `pyproject.toml` and
   `Cargo.toml` — every bump is an owner decision.
2. PR, merge to main (the release workflow must exist on the default
   branch for trusted publishing to authenticate).
3. Owner pushes the tag `kotoshu-py-v<version>` (distribution plus `-py-v`:
   the bare `kotoshu-v*` prefix belongs to the crates.io release). Tagging
   is always an owner action.
4. `release-pypi.yml` builds the full matrix + sdist (each wheel
   smoke-tested first), then publishes everything with
   `pypa/gh-action-pypi-publish` under `id-token: write`, attestations
   on. No token secret exists to leak.

Never publish a version that has ever been published (PyPI forbids
re-uploads even after yanking); never publish outside the tagged
workflow without the owner saying so.

## Retiring `kotoshu-native`

`kotoshu-native-stub/` is a pure-Python package of the old name whose only
content is a dependency on `kotoshu`: the owner sets its version (above
0.1.1), and `release-pypi.yml` run with the `native-stub` target publishes
it through the same keyless path, so existing `pip install kotoshu-native`
users are carried onto `kotoshu`. Nothing ships a module under that name —
the `kotoshu_native` import name comes from `kotoshu` itself.

## Owner-side trusted-publisher registration (one-time)

Both PyPI projects already exist, so registration is per-project (the
account-level page, pypi.org/manage/account/publishing/, only hosts
PENDING publishers for never-published names). The `kotoshu-native`
publisher for this repository's `release-pypi.yml` is registered; the
`kotoshu` project still points at the retired kotoshu-python repository
and must be re-pointed here before the first tagged release:

1. Merge the PR carrying this `release-pypi.yml` to main (PyPI
   authenticates the workflow file from the default branch).
2. Open `https://pypi.org/manage/project/kotoshu/settings/publishing/`
   and add a publisher (and remove the kotoshu-python one):
   - Owner: `kotoshu`
   - Repository: `kotoshu-rs`
   - Workflow filename: `release-pypi.yml`
   - Environment name: leave blank (none — matches the crates.io, npm and
     `kotoshu-native` registrations; the workflow requests no GitHub
     environment)
3. First tagged release publishes keyless from then on.
