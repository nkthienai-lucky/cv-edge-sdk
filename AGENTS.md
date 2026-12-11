# AGENTS.md — cv-edge-sdk

## Local Verification
Run `./ops/verify.sh` before every commit (`ruff format --check .`, `ruff check .` with `TID251`, `mypy src/cv_edge_sdk`, `pytest tests/unit -q`, `cargo test` + `Cargo.lock` `openssl-sys` check).

## Repository Layout
- `src/cv_edge_sdk/`: pure Python core (`observability`, `inference`, `ingest`, `tracking`, `reid`, `export`, `runtime`).
- `crates/cv-edge-sdk-rs/`: optional Rust PyO3 0.28 crate (`cv_edge_sdk_rs`).
- `tests/unit/`, `eval/`, `ops/`, `docs/`: tests, benchmarks, verify scripts, specs/ADRs.

## Rust PyO3 Build
Build and install into `.venv` strictly with:
```bash
PATH="$HOME/.cargo/bin:$PATH" uvx maturin build --release -m crates/cv-edge-sdk-rs/Cargo.toml --interpreter .venv/bin/python -o /tmp/sdk_wheels
uv pip install --reinstall /tmp/sdk_wheels/*.whl
```
Never use `uv run --with maturin maturin develop` (installs into an ephemeral cache).

## Non-Mechanizable Rules
- `STATUS.md` is a real-only ledger: never enter estimated metrics; update only from verified script outputs with Git SHA and artifact path.
- Record execution incidents in `LESSONS.md` §2 (`YYYY-MM-DD [SUCCESS|WARNING|FAILURE]`).
- During M1, never modify sibling consumer repos (`smart-traffic-vn`, `edge-mtmc-tracker`).
