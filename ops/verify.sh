#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -d "$HOME/.cargo/bin" ]]; then
    export PATH="$HOME/.cargo/bin:$PATH"
fi

if [[ -d ".venv/bin" ]]; then
    export PATH="$ROOT_DIR/.venv/bin:$PATH"
fi

echo "[verify] 1/5 ruff format --check"
ruff format --check .

echo "[verify] 2/5 ruff check (incl. TID251)"
ruff check .

echo "[verify] 3/5 mypy --strict"
mypy src/cv_edge_sdk

echo "[verify] 4/5 pytest tests/unit"
pytest tests/unit -q

if [[ -f "crates/cv-edge-sdk-rs/Cargo.toml" ]] && command -v cargo >/dev/null 2>&1; then
    echo "[verify] 5/5 cargo test & Cargo.lock openssl-sys check"
    cargo test --manifest-path crates/cv-edge-sdk-rs/Cargo.toml
    if [[ ! -f "crates/cv-edge-sdk-rs/Cargo.lock" ]]; then
        echo "ERROR: crates/cv-edge-sdk-rs/Cargo.lock is missing" >&2
        exit 1
    fi
    if grep -q 'name = "openssl-sys"' crates/cv-edge-sdk-rs/Cargo.lock; then
        echo "ERROR: forbidden openssl-sys found in crates/cv-edge-sdk-rs/Cargo.lock" >&2
        exit 1
    fi
else
    echo "[verify] 5/5 cargo crate not present yet — skipping Rust step"
fi

echo "[verify] ALL CHECKS PASSED"
