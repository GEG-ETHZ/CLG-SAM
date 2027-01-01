set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

# Install the dependencies and the git hooks; once per clone
setup:
    uv sync
    uv run prek install

# Format and fix what ruff can; the only recipe that changes files
fix:
    uv run ruff format .
    uv run ruff check --fix .

# Check formatting and lint, without changing files
lint:
    uv run ruff format --check .
    uv run ruff check .

# Type-check with mypy
typecheck:
    uv run mypy .

# Run the tests; arguments go to pytest
test *args:
    uv run pytest {{args}}

# Everything CI runs; `just lint typecheck` skips the tests
check: lint typecheck test

# Rust engine: format check, clippy (warnings are errors), tests, licence notices up to date
rust:
    cargo fmt --manifest-path engines/rust_engine/Cargo.toml --check
    cargo clippy --manifest-path engines/rust_engine/Cargo.toml --locked --no-default-features --all-targets -- -D warnings
    cargo clippy --manifest-path engines/rust_engine/Cargo.toml --locked --features python -- -D warnings
    cargo test --manifest-path engines/rust_engine/Cargo.toml --locked --no-default-features
    uv run --no-project python engines/rust_engine/third_party_licenses.py --check

# Format the Rust engine
rust-fix:
    cargo fmt --manifest-path engines/rust_engine/Cargo.toml

# Write THIRD_PARTY_LICENSES again; after every change to Cargo.lock
licenses:
    uv run --no-project python engines/rust_engine/third_party_licenses.py

# Run (or reload) the five example cases and draw their figures into examples/output/
examples:
    uv run python examples/run_examples.py

# Compare with NREL SBT v1 (needs NREL's SBT.py, see docs/VALIDATION_AND_BENCHMARK.md)
validate *args:
    uv run python validation/compare_with_nrel_sbt.py {{args}}

# Rust engine benchmark; writes results/benchmark_report.md
benchmark *args:
    uv run clg-sam benchmark {{args}}
