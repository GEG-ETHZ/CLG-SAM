set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

# One-time setup after cloning: install deps, approve .envrc (macOS/Linux), and install git hooks
setup: _setup-direnv
    uv sync
    uv run prek install --hook-type pre-commit --hook-type pre-push --overwrite

[unix]
_setup-direnv:
    #!/usr/bin/env sh
    if ! command -v direnv >/dev/null 2>&1; then
        echo ""
        echo "Note: direnv not found (optional — install it for automatic environment activation on cd)."
        echo "  macOS:  brew install direnv"
        echo "  Linux:  sudo apt install direnv"
        echo "  Then add the shell hook: https://direnv.net/docs/hook.html"
        echo ""
    else
        grep -q 'direnv hook' ~/.zshrc 2>/dev/null || grep -q 'direnv hook' ~/.bashrc 2>/dev/null || {
            echo ""
            echo "Note: direnv is installed but not hooked into your shell."
            echo "Add one of the following (as appropriate) to your shell rc file and restart your shell:"
            echo "  ~/.zshrc:   eval \"\$(direnv hook zsh)\""
            echo "  ~/.bashrc:  eval \"\$(direnv hook bash)\""
            echo "  See: https://direnv.net/docs/hook.html"
            echo ""
        }
        direnv allow . || {
            echo ""
            echo "Warning: 'direnv allow .' failed — run it manually after checking your .envrc."
            echo ""
        }
    fi

[windows]
_setup-direnv:
    @echo "Note: direnv is not available on Windows — skipping."

# Format Python code with ruff and Rust code with rustfmt
fmt:
    uv run ruff format .
    cargo fmt --manifest-path engines/rust_engine/Cargo.toml

# Lint Python code with ruff, Rust code with rustfmt --check and clippy (warnings are errors)
lint:
    uv run ruff check .
    cargo fmt --manifest-path engines/rust_engine/Cargo.toml --check
    cargo clippy --manifest-path engines/rust_engine/Cargo.toml --no-default-features --all-targets -- -D warnings
    cargo clippy --manifest-path engines/rust_engine/Cargo.toml --features python -- -D warnings

# Type-check with mypy
typecheck:
    uv run mypy

# Run the Python and Rust test suites
test:
    uv run pytest -v
    cargo test --manifest-path engines/rust_engine/Cargo.toml --no-default-features

# Run all quality checks in CI order: format → lint → typecheck → test
check: fmt lint typecheck test

# Run (or reload) the five example cases and draw their figures into examples/output/
examples:
    uv run python examples/run_examples.py

# Compare with NREL SBT v1 (needs NREL's SBT.py, see docs/VALIDATION_AND_BENCHMARK.md)
validate *args:
    uv run python validation/compare_with_nrel_sbt.py {{args}}

# Rust engine benchmark; writes results/benchmark_report.md
benchmark *args:
    uv run clg-sam benchmark {{args}}
