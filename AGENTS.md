# AGENTS.md

CLG-SAM (Closed Loop Geothermal - Semi Analytical Model) simulates closed-loop (AGS)
geothermal wells: a transient wellbore hydraulic-thermal model coupled to a
Slender-Body-Theory (SBT) rock model. The SBT convolution runs in a Rust engine (PyO3);
a NumPy implementation of the same algorithm is the accuracy reference.

The group's rules for code (branches, commits, checks, secrets) are in geg-ops:
[https://ops.geg.ethz.ch/computing/code/](https://ops.geg.ethz.ch/computing/code/). This file holds only what is specific to this repository.

## Commands

`just` is a dev dependency: run the recipes as `uv run just <recipe>`, or as `just <recipe>`
once `.venv` is activated.

```bash
just setup            # once per clone: dependencies (builds the Rust engine) and git hooks
just fix              # format and autofix Python; the only Python recipe that changes files
just check            # Python: ruff, mypy, pytest (about 4 minutes)
just lint typecheck   # fast check without the tests
just test -k name     # arguments go to pytest
just rust             # Rust engine: rustfmt --check, clippy (warnings are errors), cargo test, licence notices
just licenses         # rewrite THIRD_PARTY_LICENSES; after every change to Cargo.lock
just rust-fix         # format the Rust engine
just check rust       # everything CI runs
uv build              # source package and a wheel for this platform, in dist/
uv run clg-sam run examples/uloop_circulation_10yr.yaml   # one case
```

Building from source (`uv sync`) needs a Rust toolchain; users install a wheel and need none.
`.github/workflows/wheels.yml` builds the wheels for Linux, macOS and Windows and runs the
tests against each; it runs on pull requests that touch the engine or the build, on `main`
and on tags, or by hand: `gh workflow run wheels.yml --ref <branch>`.

The version is set only in `pyproject.toml`. A tag `vX.Y.Z` on `main` publishes
to PyPI through the Wheels workflow; the steps are in CONTRIBUTING.md under *Releasing*.

## Layout

- `src/clg_sam/`: Python package (CLI, input files in `io/`, simulation in
  `orchestrator.py`, `fluid_dynamics.py`, `rock_sbt.py`, engine adapters in `backends/`,
  figures in `viz/`)
- `engines/rust_engine/`: Rust crate `clg_sam_rust_engine`, compiled by maturin into the
  extension module `clg_sam._rust_engine` of the one clg-sam package (`[tool.maturin]`)
- `examples/`: ready-to-run input files and `run_examples.py`
- `validation/`: comparison with NREL SBT (needs `SupplementaryMaterial/`, local only)
- `docs/`: METHODOLOGY, INPUT_FILE, POSTPROCESSING, ENGINE_SPEC, VALIDATION_AND_BENCHMARK
- `README.md` is the user landing page; developer material goes in `CONTRIBUTING.md`

## Conventions

- Work on a branch; `main` changes through pull requests. The hooks refuse commits to
  `main` and `develop`. Never `--no-verify`.
- Conventional commits with a scope, saying why; no AI attribution.
- Dependencies with `uv add` (`uv add --dev` for tools); commit `uv.lock`.
- The Rust and NumPy engines implement the same algorithm (`docs/ENGINE_SPEC.md`) and must
  agree to round-off: change both together.
- Names and units follow `CONTRIBUTING.md` (descriptive names, SI units, temperatures in °C).
- Code, templates, examples, the viewer, tests and settings are plain ASCII (a test checks it;
  figures use `\N{DEGREE SIGN}`-style escapes). Every text file is opened with
  `encoding="utf-8"` (`"utf-8-sig"` for files users write); CI fails a test that omits it.
- Update `docs/` together with the code it describes, and `CHANGELOG.md` for every pull
  request into `main`.
- Never commit `SupplementaryMaterial/`: papers and third-party code under other licences.
- `TANGO` in the docs is the ETH techno-economic simulator that exchanges cases with CLG-SAM
  as JSON.
