# CLG-SAM

Kind: software

CLG-SAM (Closed Loop Geothermal - Semi Analytical Model): transient wellbore
hydraulic-thermal simulator for closed-loop (AGS) geothermal systems, coupled to
a Slender-Body-Theory (SBT) rock model. The SBT convolution runs in a Rust
engine (PyO3); a NumPy implementation is the accuracy reference.

## Layout

- `src/clg_sam/`: Python package (CLI, input files in `io/`,
  simulation in `orchestrator.py`, `fluid_dynamics.py`, `rock_sbt.py`,
  engine adapters in `backends/`, figures in `viz/`)
- `engines/rust_engine/`: Rust crate `clg_sam_rust_engine`, built by maturin
  through the uv dependency group `rust`
- `examples/`: ready-to-run input files and `run_examples.py`
- `validation/`: comparison with NREL SBT (needs `SupplementaryMaterial/`,
  local only and never committed)
- `docs/`: METHODOLOGY, INPUT_FILE, POSTPROCESSING, ENGINE_SPEC,
  VALIDATION_AND_BENCHMARK; update them together with the code they describe
- `README.md` is the user landing page; developer material goes in
  `CONTRIBUTING.md`

## Run and test

- `uv sync` (builds the Rust engine; `--no-group rust` without a Rust toolchain)
- `just check` or `uv run ruff format`, `uv run ruff check`, `uv run mypy`,
  `uv run pytest` (the full suite takes about 4 minutes)
- Rust tests: `cd engines/rust_engine && cargo test --no-default-features`
- A case: `uv run clg-sam run examples/uloop_circulation_10yr.yaml`

## Notes

- `TANGO` in the docs is the ETH techno-economic simulator that exchanges cases
  as JSON.
- The code goes public under Apache 2.0: name only CLG-SAM, never earlier
  project names, in code, docs and comments.
- Lives in `CLG-SAM/` of the GEG GitHub repository `flexgeo`; CI is
  `.github/workflows/ci.yml` at the repository root.
