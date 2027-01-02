# Contributing to CLG-SAM

This page is for people who change the code. To use CLG-SAM, see the [README](README.md).

## Set up

You need [uv](https://docs.astral.sh/uv/) and a stable [Rust toolchain](https://rustup.rs). [just](https://just.systems) comes with the project as a dev dependency: run the recipes as `uv run just <recipe>`, or as `just <recipe>` once `.venv` is activated.

```bash
uv run just setup   # once: uv sync (builds the Rust engine) and installs the git hooks
```

Run `just setup` once per clone, and again after you move or rename the folder: the environment and the git hooks store absolute paths.

[maturin](https://www.maturin.rs) builds clg-sam as one package (`[tool.maturin]` in `pyproject.toml`): `uv sync` installs the Python code from `src/` in place, so a change to it takes effect at once, and compiles the Rust engine into `src/clg_sam/_rust_engine.*` (not version-controlled). `uv sync` and `uv run` compile the engine again when a file in `engines/rust_engine/` changes. People who only use CLG-SAM install a wheel and need no Rust.

## Checks

```bash
just check        # Python: lint, type-check, test (or one at a time: just lint | typecheck | test)
just rust         # Rust engine: rustfmt --check, clippy, cargo test, licence notices
just fix          # format and autofix Python (just rust-fix formats Rust)
```

`just check` runs ruff, mypy and pytest for Python; `just rust` runs rustfmt, clippy (warnings are errors) and `cargo test` for the Rust engine, and checks that `THIRD_PARTY_LICENSES` is up to date. Run `just check rust` before you open a pull request: CI runs both. The Rust checks need the two toolchain components once: `rustup component add rustfmt clippy`. Rust lines follow the same 110-character limit as Python (`engines/rust_engine/rustfmt.toml`).

On every commit, the git hooks run ruff, mypy and gitleaks (secrets) and check the commit message; on every push, gitleaks scans the commits not yet pushed. They block direct commits to `main` and `develop`. Tests are not a hook: the full suite takes about 4 minutes, so it runs in `just check` and in CI. CI (`.github/workflows/ci.yml`) runs `just check` and `just rust` on every pull request.

## Wheels

`uv build` writes the source package and a wheel for your own platform to `dist/`.

`.github/workflows/wheels.yml` builds the wheels that users install, for Linux (x86_64, arm64), macOS (arm64, x86_64) and Windows (x86_64), and runs the test suite against each installed wheel on its own platform. One wheel per platform serves Python 3.10 and later (abi3). The workflow runs when a pull request changes the engine or the build (`engines/`, `src/clg_sam/backends/`, `pyproject.toml`, `uv.lock`, `THIRD_PARTY_LICENSES`), after every merge into `main`, and on version tags. A change elsewhere that could behave differently on Windows or macOS (file paths, for example) is tested there before the merge with `gh workflow run wheels.yml --ref <branch>`. The wheels of a run are under its *Artifacts*.

### Licences of the Rust libraries

The Rust libraries are compiled into every wheel, so their licence notices ship with it: `THIRD_PARTY_LICENSES`. After a change to `engines/rust_engine/Cargo.lock`, run `just licenses` and commit the file; `just rust` fails while it is out of date, and for a library whose licence is not on the accepted list in `engines/rust_engine/third_party_licenses.py`. A crate can also contain code from other projects under further licences (faer does); its notices are copied, but read them when you add or update a library.

## Releasing

A release is a version tag on `main`. The tag starts the Wheels workflow, which builds and tests every wheel and then uploads them with the sdist to [PyPI](https://pypi.org/project/clg-sam/). The upload uses trusted publishing: PyPI trusts this workflow, so no password or token is stored.

1. In a pull request, set the new version in `pyproject.toml` (`version = "0.2.0"`), the one place for it, run `uv lock`, and add the changelog entry. Merge it.
2. Optional rehearsal: `gh workflow run wheels.yml --ref main -f testpypi=true` uploads to [TestPyPI](https://test.pypi.org/project/clg-sam/). Try it in a fresh environment: `pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ clg-sam`.
3. Tag the merge commit and push the tag (`--detach`, because the pre-push hook refuses every push while `main` is checked out):
   ```bash
   git switch main && git pull
   git tag v0.2.0
   git switch --detach && git push origin v0.2.0; git switch main
   ```
4. Follow the run under *Actions > Wheels*; the upload is its last job. A version can be uploaded once only, so the job stops if the tag does not match the version in `pyproject.toml`.

## Names and units

- Ruff checks the naming rules (pep8-naming) with no exceptions.
- Every physical or numerical quantity has a descriptive name, in Python and in Rust alike: `solid_temperature`, not `T_s`; `pressure`, not `p`; `density`, not `rho`. Loop indices (`i`, `j`), plot handles (`fig`, `ax`) and file handles may stay short. The table "Symbols in the code" in docs/METHODOLOGY.md §5 maps the equation symbols to the code names; add a row when you add a symbol.
- The arrays passed to the engine have the same name as the Python dictionary key, the NumPy reference variable and the Rust parameter (`fluid_side_resistance`, `solid_temperature_old`, docs/ENGINE_SPEC.md). They are passed positionally, so a new array goes in the same place in `rust_backend.py`, `solve_energy_numpy` and the Rust signature.
- Units in code are SI, except temperatures in °C. Such names carry no unit. A value in another unit says so: `temperature_kelvin`, `cumulative_heat_mwh`, `time_step_hours`.
- Code, input templates, examples, the viewer, the tests and the settings files are plain ASCII; a test checks it. Comments and docstrings write `theta`, `dt`, `->`, `degC`; text that CLG-SAM prints or writes does too. Figures show symbols through Python's named escapes (`"[\N{DEGREE SIGN}C]"`) or matplotlib's math notation, the viewer through HTML entities (`&deg;`). Only the Markdown documentation may use other characters.
- Every text file is opened with an explicit encoding: `encoding="utf-8"`, or `"utf-8-sig"` for files people write themselves (input files and their CSV files, which Windows editors may start with a byte-order mark). Without it, Windows reads and writes its own code page. CI fails a test that opens a text file without an encoding.
- Input keys are descriptive and carry the unit the file expects: `time_step_hours`, `inlet_temperature_C`, `measured_depth_m`.
- Output-file keys (CSV columns, HDF5 datasets, JSON keys) are the descriptive name plus a short unit: `outlet_temperature_C`, `rock_heat_flow_W`, `inlet_pressure_bar`.
- Result fields, input keys and output-file keys are the user interface. Renaming one is a breaking change and needs a changelog entry.

## Branches and pull requests

1. Start every change on a new branch from `main`, named `<type>/<description>`, e.g. `feat/heat-pump-coupling` or `fix/annulus-friction`.
2. Write commit messages in the Conventional Commits format, e.g. `fix(rock): correct the image-source sign`.
3. Push the branch and open a pull request into `main`. One colleague reviews it.
4. Add an entry to [CHANGELOG.md](CHANGELOG.md) under `[In Development]`.
5. Merge with **Squash and merge**. GitHub then deletes the branch.

## Documentation

Update the docs together with the code they describe:

| file | describes |
|---|---|
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | equations, methods, numerical choices, user guide |
| [docs/INPUT_FILE.md](docs/INPUT_FILE.md) | every input key |
| [docs/POSTPROCESSING.md](docs/POSTPROCESSING.md) | figures and output files |
| [docs/ENGINE_SPEC.md](docs/ENGINE_SPEC.md) | the exact algorithm that the Rust and NumPy engines share |
| [docs/VALIDATION_AND_BENCHMARK.md](docs/VALIDATION_AND_BENCHMARK.md) | NREL comparison and engine timings |

## Source layout

```text
CLG-SAM/
├── pyproject.toml, uv.lock, justfile, THIRD_PARTY_LICENSES
├── src/clg_sam/           # Python package
│   ├── cli.py, __main__.py        # command line: clg-sam init | check | run | plot | benchmark
│   ├── workflow.py                # run_case: input file -> simulation(s) -> data, figures, report
│   ├── io/                        # PRE-PROCESSING and FILES
│   │   ├── case.py                #   input-file reader and validator (YAML / JSON / TOML) -> Case
│   │   ├── outputs.py             #   master result file <case>.h5 (+ optional CSV, JSON, YAML, ParaView)
│   │   ├── saved.py               #   load_results: rebuild results from a .h5 file to plot without re-running
│   │   └── templates/             #   annotated input templates: u_loop.yaml, coaxial.yaml
│   ├── orchestrator.py            # SIMULATION: SimulationConfig, OperatingPeriod, Simulator (time loop)
│   ├── fluid_dynamics.py          #   friction / Nusselt closures, momentum march, lateral balancing, energy system
│   ├── geometry.py                #   trajectories, CoaxialWell, MultilateralULoop, FlowNetwork
│   ├── properties.py              #   CoolProp (BICUBIC&HEOS or HEOS) and constant-property fluids
│   ├── rock_sbt.py                #   SBT rock model (response tables, history, pulse merging, current-pulse matrix)
│   ├── backends/                  #   engine adapters: base.py (ABC), rust_backend.py, numpy_backend.py
│   ├── viz/                       # POST-PROCESSING (one function per figure)
│   │   ├── plots.py               #   plot_schematic, plot_3d, plot_wellhead, plot_runtime, ...
│   │   ├── sections.py            #   section planes and rock-temperature fields
│   │   ├── compare.py             #   run_backends, agreement, benchmark_engines
│   │   ├── report.py              #   full_report (batch of figures + data + report.md)
│   │   └── viewer.py              #   optional interactive HTML viewer
│   └── main.py, utils.py          # engine benchmark driver and its helpers
├── engines/rust_engine/           # Cargo crate, built by maturin into clg_sam._rust_engine
│   ├── src/lib.rs, greens.rs, convolution.rs, wellbore.rs, special.rs
│   └── third_party_licenses.py    # writes THIRD_PARTY_LICENSES (just licenses)
├── examples/                      # five ready-to-run cases + run_examples.py
├── validation/                    # compare_with_nrel_sbt.py
├── tests/                         # test_fluid, test_engines, test_io, test_viz
└── docs/
```

Generated locally and not version-controlled: `examples/output/`, `results/` (benchmark and validation output) and `SupplementaryMaterial/` (papers and third-party code used during development).

## Rust–Python boundary

Only C-contiguous `float64`/`int64` NumPy arrays cross the boundary, never custom objects.

Rust borrows the NumPy buffers in place (`PyReadonlyArray::as_slice`) and moves its result `Vec`s into NumPy without copying. All heavy loops release the GIL and run on rayon.

The NumPy reference implements the same algorithm step for step ([docs/ENGINE_SPEC.md](docs/ENGINE_SPEC.md)). The two engines must agree to round-off; a larger difference is a bug.
