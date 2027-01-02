# Changelog

All notable changes to `CLG-SAM` are documented here.
Releases before `1.0.0` (0.x, on [PyPI](https://pypi.org/project/clg-sam/)) may change input
keys, result fields and output files between versions. From `1.0.0` on, `CLG-SAM` follows
[Semantic Versioning](https://semver.org/). A release is the tag `vX.Y.Z` on `main`; it holds
the entries of every pull request merged before it.

## [In Development]

*(Nothing yet.)*

## PR #18 — 2027-01-02: Version 0.2.0

Part of #11. [Pull request](https://github.com/GEG-ETHZ/CLG-SAM/pull/18).

### Changed

- The version is 0.2.0. It holds the changes of PR #12 to #17 below. U-loop results differ slightly
  from 0.1.0 (PR #15: the outlet of the 10-year example is at most 0.21 K colder, after about
  1.4 years, and 0.11 K after 10 years). Version 0.1.0 cannot open U-loop files written by 0.2.0.
- Figures are numbered differently from 0.1.0. Plotting into a folder made by 0.1.0 leaves the old
  ones next to the new ones; empty its `figures/` first.

### Fixed

- A new installation with Python 3.10 on recent macOS starts: it no longer gets SciPy 1.15, which
  cannot be imported there.

## PR #17 — 2027-01-02: Boiling fluid with CoolProp 8.1 and later

Part of #11. [Pull request](https://github.com/GEG-ETHZ/CLG-SAM/pull/17).

### Fixed

- A run no longer stops with "Viscosity is not defined for two-phase states" when the fluid boils
  in the wells and CoolProp 8.1.0 or later is installed. Viscosity and thermal conductivity are
  averaged from those of saturated liquid and vapour. Results do not change with the default
  property backend; with `HEOS`, those of cases with boiling fluid do.

### Changed

- The lock file moves from CoolProp 8.0.0 to 8.2.0.

## PR #16 — 2027-01-02: Benchmark command and numbers in the docs

Part of #11. [Pull request](https://github.com/GEG-ETHZ/CLG-SAM/pull/16).

### Changed

- `clg-sam benchmark` runs its storage cycles with water only (150 bar; it charged with water and
  extracted with CO2 before), so its timings are not comparable with earlier ones. `benchmark.json`
  also holds `two_phase_steps`, and an unknown name in `--cases`, or an empty list, is an error.

### Fixed

- `clg-sam benchmark` runs again. It stopped because a run allows one working fluid, and then in
  the comparison with the NumPy reference. A test now runs the reduced benchmark (`--quick`).
- Numbers in the documentation that came from earlier versions of the cases. In METHODOLOGY.md: the
  effect of each modelling choice on the 10-year example (4.5, 9.4) is for its 4 km deep wells; the
  mean outlet temperature during hot injection (4.9) is averaged over time, 94 degC for the U-loop
  and 113 degC for the coaxial well, instead of over steps; the insulated-producer example (2) says
  which case it is. Section 9.3 states that it compares a 2 km deep variant. The engine timings in
  VALIDATION_AND_BENCHMARK.md are new.

## PR #15 — 2027-01-02: Shorter well elements at the junctions

Part of #11. [Pull request](https://github.com/GEG-ETHZ/CLG-SAM/pull/15).

### Added

- `well.junction_segment_length_m` (in Python `MultilateralULoop.junction_segment_length`), default
  2 m: length of the U-loop elements next to the two toes, where the injector or producer meets the
  laterals. From there the elements double in length up to the normal ones. The value of
  `max_segment_length_m` gives the equal elements of earlier versions.

### Changed

- **U-loop results change slightly.** In the 10-year example the outlet after 10 years is 73.42
  instead of 73.53 degC (-0.11 K) and the extracted heat 236.5 instead of 237.3 GWh (-0.3 %); in the
  seasonal-storage example stored and recovered heat change by less than 0.2 %. Coaxial wells do not
  change.
- U-loops have more elements (206 instead of 160 in the 10-year example), so element numbers, for
  example in custom cross-sections, and the sizes of the saved fields change, and a run takes up to
  1.6 times as long (about 2 s instead of 1.3 s). Results files of earlier versions still load.
- In `results_table.csv`, the rock-wall temperatures at the bottom hole and at the ends of the
  laterals are now those about 1 m from the junction instead of up to 50 m. After 10 years of the
  10-year example the bottom-hole value is 47.4 instead of 51.7 degC.

### Fixed

- The rock temperature near the junctions of a U-loop was far too low, or too high while charging:
  -86 degC at 0.5 m from the injector toe of the 10-year example, with 30 degC injection. It is now
  37 degC. Within about 1 m of a junction the field remains inaccurate, most in the first days after
  a start or a switch.
- The profiles figure draws the rock-wall temperature and heat flux of every lateral as its own line
  instead of one line that jumps between the laterals.
- The commented cross-section in the input templates and examples names an element in the middle of
  the lateral; in the coaxial files the element did not exist.

## PR #14 — 2027-01-02: Table of key results

Part of #11. [Pull request](https://github.com/GEG-ETHZ/CLG-SAM/pull/14).

### Added

- Every run writes `results_table.csv` next to the master file: mass flow, temperature,
  pressure and enthalpy at the wellheads, thermal power and cumulative heat, and the fluid and
  rock-wall conditions at the bottom hole and at the start, middle and end of every lateral
  (coaxial wells: the middle of the horizontal part).
- `output.results_table` sets its rows: an interval (`"1 month"` by default, `"1 year"`, a
  number of days), a list of times, a CSV file of times, or `"none"`. The end of the run is
  always the last row.
- `clg_sam.io.export_results_table` writes the table from Python, also for loaded results;
  `write_outputs` and `viz.full_report` take `results_table=`.
- The fluid enthalpy at every node is kept: `result.node_enthalpy`, `fluid_enthalpy_kJ_kg` in the
  master file and `fluid_enthalpy.csv`. Files written by version 0.1.0 do not hold it: they load
  and plot as before, and the enthalpy columns of their table are empty.
- A run warns when the fluid boils or condenses in the wells, where the single-phase model is not
  reliable, and names the branches. The summary holds `two_phase_steps` and `two_phase_branches`;
  in Python, `result.two_phase()`.

## PR #13 — 2027-01-02: More figures

Part of #11. [Pull request](https://github.com/GEG-ETHZ/CLG-SAM/pull/13).

### Added

- Four figures, drawn with `figures: "all"` or by name:
  - `heat_sources` (`viz.plot_heat_sources`): heat flux along the hole, and heat rate and energy of
    the injector, every lateral and the producer, or of the near-vertical and near-horizontal part
    of a coaxial well.
  - `pumping` (`viz.plot_pumping`): pressure loss split into friction and thermosiphon drive, pump
    power, and heat gained against pumping energy. Surface equipment is not included.
  - `cooled_radius` (`viz.plot_cooled_radius`): how far a temperature change of 1 K and 10 K
    reaches into the rock.
  - `storage_cycles` (`viz.plot_storage_cycles`): energy stored and recovered, and the recovery
    ratio, per storage cycle. Left out for runs with fewer than two cycles.
- `clg-sam plot --key` draws only the key figures.

### Changed

- `clg-sam plot` draws every figure by default, which takes longer than the key figures did.
  `--all` is still accepted.
- `figures: "all"`, and `"sections"` in a list of figures, draw every rock-section plane instead of
  one cross-section. `figures: "key"` still draws one.
- The section figures use colour bands (1, 2, 5, 10, ... K), so small changes far from the well are
  visible. The bands end at the largest change of the borehole-wall temperature, so overshoots next
  to a junction no longer hide the rest. The zoom on the
  injector-toe junction stays smaller than the laterals, also after long runs.
- In Python, `case.output.figures` is the text `"key"` for the key figures, no longer the tuple of
  their names.

## PR #12 — 2027-01-01: Licence notices of the bundled Rust libraries

Part of #11. [Pull request](https://github.com/GEG-ETHZ/CLG-SAM/pull/12).

### Added

- Every wheel now contains `THIRD_PARTY_LICENSES`, the licence notices of the Rust libraries
  compiled into the engine. `just licenses` writes the file from `Cargo.lock`; `just rust`
  (and so CI) fails when it is out of date or when a library has a licence that is not accepted.

### Fixed

- CONTRIBUTING: the release step pushes the tag from a detached checkout, because the pre-push
  hook refuses every push while `main` is checked out.

## PR #10 — 2026-12-21: Faster rock-temperature sections

Part of #9. [Pull request](https://github.com/GEG-ETHZ/CLG-SAM/pull/10).

### Changed

- Rock-temperature sections and exported 3D fields are computed about twice as fast (measured
  on macOS; Windows not measured yet). Terms that cannot have reached a point yet (heat from a
  block that started too recently to have diffused that far, `erfc` argument of 6 or more,
  below 2.2e-17) are skipped in both engines; results change at most in the last digits. The
  gain is largest without pulse merging.
- The Rust engine computes `erfc` with the pure-Rust `libm` crate instead of the C library of
  the operating system, so `erfc` gives the same values on Linux, macOS and Windows and no
  longer depends on the Windows C library `erfc`, the suspected cause of slow fields on
  Windows. Other sources of platform differences (other math functions, the sparse solver,
  CoolProp) remain. All Rust results, not only the fields, can differ from earlier versions in
  the last digits (about 1 ulp per `erfc`). `engine_info()["erfc"]` is now `"libm-crate"`.

### Removed

- The Rust build feature `pure-erfc` and its fallback `erfc`; the `libm` crate replaces both.

## PR #8 — 2026-12-21: Clearer figures

[Pull request](https://github.com/GEG-ETHZ/CLG-SAM/pull/8).

### Added

- `output.times` sets when the profile and section figures are drawn: by default 1 day,
  1 month, 6 months, 1 year and 10 years (as far as the run goes) and the end of the run; or
  the period ends, the end, a list of times in days or with a unit ("6 months"), or a CSV file
  of times. The results file keeps them, so `clg-sam plot` draws the same times;
  `viz.snapshot_times` lists them.
- The schematic comes with a second figure, `<nn>_schematic_end`: the change of the rock
  temperature around the wells at the end of the run (`viz.plot_rock_temperature`). The figures
  after it move up one number.

### Changed

- `output.sections.times` moved to `output.times`.

- Figures: one look for all of them (larger text, left-aligned titles, lighter frames), time
  axes in hours, days or years to suit the run, energy in GWh when large, and readable times
  such as "10 years" instead of "3652.50 d".
- Labels name the engine (or case) only when a figure shows several: a normal run no longer
  shows "(Rust)" in every label.
- The schematic draws each wellbore build-up from above, to scale, with a table of the layers
  (radii, thickness, conductivity), the flow direction in each coaxial channel and the borehole
  diameter. The side view shows depth downwards over the undisturbed rock temperature, and the
  laterals are named on the plan view.
- The well-profile and along-hole figures have one legend for the times at the top, which also
  says which line style is which, e.g. "(dotted line) rock wall". The along-hole profiles mark
  the injector, laterals and producer.
- The wellhead figure shows the mass flow instead of the solver iterations (still in the
  results file under `solver/iterations`), and the flow share of each lateral in %.
- The energy figure shows one bar per year when the run is a single period longer than two
  years.

### Removed

- The space-time figure (`space_time`, `viz.plot_space_time`): it was hard to read, and the
  profile, wellhead and section figures show the same results.

## PR #6 — 2026-12-06: Releases on PyPI

[Pull request](https://github.com/GEG-ETHZ/CLG-SAM/pull/6).

### Added

- Releases on PyPI: `pip install clg-sam` installs the wheel for Windows, macOS or Linux. A
  version tag `vX.Y.Z` makes the Wheels workflow upload the tested wheels and the sdist to PyPI
  through trusted publishing (no stored token); a manual run uploads to TestPyPI as a rehearsal.
- Package metadata for PyPI: project links, classifiers, keywords, authors.
- `CITATION.cff`, so that GitHub offers *Cite this repository*, and README sections on citing
  and on reporting problems.

### Changed

- The version is set in one place, `pyproject.toml`; `clg_sam.__version__` reads it from the
  installed package. The Rust engine has no version of its own: `engine_info()` no longer
  reports one.
- README: installing with `pip install clg-sam` and a quick start that needs no clone; every
  link and image is a full URL, so that the PyPI page shows them.
- mypy checks the code against Python 3.10, the oldest supported version.

### Removed

- The command `clg-sam-benchmark`; `clg-sam benchmark` does the same.

## PR #5 — 2026-12-05: Wheels for Linux, macOS and Windows

[Pull request](https://github.com/GEG-ETHZ/CLG-SAM/pull/5).

### Added

- Wheels for Linux (x86_64, arm64), macOS (arm64, x86_64) and Windows (x86_64), built by the
  new workflow `wheels.yml`, which runs the test suite against each installed wheel on its own
  platform. Installing a wheel needs no Rust toolchain; one wheel per platform serves Python
  3.10 and later.

### Changed

- clg-sam is one package: maturin builds the Python code and the Rust engine together, and the
  engine is the module `clg_sam._rust_engine` (before: the separate package
  `clg_sam_rust_engine`). Building from source (`uv sync`) now always needs a Rust toolchain.
- Code, input templates, examples, the viewer and the tests are plain ASCII, and a test keeps
  them so. Text that CLG-SAM prints or writes (terminal, `report.md`, the input templates)
  says `degC`, `->` and `dt`; figures and the viewer still show °C and arrows.

### Removed

- The `rust` dependency group with `UV_NO_GROUP=rust`, and the test marker `rust_engine` with
  its skipping: the engine is always part of an installed clg-sam.

### Fixed

- A wheel built from the source package held no Python code.
- On Windows, text files were read and written in the Windows code page instead of UTF-8: the
  HTML viewer failed, and input files with characters such as ° could not be read. Every text
  file now has an explicit encoding; input files may also start with a byte-order mark. CI
  fails a test that opens a text file without an encoding.

## PR #3 — 2026-12-04: Readable figures and two new warnings

[Pull request](https://github.com/GEG-ETHZ/CLG-SAM/pull/3).

### Added

- README: the example U-loop in the interactive 3D viewer, below the scheme figure.
- A warning when time steps do not converge (before, only `result.converged` and the verbose
  output showed it).
- A warning when a saved result is loaded without the engine that wrote it and the NumPy
  engine rebuilds the rock model instead.

### Fixed

- Scheme figure: the inlet and outlet labels and "ground surface" stay inside the plot.
- Wellhead figure: period names no longer overlap when periods are short, and a comparison
  names every well in its title, not only the first.

### Removed

- `utils.plot_geometry`, which nothing used (`viz.plot_3d` and `viz.plot_schematic` draw the
  geometry).

## PR #2 — 2026-12-04: Landing-page README

[Pull request](https://github.com/GEG-ETHZ/CLG-SAM/pull/2).

### Changed

- README: a landing page with a figure, a status note, a quick start that runs an example
  first, and how to work without Rust (`UV_NO_GROUP=rust` and `engines: ["NumPy"]`).
- Tests that run the Rust engine carry the marker `rust_engine`: without the engine they are
  skipped instead of failing; in CI they always run.

### Fixed

- The message shown when the Rust engine is not built named a `maturin` command that does not
  fit the uv setup; it now says to run `uv sync` or to use the NumPy engine.

## PR #1 — 2026-12-04: Standalone repository with the GEG checks

[Pull request](https://github.com/GEG-ETHZ/CLG-SAM/pull/1).
Standalone repository: CLG-SAM moves to its own repository, GEG-ETHZ/CLG-SAM, with the
group's checks and CI.

### Changed

- Checks follow the GEG group setup: `just setup`, `fix`, `lint`, `typecheck`, `test` and
  `check` for Python; `just rust` and `just rust-fix` for the Rust engine.
- Git hooks: ruff, mypy and gitleaks on every commit, a commit-message check, gitleaks on
  push. Tests no longer run as a push hook; they run in `just check` and in CI.
- CI (`.github/workflows/ci.yml`): one job runs `just check`, one runs `just rust`.
- Agent instructions move from `CLAUDE.md` to `AGENTS.md`.

### Removed

- `just fmt` (use `just fix` and `just rust-fix`) and the direnv setup (`.envrc`).

The entries below are pull requests of GEG-ETHZ/flexgeo, where CLG-SAM started. That
repository is internal, so they name the pull requests without a link.

## flexgeo PR #47 — 2026-12-02: Strict checks and descriptive names

Pull request GEG-ETHZ/flexgeo#47. Results are bit-identical with both engines.

### Changed

- The code passes `mypy --strict` and the full ruff rule set, including docstrings and naming
  (pep8-naming), with no exceptions.
- Descriptive names replace the short symbols everywhere: Python, the Rust engine and the arrays
  passed between them (`T_s` → `solid_temperature`, `R_q` → `fluid_side_resistance`, `p` →
  `pressure`, `rho` → `density`, ...). `docs/METHODOLOGY.md` §5 maps each equation symbol to its
  code name; `CONTRIBUTING.md` states the naming and unit rules.
- Rust engine: formatted with rustfmt (110 characters, as Python) and clean under clippy with
  warnings as errors; `just fmt`, `just lint`, `just test` and CI now run rustfmt, clippy and
  `cargo test` next to ruff, mypy and pytest. Minimum Rust version 1.88.

### Breaking

No aliases are kept; there are no earlier users.

- Result fields (`SimulationResult`): `T_in`, `T_out` → `inlet_temperature`, `outlet_temperature`;
  `p_in`, `p_out` → `inlet_pressure`, `outlet_pressure`; `Q_rock`, `Q_fluid`, `Q_storage` →
  `rock_heat_flow`, `fluid_heat_flow`, `fluid_storage_heat_flow`; `T_nodes`, `p_nodes` →
  `node_temperature`, `node_pressure`; `T_wall`, `q_rock` → `rock_wall_temperature`,
  `rock_heat_flux`; `fractions` → `branch_fractions`. `energy_balance()` keys: `E_rock_J` →
  `rock_heat_J` (also `fluid_heat_J`, `fluid_storage_heat_J`, `rock_heat_<period>_J`).
- Python API: `SimulationConfig(dt, dt_growth, dt_max)` → `time_step`, `time_step_growth`,
  `max_time_step`; `FluidState` fields → `pressure`, `temperature`, `density`, `enthalpy`,
  `heat_capacity`, `viscosity`, `conductivity`; `ConstantProperties(rho, cp, mu, k)` →
  `density`, `heat_capacity`, `viscosity`, `conductivity`; `state_ph` → `state_from_enthalpy`;
  `KernelOptions(n_gauss, ps_ratio, screen_tol)` → `gauss_points`, `point_source_ratio`,
  `screening_tolerance`; `SolverOptions(theta, tol_*)` → `exchange_weight`, `*_tolerance`;
  rock model `A`, `T0` → `response_matrix`, `initial_rock_temperature`; `FlowNetwork` fields
  (`cell_up` → `cell_upstream_node`, `cell_dn` → `cell_downstream_node`, ...).
- Input keys: `solver.theta` → `solver.exchange_weight`; survey `md_m` → `measured_depth_m`;
  trajectory CSV columns `x,y,z` / `tvd` / `md,inc,azi` (and their aliases) → `x_m,y_m,z_m` /
  `true_vertical_depth_m` / `measured_depth_m,inclination_deg,azimuth_deg`. The older names
  `phases` and `sections.times: "phase_ends"` are no longer accepted. `output.formats: ["hdf5"]`
  now stops with a message that the `.h5` master file is always written (it was silently ignored).
- Output files (HDF5, CSV, JSON, VTK, viewer): `T_in_C`, `T_out_C` → `inlet_temperature_C`,
  `outlet_temperature_C`; `p_in_bar`, `p_out_bar` → `inlet_pressure_bar`, `outlet_pressure_bar`;
  `Q_rock_W`, `Q_fluid_W`, `Q_storage_W` → `rock_heat_flow_W`, `fluid_heat_flow_W`,
  `fluid_storage_heat_flow_W`; `E_rock_cumulative_MWh` → `cumulative_rock_heat_MWh`;
  `T_geotherm_C` → `geotherm_temperature_C`; section `T_C`, `dT_K` → `temperature_C`,
  `temperature_difference_K`; summary and benchmark keys follow the same pattern. Results saved
  by earlier versions cannot be loaded.
- Command line: `clg-sam benchmark --dt` and `validation/compare_with_nrel_sbt.py --dt` →
  `--time-step`.
- Removed: the readers for result files written before these changes, and the aliases
  `viz.plot_ags_3d` (use `plot_3d`) and `node_along_hole` (use `geometry.along_hole_coordinate`).

## flexgeo PR #1 — 2026-11-03: First version

### Added

- CLG-SAM: transient wellbore hydraulic-thermal simulator for closed-loop geothermal wells
  (coaxial CXA and CXC, multilateral U-loops), coupled to a semi-analytical Slender-Body-Theory
  rock model; heat production and seasonal storage with water or sCO₂.
- Rust engine for the rock convolution, wellbore assembly and sparse solve, with a NumPy
  reference implementation.
- Command line `clg-sam` (`init`, `check`, `run`, `plot`, `benchmark`); YAML, JSON and TOML
  input files; results in HDF5, CSV and JSON; figures and an optional interactive viewer.
- Example cases, validation against NREL SBT v1 and an engine benchmark.
- Documentation: README, `CONTRIBUTING.md` and `docs/`.
- Tooling: uv, `justfile`, prek git hooks, ruff, mypy, pytest, GitHub Actions CI.

<!-- Version comparison links — verify and update when cutting a release.
     Label is [Unreleased] (not [In Development]) so changelog tooling recognises it. -->
[Unreleased]: https://github.com/GEG-ETHZ/CLG-SAM/commits/main
