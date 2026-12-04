# CLG-SAM

[![CI](https://github.com/GEG-ETHZ/CLG-SAM/actions/workflows/ci.yml/badge.svg)](https://github.com/GEG-ETHZ/CLG-SAM/actions/workflows/ci.yml)
[![Wheels](https://github.com/GEG-ETHZ/CLG-SAM/actions/workflows/wheels.yml/badge.svg)](https://github.com/GEG-ETHZ/CLG-SAM/actions/workflows/wheels.yml)
[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache%202.0-blue.svg)](LICENSE)

**Closed Loop Geothermal – Semi Analytical Model.** CLG-SAM simulates closed-loop geothermal wells (Advanced Geothermal Systems, AGS) over months to decades: heat production and seasonal thermal storage, with water or supercritical CO₂. It models the wellbore as a 1D transient hydraulic–thermal network and couples it to a semi-analytical **Slender-Body-Theory (SBT)** rock model. A ten-year case runs in seconds.

CLG-SAM is developed within Geothermal Energy and Geofluids (GEG), ETH Zurich.

![A U-loop with four laterals at 4 km depth: plan view, side view and the cross-sections of the vertical wells and the laterals](docs/images/uloop_scheme.png)

<p align="center"><img src="docs/images/uloop_viewer_3d.png" alt="The same U-loop in the interactive 3D viewer, coloured by fluid temperature" width="320"></p>

*One of the example cases: a U-loop with four laterals at 4 km depth (`examples/uloop_circulation_10yr.yaml`), drawn by CLG-SAM. Top: plan and side views with the cross-sections of the wells. Bottom: the fluid temperature along the loop in the interactive 3D viewer (dark: cold, bright: hot).*

> **Status:** in development (version 0.1.0, pre-release). Input keys, result fields and output files can still change; [CHANGELOG.md](CHANGELOG.md) lists every change.

## Features

- **Two well types:** coaxial (pipe-in-pipe, injection down the annulus or down the tube) and multilateral U-loops (injector → N laterals → producer), along arbitrary 3D trajectories.
- **Operation:** any schedule of injection flow, temperature, pressure and shut-in, from a list of periods, a CSV file, or step by step from Python.
- **Fluids:** water and sCO₂ with CoolProp properties, or constant properties.
- **Wellbore:** pressure and enthalpy along the loop; friction, heat transfer and heat stored in casing, cement and insulation.
- **Rock:** SBT model with thermal interference between laterals, ground-surface effect, and the rock temperature anywhere around the wells.
- **Fast:** the rock model and the linear solves run in a Rust engine. A NumPy implementation of the same algorithm is the reference, and the two agree to round-off.
- **Validated** against NREL's SBT code.
- **Outputs:** one HDF5 results file per run, figures, a Markdown report, ParaView files and an HTML viewer.

## Install

Ready-built packages (wheels) for Windows, macOS and Linux come with the first release on PyPI; then `pip install clg-sam` is all it takes, without Rust. Until then, install from the repository. You need [uv](https://docs.astral.sh/uv/) and a stable [Rust toolchain](https://rustup.rs):

```bash
git clone https://github.com/GEG-ETHZ/CLG-SAM.git
cd CLG-SAM
uv sync                      # creates .venv and builds clg-sam with its Rust engine
```

**No Rust toolchain?** Download the wheel for your system from the latest run of the [Wheels workflow](https://github.com/GEG-ETHZ/CLG-SAM/actions/workflows/wheels.yml) (under *Artifacts*), unzip it and install the `.whl` file inside with `pip install <file name>`. Then run the commands below without `uv run`.

All commands below run in the repository folder. `uv run` uses the project's environment, so nothing needs to be activated. [just](https://just.systems) comes with the project and gives short commands: `uv run just <recipe>`.

## Quick start

Run an example case:

```bash
uv run clg-sam run examples/uloop_circulation_10yr.yaml
```

The results go to `examples/output/uloop_circulation_10yr/uloop_circulation_10yr.h5`. Draw the key figures from it:

```bash
uv run clg-sam plot examples/output/uloop_circulation_10yr/uloop_circulation_10yr.h5
```

[Example cases](#example-cases) below runs all five examples with figures, ParaView files and an interactive `viewer.html`.

Then set up your own case:

1. Create an annotated input file (`--type u-loop` or `--type coaxial`):
   ```bash
   uv run clg-sam init my_case.yaml --type u-loop
   ```
2. Edit it: geometry, rock, operating periods, engines and outputs. Every option is explained inside the file.
3. Check it. This reports every problem with a suggestion:
   ```bash
   uv run clg-sam check my_case.yaml
   ```
4. Run it. The results go to `output/my_case/my_case.h5`, next to the input file:
   ```bash
   uv run clg-sam run my_case.yaml
   ```
5. Draw the key figures from the saved results, without running again (`--all` for every figure):
   ```bash
   uv run clg-sam plot output/my_case/my_case.h5
   ```

Input files are YAML for people and JSON (or a Python `dict` with the same keys) for exchange with other tools, such as TANGO, the techno-economic simulator of ETH Zurich. TOML is also accepted. Every key is described in [docs/INPUT_FILE.md](docs/INPUT_FILE.md).

## Example cases

[examples/](examples/) contains five ready-to-run cases:

| case | well | operation |
|---|---|---|
| [uloop_circulation_10yr](examples/uloop_circulation_10yr.yaml) | U-loop: injector and producer 4 km deep and 1.5 km apart, 4 laterals 100 m apart | water circulation for 10 years, 30 °C injection, 50 t/h |
| [uloop_seasonal_storage](examples/uloop_seasonal_storage.yaml) | same, but 2 km deep | 3 annual cycles: 3 months hot injection (130 °C), 3 months soak, 3 months production (30 °C injection), 3 months wait |
| [coaxial_cxa_circulation_10yr](examples/coaxial_cxa_circulation_10yr.yaml) | coaxial: ~2 km TVD + 1.5 km horizontal, insulated tube, cased and cemented | CXA (injection down the annulus, production up the tube), 10 years |
| [coaxial_cxc_circulation_10yr](examples/coaxial_cxc_circulation_10yr.yaml) | same | CXC (injection down the tube, production up the annulus), 10 years |
| [coaxial_seasonal_storage](examples/coaxial_seasonal_storage.yaml) | same, CXA | the seasonal cycle above, from the operation file [seasonal_storage.csv](examples/seasonal_storage.csv) |

Run all five (needs the Rust engine):

```bash
uv run just examples
# or: uv run python examples/run_examples.py
```

This takes about 30 s. A case runs again only when its input file changed; otherwise its saved results are loaded. Each case writes `examples/output/<case>/` with the results file, figures, ParaView files and `viewer.html`. Comparison figures (CXA vs CXC, U-loop vs coaxial storage) go to `examples/output/comparisons/`.

| case | result |
|---|---|
| U-loop circulation | outlet 73.5 °C after 10 years; 237.3 GWh extracted; fluid travel time 10.3 h |
| U-loop seasonal storage | 4.6 GWh stored and 3.3 GWh recovered per cycle (72 %) |
| coaxial CXA / CXC circulation | outlet 36.9 / 36.5 °C after 10 years; 37.0 / 34.2 GWh extracted |
| coaxial seasonal storage | 2.2 GWh stored and 1.5 GWh recovered per cycle (67 %) |

The coaxial wells lose heat between the annulus and the tube, which flow in opposite directions; [docs/METHODOLOGY.md §4.9](docs/METHODOLOGY.md#49-coaxial-wells-how-injection-and-production-share-one-borehole) explains this.

## Use from Python

```python
from clg_sam import load_case, viz

case = load_case("my_case.yaml")
results = viz.run_backends(case.config, backends=case.engines)  # {engine name: result}

viz.plot_wellhead(results, "wellhead.png")       # one line per figure
viz.plot_profiles(results, "profiles.png")
```

A case can also be built directly in Python (`SimulationConfig`, `OperatingPeriod`, `Simulator`), and a run can be driven step by step, e.g. from market prices. See [docs/METHODOLOGY.md §7](docs/METHODOLOGY.md#7-running-simulations) and the catalogue of figures in [docs/POSTPROCESSING.md](docs/POSTPROCESSING.md).

## Outputs

Every run writes one results file, `output/<case>/<case>.h5` (HDF5). It holds the input, the geometry, every engine's time series and fields, the rock-temperature sections, the energy balance and the timings. Every dataset carries its units and a description.

```python
from clg_sam.io import read_results, load_results

d = read_results("output/my_case/my_case.h5")         # nested dicts of NumPy arrays
results = load_results("output/my_case/my_case.h5")   # the same results as after a run, ready to plot
```

Optional extras, selected under `output` in the input file:
- figures;
- CSV, JSON or YAML exports;
- ParaView files;
- a Markdown report;
- an interactive `viewer.html`.

See [docs/POSTPROCESSING.md](docs/POSTPROCESSING.md).

## Validation and performance

On NREL SBT's own examples with matching closures, the outlet temperature after 30 days differs from NREL's by 0.15 °C (coaxial) and 0.6 °C (U-loop). A coupled run of 624 half-hour steps takes about 1 s. Details, and how to reproduce them with `uv run just validate` and `uv run just benchmark`, are in [docs/VALIDATION_AND_BENCHMARK.md](docs/VALIDATION_AND_BENCHMARK.md).

## Documentation

| document | answers |
|---|---|
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | What is modelled and how: equations, methods, numerical choices, references. Also the user guide. |
| [docs/INPUT_FILE.md](docs/INPUT_FILE.md) | What every input key means. |
| [docs/POSTPROCESSING.md](docs/POSTPROCESSING.md) | Which figures and output files exist and how to make them. |
| [docs/VALIDATION_AND_BENCHMARK.md](docs/VALIDATION_AND_BENCHMARK.md) | How the results compare with NREL SBT and how fast the engines are. |
| [docs/ENGINE_SPEC.md](docs/ENGINE_SPEC.md) | The exact algorithm of the Rust and NumPy engines. |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to change the code: setup, checks, branches, source layout. |
| [CHANGELOG.md](CHANGELOG.md) | What changed. |

## Limitations

- **Single-phase flow only.** States on the saturation line are moved to the nearest single-phase state and counted in `FluidProperties.saturation_hits`. With sCO₂, keep the inlet pressure above about 80 bar.
- **Quasi-steady momentum:** no pressure-wave transients, and the mass flow is constant along each branch within a step. Both are appropriate for time steps of minutes and longer.
- **No junction (minor) losses.**
- **Rock** is homogeneous and conduction-only, as SBT assumes: no groundwater flow, no layering.
- **One working fluid per run**, from the start.
- **Casing, cement and insulation** each store heat in one lumped node, with no radial profile inside a layer.

Planned improvements are listed in [docs/METHODOLOGY.md §10](docs/METHODOLOGY.md#10-planned-improvements-and-open-questions).

## Contributing

Setup, checks, naming rules, the source layout and how to open a pull request are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

CLG-SAM is licensed under the [Apache License, Version 2.0](LICENSE). The licence covers the Python package, the Rust engine, the tests, the validation scripts and the documentation. See [NOTICE](NOTICE).

Third-party material used during development, such as published papers and other open-source models, is not part of this repository and remains under its owners' terms.

The method builds on Beckers, Koch & Tester (2015), *Slender-body theory for transient heat conduction*, Proc. R. Soc. A 471: 20150494. All references are in [docs/METHODOLOGY.md §11](docs/METHODOLOGY.md#11-references).
