# CLG-SAM

[![CI](https://github.com/GEG-ETHZ/CLG-SAM/actions/workflows/ci.yml/badge.svg)](https://github.com/GEG-ETHZ/CLG-SAM/actions/workflows/ci.yml)
[![Wheels](https://github.com/GEG-ETHZ/CLG-SAM/actions/workflows/wheels.yml/badge.svg)](https://github.com/GEG-ETHZ/CLG-SAM/actions/workflows/wheels.yml)
[![PyPI](https://img.shields.io/pypi/v/clg-sam.svg)](https://pypi.org/project/clg-sam/)
[![Python](https://img.shields.io/pypi/pyversions/clg-sam.svg)](https://pypi.org/project/clg-sam/)
[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache%202.0-blue.svg)](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/LICENSE)

**Closed Loop Geothermal – Semi Analytical Model.** CLG-SAM simulates closed-loop geothermal wells (Advanced Geothermal Systems, AGS) over months to decades: heat production and seasonal thermal storage, with water or supercritical CO₂. It models the wellbore as a 1D transient hydraulic–thermal network and couples it to a semi-analytical **Slender-Body-Theory (SBT)** rock model. A ten-year case runs in seconds.

CLG-SAM is developed within Geothermal Energy and Geofluids (GEG), ETH Zurich.

![A U-loop with four laterals at 4 km depth: plan view, side view over the undisturbed rock temperature, and the build-up of the vertical wells and the laterals seen from above](https://raw.githubusercontent.com/GEG-ETHZ/CLG-SAM/main/docs/images/uloop_scheme.png)

<p align="center"><img src="https://raw.githubusercontent.com/GEG-ETHZ/CLG-SAM/main/docs/images/uloop_viewer_3d.png" alt="The same U-loop in the interactive 3D viewer, coloured by fluid temperature" width="320"></p>

*One of the example cases: a U-loop with four laterals at 4 km depth (`examples/uloop_circulation_10yr.yaml`), drawn by CLG-SAM. Top: plan and side views with the cross-sections of the wells. Bottom: the fluid temperature along the loop in the interactive 3D viewer (dark: cold, bright: hot).*

> **Status:** early release (0.x). Input keys, result fields and output files can still change between versions; [CHANGELOG.md](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/CHANGELOG.md) lists every change.

## Features

- **Two well types:** coaxial (pipe-in-pipe, injection down the annulus or down the tube) and multilateral U-loops (injector → N laterals → producer), along arbitrary 3D trajectories.
- **Operation:** any schedule of injection flow, temperature, pressure and shut-in, from a list of periods, a CSV file, or step by step from Python.
- **Fluids:** water and sCO₂ with CoolProp properties, or constant properties.
- **Wellbore:** pressure and enthalpy along the loop; friction, heat transfer and heat stored in casing, cement and insulation.
- **Rock:** SBT model with thermal interference between laterals, ground-surface effect, and the rock temperature anywhere around the wells.
- **Fast:** the rock model and the linear solves run in a Rust engine. A NumPy implementation of the same algorithm is the reference, and the two agree to round-off.
- **Validated** against NREL's SBT code.
- **Outputs:** one HDF5 results file and a CSV table of the key results per run, figures, a Markdown report, ParaView files and an HTML viewer.

## Install

```bash
pip install clg-sam
```

This installs CLG-SAM with its compiled Rust engine on Windows, macOS (Apple silicon and Intel) and Linux (x86_64 and ARM), for Python 3.10 or later; no Rust toolchain is needed. In a project managed with [uv](https://docs.astral.sh/uv/): `uv add clg-sam`, then run the commands below as `uv run clg-sam ...`. For the command line only: `uv tool install clg-sam`.

To change the code, clone the repository instead: [CONTRIBUTING.md](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/CONTRIBUTING.md) explains the setup.

## Quick start

1. Create an annotated input file (`--type u-loop` or `--type coaxial`):
   ```bash
   clg-sam init my_case.yaml --type u-loop
   ```
2. Edit it: geometry, rock, operating periods, engines and outputs. Every option is explained inside the file.
3. Check it. This reports every problem with a suggestion:
   ```bash
   clg-sam check my_case.yaml
   ```
4. Run it. The results go to `output/my_case/` next to the input file: everything in `my_case.h5`, the key results in `results_table.csv`:
   ```bash
   clg-sam run my_case.yaml
   ```
5. Draw every figure from the saved results, without running again (`--key` for the short set of key figures):
   ```bash
   clg-sam plot output/my_case/my_case.h5
   ```

Input files are YAML for people and JSON (or a Python `dict` with the same keys) for exchange with other tools, such as TANGO, the techno-economic simulator of ETH Zurich. TOML is also accepted. Every key is described in [docs/INPUT_FILE.md](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/docs/INPUT_FILE.md).

## Example cases

[examples/](https://github.com/GEG-ETHZ/CLG-SAM/tree/main/examples) contains five ready-to-run cases:

| case | well | operation |
|---|---|---|
| [uloop_circulation_10yr](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/examples/uloop_circulation_10yr.yaml) | U-loop: injector and producer 4 km deep and 1.5 km apart, 4 laterals 100 m apart | water circulation for 10 years, 30 °C injection, 50 t/h |
| [uloop_seasonal_storage](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/examples/uloop_seasonal_storage.yaml) | same, but 2 km deep | 3 annual cycles: 3 months hot injection (130 °C), 3 months soak, 3 months production (30 °C injection), 3 months wait |
| [coaxial_cxa_circulation_10yr](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/examples/coaxial_cxa_circulation_10yr.yaml) | coaxial: ~2 km TVD + 1.5 km horizontal, insulated tube, cased and cemented | CXA (injection down the annulus, production up the tube), 10 years |
| [coaxial_cxc_circulation_10yr](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/examples/coaxial_cxc_circulation_10yr.yaml) | same | CXC (injection down the tube, production up the annulus), 10 years |
| [coaxial_seasonal_storage](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/examples/coaxial_seasonal_storage.yaml) | same, CXA | the seasonal cycle above, from the operation file [seasonal_storage.csv](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/examples/seasonal_storage.csv) |

One case runs with the installed package: download its YAML file (and, for `coaxial_seasonal_storage`, the CSV file next to it) and run `clg-sam run <file>`. To run all five with the comparison figures, clone the repository ([CONTRIBUTING.md](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/CONTRIBUTING.md)) and run:

```bash
uv run just examples
```

This takes about 30 s. A case runs again only when its input file changed; otherwise its saved results are loaded. Each case writes `examples/output/<case>/` with the results file, figures, ParaView files and `viewer.html`. Comparison figures (CXA vs CXC, U-loop vs coaxial storage) go to `examples/output/comparisons/`.

| case | result |
|---|---|
| U-loop circulation | outlet 73.4 °C after 10 years; 236.5 GWh extracted; fluid travel time 10.3 h |
| U-loop seasonal storage | 4.6 GWh stored and 3.3 GWh recovered per cycle (72 %) |
| coaxial CXA / CXC circulation | outlet 36.9 / 36.5 °C after 10 years; 37.0 / 34.2 GWh extracted |
| coaxial seasonal storage | 2.2 GWh stored and 1.5 GWh recovered per cycle (67 %) |

The coaxial wells lose heat between the annulus and the tube, which flow in opposite directions; [docs/METHODOLOGY.md §4.9](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/docs/METHODOLOGY.md#49-coaxial-wells-how-injection-and-production-share-one-borehole) explains this.

## Use from Python

```python
from clg_sam import load_case, viz

case = load_case("my_case.yaml")
results = viz.run_backends(case.config, backends=case.engines)  # {engine name: result}

viz.plot_wellhead(results, "wellhead.png")       # one line per figure
viz.plot_profiles(results, "profiles.png")
```

A case can also be built directly in Python (`SimulationConfig`, `OperatingPeriod`, `Simulator`), and a run can be driven step by step, e.g. from market prices. See [docs/METHODOLOGY.md §7](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/docs/METHODOLOGY.md#7-running-simulations) and the catalogue of figures in [docs/POSTPROCESSING.md](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/docs/POSTPROCESSING.md).

## Outputs

Every run writes one results file, `output/<case>/<case>.h5` (HDF5). It holds the input, the geometry, every engine's time series and fields, the rock-temperature sections, the energy balance and the timings. Every dataset carries its units and a description.

```python
from clg_sam.io import read_results, load_results

d = read_results("output/my_case/my_case.h5")         # nested dicts of NumPy arrays
results = load_results("output/my_case/my_case.h5")   # the same results as after a run, ready to plot
```

It also writes `results_table.csv`, the key results every month: temperature, pressure and enthalpy at the wellheads, at the bottom hole and along the laterals, and the thermal power. `results_table` under `output` sets another interval (`"1 year"`) or a list of times.

Optional extras, selected under `output` in the input file:
- figures;
- CSV, JSON or YAML exports;
- ParaView files;
- a Markdown report;
- an interactive `viewer.html`.

See [docs/POSTPROCESSING.md](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/docs/POSTPROCESSING.md).

## Validation and performance

On NREL SBT's own examples with matching closures, the outlet temperature after 30 days differs from NREL's by 0.15 °C (coaxial) and 0.6 °C (U-loop). A coupled run of 624 half-hour steps takes about 1 s. Details, and how to reproduce them with `uv run just validate` and `uv run just benchmark`, are in [docs/VALIDATION_AND_BENCHMARK.md](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/docs/VALIDATION_AND_BENCHMARK.md).

## Documentation

| document | answers |
|---|---|
| [docs/METHODOLOGY.md](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/docs/METHODOLOGY.md) | What is modelled and how: equations, methods, numerical choices, references. Also the user guide. |
| [docs/INPUT_FILE.md](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/docs/INPUT_FILE.md) | What every input key means. |
| [docs/POSTPROCESSING.md](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/docs/POSTPROCESSING.md) | Which figures and output files exist and how to make them. |
| [docs/VALIDATION_AND_BENCHMARK.md](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/docs/VALIDATION_AND_BENCHMARK.md) | How the results compare with NREL SBT and how fast the engines are. |
| [docs/ENGINE_SPEC.md](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/docs/ENGINE_SPEC.md) | The exact algorithm of the Rust and NumPy engines. |
| [CONTRIBUTING.md](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/CONTRIBUTING.md) | How to change the code: setup, checks, branches, source layout. |
| [CHANGELOG.md](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/CHANGELOG.md) | What changed. |

## Limitations

- **Single-phase flow only.** A run warns if the fluid boils or condenses in the wells: friction and heat transfer are then not reliable. With sCO₂, keep the inlet pressure above about 80 bar.
- **Quasi-steady momentum:** no pressure-wave transients, and the mass flow is constant along each branch within a step. Both are appropriate for time steps of minutes and longer.
- **No junction (minor) losses.**
- **Rock** is homogeneous and conduction-only, as SBT assumes: no groundwater flow, no layering.
- **One working fluid per run**, from the start.
- **Casing, cement and insulation** each store heat in one lumped node, with no radial profile inside a layer.

Planned improvements are listed in [docs/METHODOLOGY.md §10](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/docs/METHODOLOGY.md#10-planned-improvements).

## Contributing

Setup, checks, naming rules, the source layout and how to open a pull request are in [CONTRIBUTING.md](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/CONTRIBUTING.md).

## Citing CLG-SAM

If you use CLG-SAM in your work, please cite it. The details are in [CITATION.cff](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/CITATION.cff); on GitHub, *Cite this repository* on the repository page gives them in APA and BibTeX.

## Questions and bug reports

Please open an issue on [GitHub](https://github.com/GEG-ETHZ/CLG-SAM/issues).

## Licence

CLG-SAM is licensed under the [Apache License, Version 2.0](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/LICENSE). The licence covers the Python package, the Rust engine, the tests, the validation scripts and the documentation. See [NOTICE](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/NOTICE). The wheels also contain open-source Rust libraries; their licences are in [THIRD_PARTY_LICENSES](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/THIRD_PARTY_LICENSES).

Third-party material used during development, such as published papers and other open-source models, is not part of this repository and remains under its owners' terms.

The method builds on Beckers, Koch & Tester (2015), *Slender-body theory for transient heat conduction*, Proc. R. Soc. A 471: 20150494. All references are in [docs/METHODOLOGY.md §11](https://github.com/GEG-ETHZ/CLG-SAM/blob/main/docs/METHODOLOGY.md#11-references).
