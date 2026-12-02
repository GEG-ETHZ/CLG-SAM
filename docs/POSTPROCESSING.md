# Post-processing: what each line of code produces

Every figure comes from its own function in `clg_sam.viz`, so you call only the ones you need. All of them follow the same rules:

```python
fig = plot_something(results, "file.png", **options)
```

- **`results`** is either one `SimulationResult` or the `{engine: result}` dictionary returned by `run_backends`.
  - Figures that **compare engines** overlay every engine in the dictionary: `plot_wellhead`, `plot_engine_agreement`, `plot_runtime`.
  - All other figures draw a single result. Pick it with `engine="NumPy"`; the default is Rust if present, otherwise the first entry.
- **`"file.png"`** is optional. When given, the figure is saved there, and the extension sets the format (`.png`, `.pdf`, `.svg`). The `matplotlib.figure.Figure` is always returned, so you can also call `plt.show()` or keep editing it.

## 1. Run the simulation once, or load saved results

```python
from clg_sam.io import load_results
results = load_results("output/my_case/my_case.h5")   # a saved run: no simulation, < 1 s
```

`load_results` rebuilds exactly the `{engine: result}` dictionary of the run from its master file (§4): the stored configuration rebuilds the well network, and the stored heat-flux history restores the rock model, so every figure below, including new section planes and times, is identical to one drawn right after the run. To run instead:

```python
from clg_sam import load_case, Simulator
from clg_sam.viz import run_backends

case = load_case("my_case.yaml")              # or build a SimulationConfig in Python
results = run_backends(case.config)           # {"Rust": ..., "NumPy": ...}
# results = run_backends(case.config, backends=("Rust",))    # a single engine
# result  = Simulator(case.config).run()                     # without the engine comparison
```

## 2. One line per figure

```python
from clg_sam import viz
```

| what you want to see | line of code | options |
|---|---|---|
| Plan and side view of the AGS (branch names, flow direction, inlet/outlet) | `viz.plot_schematic(results, "schematic.png")` | `engine` |
| Radial build-up sketch (tubing, insulation, annulus, casing, cement, rock) | `viz.plot_wellbore_build(results, "build.png")` | `engine` |
| 3D well paths coloured by **fluid** temperature | `viz.plot_3d(results, "3d.png")` | `quantity="wall"` for rock-wall temperature; `step=` (default: end); `engine` |
| Wellhead conditions: inlet/outlet temperature and pressure, thermal power, thermosiphon Δp, cumulative energy, lateral flow split, iterations | `viz.plot_wellhead(results, "wellhead.png")` | all engines overlaid |
| Energy stored and extracted per period, and the recovery ratio | `viz.plot_energy(results, "energy.png")` | `engine` |
| **Well profiles**: P and T of the injector and producer versus depth, and along every lateral (with its flow share); coaxial: both channels versus measured depth | `viz.plot_well_profiles(results, "well_profiles.png")` | `steps=` (default: end of every period, or four log-spaced times for one period); `engine` |
| Profiles along the hole: fluid T, rock-wall T, geotherm, heat flux, pressure | `viz.plot_profiles(results, "profiles.png")` | `steps=[24, 240]` (default: end of every period); `engine` |
| Space–time maps of fluid T, rock-wall ΔT and heat flux | `viz.plot_space_time(results, "space_time.png")` | `engine` |
| Rock-temperature disturbance on a section plane | `viz.plot_section(results, section, "section.png")` | `steps=`, `fields=`, `engine` (see §3) |
| **Engine agreement**: Rust vs NumPy-reference differences | `viz.plot_engine_agreement(results, "agreement.png")` | `reference="NumPy"` |
| **Engine run time**: Rust vs NumPy reference | `viz.plot_runtime(results, "runtime.png", kernels=viz.benchmark_engines(results))` | see below |
| **Comparison with NREL SBT** (or any reference): production temperature, CLG-SAM as a line, the reference as markers, and their difference | `viz.plot_reference_comparison(results, ref, "nrel.png")` | `ref = {"time_s", "outlet_temperature_C"}`, e.g. from `nrel_reference` (below); `label` |

### Comparison with NREL SBT on your own case

`validation/compare_with_nrel_sbt.py` runs NREL's SBT v1 on a CLG-SAM case: geometry, rock, flow, injection temperature and lateral split are translated; the fluid gets constant properties averaged over the CLG-SAM solution, and the wells are open holes (SBT v1 assumptions). It needs one constant operating point and NREL's `SBT.py` (not distributed, see the README).

```bash
uv run python validation/compare_with_nrel_sbt.py --case my_case.yaml --plot nrel.png
```

From Python, `nrel_reference(result)` returns the reference time series for `viz.plot_reference_comparison`.

### Run-time comparison

```python
kernels = viz.benchmark_engines(results, repeats=3, field_points=400)   # {engine: {task: seconds}}
viz.plot_runtime(results, "runtime.png", kernels=kernels)
```

- **Left panel:** the full coupled simulation of each engine, split by component: engine response tables, engine history convolution, CoolProp, sparse solves, and the rest of the Python code.
- **Right panel:** only when `kernels` is passed. It shows the isolated engine kernels re-timed on this case's geometry and heat history, so every engine does identical work:
  - building the response tables;
  - the history convolution at every step;
  - the 3D rock field at `field_points` points.

  Labels give the speed-up relative to NumPy.

Leave out `kernels=` to plot only the left panel.

## 3. Rock-temperature sections

```python
secs = viz.default_sections(results["Rust"])            # planes around every well
for s in secs:
    print(s.name, "-", s.title)

viz.plot_section(results, secs[0], "plan.png")          # one figure per section

# your own planes (coordinates in m, z up, surface at z = 0)
plan  = viz.plan_section(results["Rust"], z=-2500, xy_bounds=((-50, 1550), (-80, 80)), name="deep_plan")
vert  = viz.vertical_section(results["Rust"], (0, 0, 0), (1500, 0, 0), z_range=(-2700, 0), name="inj_to_prod")
cross = viz.cross_section(results["Rust"], element=40, half_width=10.0)   # perpendicular to rock element 40
viz.plot_section(results, cross, "cross.png", steps=viz.section_steps(results, [5.0, 21.0]))  # times in days
```

`viz.section_fields(results, section, steps)` returns the temperature arrays (NaN inside boreholes) if you want to plot them yourself. The automatic planes scale with the diffusion length 2√(αt), so the halo stays resolved after days as well as after decades.

## 4. The master output file

Every run writes **one HDF5 file** with everything in it: `output/<case>/<case>.h5`. From Python:

```python
from clg_sam.io import write_outputs
write_outputs(results, "output/my_case")            # -> output/my_case/my_case.h5
```

| group | contents |
|---|---|
| `/` (attributes) | version, creation time, case name and description, input file, engines, primary engine |
| `/input` | the input file as written (`text`, `format`) and as a dictionary (`case_json`), so the run can be repeated |
| `/network/nodes`, `/cells`, `/rock_elements`, `/branches` | geometry and topology: coordinates, along-hole position, cell areas and diameters, rock elements, undisturbed geotherm |
| `/<engine>/time` | `time_s`, `time_days`, `period` (+ attributes `period_names`, `period_fluids`) |
| `/<engine>/wellhead` | `inlet_temperature_C`, `outlet_temperature_C`, `inlet_pressure_bar`, `outlet_pressure_bar`, `mass_flow_kg_s`, `rock_heat_flow_W`, `fluid_heat_flow_W`, `fluid_storage_heat_flow_W`, `cumulative_rock_heat_MWh`, `travel_time_h` (+ `_min_h`, `_max_h`), `flow_fraction` |
| `/<engine>/fields` | `fluid_temperature_C`, `fluid_pressure_bar` [steps × nodes]; `rock_wall_temperature_C`, `rock_heat_flux_W_m` [steps × elements] |
| `/<engine>/solver` | `iterations`, `converged` per step |
| `/<engine>/summary` (attributes) | energy balance, final state, convergence, timings, all options |
| `/sections/<name>` | `points_m`, `s_u_m`, `s_v_m`, `steps`, `time_days`, `temperature_C` and `temperature_difference_K` [times × nv × nu] |
| `/comparison` (attributes) | engine agreement and kernel timings |

Every dataset has `units` and `description` attributes. Read it back:

```python
from clg_sam.io import read_results
d = read_results("output/my_case/my_case.h5")      # nested dicts of NumPy arrays; attributes in d[...]["attrs"]
d["Rust"]["wellhead"]["outlet_temperature_C"]
d["Rust"]["summary"]["attrs"]["energy_balance"]
```

or with h5py directly (`h5py.File(path)["Rust/wellhead/outlet_temperature_C"][:]`), HDFView, MATLAB `h5read` or ParaView.

### Optional plain-text exports

For tools that cannot read HDF5, or for ParaView, add `formats: [csv, json, yaml, paraview]` under `output` (or `write_outputs(..., formats=("csv",))`). They go to `data/` next to the master file:

| format | files |
|---|---|
| `csv` | `data/<engine>/wellhead.csv`, `network_nodes.csv`, `network_cells.csv`, `rock_elements.csv`, `fluid_temperature.csv`, `fluid_pressure.csv`, `rock_wall_temperature.csv`, `rock_heat_flux.csv`, `data/sections/<name>.csv` |
| `json` | `data/<engine>/summary.json`, `data/scene.json`, `comparison.json` |
| `yaml` | `data/<engine>/summary.yaml` |
| `paraview` | `paraview/wells.pvd` + `wells_NNNN.vtp` (well paths as lines; point data: fluid temperature, pressure, undisturbed temperature, `radius_m`; cell data: branch, flow fraction, rock-wall temperature, heat flux; up to 200 times) and `paraview/section_<name>.pvd` + `.vts` (rock `temperature_C` and `temperature_difference_K` on every section plane). Time is in days. From Python with saved results: `export_paraview(load_results(h5)["Rust"], "output/my_case")` |

### Interactive viewer (one standalone HTML file)

```python
viz.write_viewer(results, "viewer.html", figures="output/my_case/figures")   # a folder, or a list of image files
```

Open `viewer.html` in any web browser: double-click it in Finder, or right-click → Open With → Safari or Chrome. The **View** menu at the top switches between:

- **the interactive 3D view**: rotate and zoom the loop, drag the time slider, and colour by fluid temperature, rock-wall temperature or heat flux. The wellhead time series below it shows a marker at the current time;
- **every figure** passed in `figures`. They are embedded in the file, so they work offline and the HTML can be shared or archived on its own. Use ◀ ▶ or the arrow keys to step through them.

The 3D view loads plotly.js from the internet; the embedded figures do not need internet. The viewer is an optional extra and nothing depends on it. When you run a case with `html_viewer: true` under `output`, `viewer.html` is written automatically with all the figures of that run.

## 5. Everything at once

```bash
uv run clg-sam plot output/my_case/my_case.h5          # key figures from the saved file
uv run clg-sam plot output/my_case/my_case.h5 --all    # every figure
```

The **key figures** are the wellhead conditions, energy per period, the well P and T profiles, the along-hole profiles, and one rock-temperature cross-section. In Python:

```python
viz.full_report(results, "output/my_case")                 # figures="key" (default) or "all"
```

This writes the master file `my_case.h5`, `figures/` and `report.md` (pass `write_data=False` to only draw, e.g. for loaded results). Open `report.md` in VS Code and press Cmd + Shift + V to view it. The command line does the same, with the choices taken from the input file (by default only the master file):

```bash
uv run clg-sam run my_case.yaml
```

## 6. Raw result arrays (for your own plots)

| attribute | shape | meaning |
|---|---|---|
| `time` | [steps] | end of each step [s] |
| `period` | [steps] | period index; names in `period_names` |
| `inlet_temperature`, `outlet_temperature` | [steps] | wellhead inlet/outlet temperature [°C] |
| `inlet_pressure`, `outlet_pressure` | [steps] | wellhead pressures [Pa] |
| `mass_flow` | [steps] | loop mass flow [kg/s] |
| `rock_heat_flow` | [steps] | heat from the rock into the fluid [W] (negative while charging) |
| `fluid_heat_flow` | [steps] | ṁ·(h_out − h_in) [W] |
| `fluid_storage_heat_flow` | [steps] | rate of change of the fluid energy stored in the wells [W] |
| `travel_time`, `travel_time_min`, `travel_time_max` | [steps] | fluid travel time from the injector to the producer wellhead [s]: mean over the flow, fastest and slowest flow path (NaN while shut in) |
| `node_temperature`, `node_pressure` | [steps × nodes] | fluid temperature [°C] and pressure [Pa] at every node |
| `rock_wall_temperature`, `rock_heat_flux` | [steps × elements] | rock-wall temperature [°C] and heat flux [W/m] per rock element |
| `branch_fractions` | [steps × branches] | flow fraction of every branch |
| `iterations`, `converged` | [steps] | non-linear iterations and convergence flag |
| `network` | – | geometry: `node_xyz`, `cell_upstream_node`, `cell_downstream_node`, `branches`, `rock_segments` |
| `rock_temperature(points, step)` | – | rock temperature [°C] at any [M × 3] points |
| `energy_balance()` | – | energies [J] (`rock_heat_J`, `fluid_heat_J`, `fluid_storage_heat_J`, `rock_heat_<period>_J`) and the conservation residual |
