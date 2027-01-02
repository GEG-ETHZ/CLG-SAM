# Input files

Describe a case in one input file. The input file covers every option the simulator supports, so no Python is required.

```bash
uv run clg-sam init my_case.yaml --type u-loop     # annotated template (or --type coaxial)
```

```bash
uv run clg-sam check my_case.yaml                  # validate and print a summary; does not run
```

```bash
uv run clg-sam run my_case.yaml                    # simulate, write output/my_case/my_case.h5
```

The templates are the primary reference. Every key in them is explained in place: its unit, default, method, governing equation and literature reference. They are packaged in `src/clg_sam/io/templates/` (`u_loop.yaml`, `coaxial.yaml`). The tables below summarise them.

## Official formats

| use | format | why |
|---|---|---|
| **files written and read by people** (cases, templates, examples) | **YAML** (`.yaml`, `.yml`), the official input format | it allows comments, so the templates document every value in place; nesting by indentation keeps cases short and readable |
| **machine-to-machine exchange** (TANGO, scripts that generate cases) | **JSON** (`.json`), or a Python `dict` passed straight to `load_case` | every language and platform supports it, and it is easy to generate and parse programmatically |

TOML (`.toml`) with the same keys is also accepted, so older case files keep working. All formats use exactly the same keys and validation.

**YAML rules used by CLG-SAM.** Values are read the YAML 1.2 way: `1e-6` is a number (plain YAML 1.1 readers such as PyYAML's default treat it as text), and only `true`/`false` are booleans (`yes`, `no`, `on`, `off` stay text). Nesting is given by indentation with spaces (2 per level); a list of blocks, such as `periods` or `laterals`, has one `- ` entry per block. Every value is then checked by the validator, so a wrong type is reported, never silently accepted.

## Format rules

- **Units:** every key carries its unit in its name: `_m`, `_bar`, `_C`, `_days`, `_kg_s`, `_W_mK`. Coordinates are in metres, with z up and the ground surface at z = 0.
- **Required and optional:** keys marked `[required]` in the template must be present. Everything else is optional; the template shows the default.
- **Validation:** problems are collected and reported together, for example `unknown key 'rock.conductivty_W_mK' (did you mean 'conductivity_W_mK'?)`.
- **Relative paths** (output directory, trajectory CSV files) are resolved from the input file's folder.
- **Output:** one master file `<folder>/<folder>.h5`, by default in `output/<input file name>/` next to the input file (`directory: "output/{file}"`; `my_case.yaml` → `output/my_case/my_case.h5`), and the key results in `results_table.csv` next to it. `{name}` (simulation.name) can be used instead. See [POSTPROCESSING.md](POSTPROCESSING.md#4-the-master-output-file).

## Sections

| block | contents | required |
|---|---|---|
| `simulation` | `name`, `description`, `time_step_hours`, `time_step_growth` and `max_time_step_hours` (variable time steps), `engines` (`["Rust"]`, or `["Rust", "NumPy"]` to compare with the reference), `primary_engine` | no (defaults: 1 h, Rust) |
| `rock` | `conductivity_W_mK`, `density_kg_m3`, `heat_capacity_J_kgK`, `surface_temperature_C`, `geothermal_gradient_K_km` | no (defaults shown in the template) |
| `well` | `type`: `"u-loop"` or `"coaxial"`, plus the geometry (see below) | **yes** |
| `periods` | a list, one `- ` entry per operating period: `name`, `duration_days` (or `duration_hours`), `fluid`, `mass_flow_kg_s`, `inlet_temperature_C`, `inlet_pressure_bar` | **yes** (≥ 1), or `operation_file` |
| `operation_file` | instead of `periods`: a CSV file with one row per period and the same columns (header row; `#` lines are comments), for long or price-driven schedules | no |
| `fluid_properties` | CoolProp `backend`: `"BICUBIC&HEOS"` (default), `"HEOS"`, `"TTSE&HEOS"` | no |
| `solver` | `friction_model`, `heat_transfer_model` (`gnielinski`, `dittus-boelter`, `jackson`), `exchange_weight`, `fluid_heat_storage`, `max_iterations`, tolerances, relaxation factors | no |
| `rock_model` | SBT options: `self_response` (`cylinder`, `line`), `ground_surface` (`isothermal`, `insulated`, `none`), `interaction_cutoff`, `gauss_points`, `max_panels`, `point_source_ratio`, `time_points_per_decade`, `merge_pulses`, `merge_ratio` | no |
| `output` | `directory`, `formats` (optional extra exports: `csv`, `json`, `yaml`, `paraview`), `figures` (`"none"`, `"key"`, `"all"` or a list of names, see [POSTPROCESSING.md](POSTPROCESSING.md#5-everything-at-once); `"sections"` in a list, and `"all"`, draw every section plane, `"key"` one cross-section; figures can also be drawn later with `clg-sam plot <case>.h5`), `figure_format`, `report`, `html_viewer`, `times` (when the profile and section figures are drawn: `"auto"` = 1 day, 1 month, 6 months, 1 year, 10 years and the end of the run; `"period_ends"`, `"end"`, a list such as `[5, "6 months", "2 years"]` (numbers are days), or a `.csv` file with one time per row), `results_table` (rows of `results_table.csv`: an interval, `"1 month"` (default), `"1 year"` or a number of days; a list of times or a `.csv` file as for `times`; or `"none"`; see [POSTPROCESSING.md](POSTPROCESSING.md#the-results-table)); `sections` (`auto`, `resolution`, `custom` list); `runtime` (`kernel_benchmark`, `repeats`, `field_points`) | no |

### Well geometry

| | U-loop (`type: "u-loop"`) | coaxial (`type: "coaxial"`) |
|---|---|---|
| paths | `injector`, `producer` (top → bottom), and `laterals` (a list, any number, from the injector toe to the producer toe) | `trajectory` |
| radial build-up | `vertical_section` and `lateral_section`, and optionally `producer_section` (the producer's own build-up, e.g. insulated tubing; default: `vertical_section`; `depth_range_m: [top, bottom]` limits it to a depth interval): `inner_radius_m`, `roughness_m`, `layers` list (`name`, `thickness_m`, `conductivity_W_mK`, optional `density_kg_m3` + `heat_capacity_J_kgK` for heat storage) | `annulus_outer_radius_m`, `tube_inner_radius_m`, `roughness_m`, `tube_layers` and `outer_layers` lists (same layer keys) |
| flow | `balance_laterals` (equal lateral outlet pressures), `flow_share` per lateral | `flow`: `"CXA"` (down the annulus) or `"CXC"` (down the tube) |
| discretisation | `max_segment_length_m`; `junction_segment_length_m` (default 2 m): length of the cells next to the two toes, where the wells meet, doubling from there up to the normal length (see [METHODOLOGY.md](METHODOLOGY.md#2-geometry-and-discretisation)); the value of `max_segment_length_m` gives equal cells everywhere | `max_segment_length_m` |

A **trajectory** is given by `kind`:
- `"vertical"`: `depth_m`, and optionally `x_m`, `y_m`, `top_m`.
- `"points"`: `points_m: [[x, y, z], ...]`.
- `"survey"`: `measured_depth_m`, `inclination_deg`, `azimuth_deg`, and optionally `start_m`. It is converted with the minimum-curvature method.
- `"csv"`: `file`, with columns `x_m,y_m,z_m` (or `true_vertical_depth_m`) or `measured_depth_m,inclination_deg,azimuth_deg`, the same names as the input keys.
- `"fan"` (laterals only): `offset_m`, `taper`, `n_segments`.

### Fluids

`fluid` takes one of:
- the name of any pure CoolProp fluid (tested: `"Water"`, `"CO2"`);
- a constant-property table `{density_kg_m3: ..., heat_capacity_J_kgK: ..., viscosity_Pa_s: ..., conductivity_W_mK: ...}`, intended for verification.

Choose `inlet_pressure_bar` so that the fluid stays liquid or supercritical everywhere (CO2: above about 80 bar): the model is single-phase, and a run warns if the fluid boils or condenses in the wells.

`mass_flow_kg_s: 0` is a shut-in. Operation can also be decided while the run goes, one period at a time from Python (`Simulator.advance`, see [METHODOLOGY.md](METHODOLOGY.md#72-operating-schedules)).

All periods must use the same fluid (one working fluid per run); to compare water and CO2, run the case once per fluid.

## Physics covered by the input file

The methods are explained in detail in [METHODOLOGY.md](METHODOLOGY.md).

| component | method | reference |
|---|---|---|
| rock heat conduction | Slender-Body Theory: cylinder (or line) source plus finite-length correction (self), finite-line-source integrals (neighbours), time superposition of pulses | Beckers, Koch & Tester (2015), *Proc. R. Soc. A* 471:20150494 |
| time stepping | uniform, or growing at the start of every period; step responses interpolated from a log-time table | – |
| pulse merging | optional load aggregation of old pulses (energy conserving) | Bernier et al. (2004); Claesson & Javed (2012) |
| ground surface | image sources: isothermal or insulated surface, or infinite medium | Cimmino & Bernier (2014), *IJHMT* 70:641 |
| fluid energy | transient, total-energy form in enthalpy, with CoolProp (p, h) properties | – |
| momentum | quasi-steady: gravity, friction and acceleration | – |
| friction | Churchill (1977), Colebrook–White, Haaland (1983); exact laminar annulus factor | Shah & London (1978) |
| convection | Gnielinski (1976); VDI Heat Atlas G2 annulus correlations; Dittus–Boelter (optional) | VDI (2010) |
| radial resistance | film resistances plus conduction through each layer `ln(r_o/r_i)/(2πk)` | – |
| layer heat storage | lumped solid node per rock element (and per coaxial tube wall), when layers have a density and heat capacity | – |
| supercritical heat transfer | Jackson (2002) property-corrected correlation (`heat_transfer_model: jackson`) | Jackson (2002) |
| multilateral flow | Newton balancing of the lateral pressure drops, enthalpy mixing at the toe | – |
| shut-in / soak | stagnant columns modelled as well-mixed cells | – |
| trajectories | minimum-curvature survey conversion | – |

## Configuring a case from Python (and from TANGO)

An input file and a Python dictionary with the same keys and units are interchangeable. Read the file, change values in code, then load the dictionary:

```python
from clg_sam import Simulator
from clg_sam.io import load_case, read_input

d = read_input("base_case.yaml")                 # plain dict
d["periods"][0]["mass_flow_kg_s"] = 30.0          # modify in code
case = load_case(d, file="base_case.yaml")       # validated Case; paths and output folder follow the file
result = Simulator(case.config).run()            # case.config is a plain SimulationConfig
result.outlet_temperature                        # NumPy arrays
```

`case.output.directory` is the output folder: `output/base_case/` next to the file.
