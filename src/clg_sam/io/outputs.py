"""Result files.

Every run writes **one master file**, ``output/<case>/<case>.h5`` (HDF5), holding the
input, geometry, all engines' time series and fields, sections, energy balance,
convergence and timings, each dataset with units and a description
(:func:`export_hdf5`, read back with :func:`read_results`).

Next to it, ``results_table.csv`` lists the key results at chosen times
(``output: results_table``, by default every month; :func:`export_results_table`).

Optional extras (``output: formats: [csv, json, yaml, paraview]``): plain-text files in
``data/`` for tools that cannot read HDF5, and VTK files for ParaView in ``paraview/``
(:func:`export_paraview`):

=============================  ==================================================
``wellhead.csv``               time series at the wellhead and loop level
``network_nodes.csv``          node coordinates and along-hole position
``network_cells.csv``          flow cells (topology, geometry, rock element)
``rock_elements.csv``          SBT rock elements (end points, radius, geotherm)
``fluid_temperature.csv``      [time x node] fluid temperature [degC]
``fluid_pressure.csv``         [time x node] pressure [bar]
``fluid_enthalpy.csv``         [time x node] specific enthalpy [kJ/kg]
``rock_wall_temperature.csv``  [time x element] borehole-wall temperature [degC]
``rock_heat_flux.csv``         [time x element] heat flux rock -> fluid [W/m]
``sections/<name>.csv``        rock temperature on section planes (long format)
``summary.json`` / ``.yaml``   configuration, energy balance, timings, convergence
``scene.json``                 compact geometry + time-series bundle (web viewers)
=============================  ==================================================
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from .. import __version__
from ..geometry import Branch, FlowNetwork, along_hole_coordinate
from .case import DEFAULT_RESULTS_TABLE, TIME_UNITS, parse_time
from .saved import config_to_dict

if TYPE_CHECKING:
    from ..orchestrator import SimulationResult
    from ..viz.sections import Section
    from .case import Case

    # (section, completed-step counts, rock temperature field at each of those steps)
    SectionData: TypeAlias = tuple[Section, Sequence[int], list[NDArray[np.float64]]]

DAY = 86400.0
HORIZONTAL_INCLINATION = 80.0  # [deg] from the vertical; results table: horizontal part of a coaxial well


def _jsonable(o: Any) -> Any:
    """JSON-compatible copy of ``o`` (dataclasses, arrays and NumPy scalars; NaN and inf become None)."""
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return {f.name: _jsonable(getattr(o, f.name)) for f in dataclasses.fields(o)}
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        value = float(o)
        return value if math.isfinite(value) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    return str(o)


def _hours(seconds: NDArray[np.float64] | None) -> np.ndarray:
    return np.full(0, np.nan) if seconds is None else np.asarray(seconds, dtype=float) / 3600.0


def _fluid_name(fluid: object) -> str:
    return fluid if isinstance(fluid, str) else str(getattr(fluid, "fluid", type(fluid).__name__))


def summary(result: SimulationResult) -> dict[str, Any]:
    """Summary of one result: configuration, periods, energy balance, convergence and timings."""
    cfg = result.config
    timings = result.timings
    two_phase_steps, two_phase_branches = result.two_phase()
    periods = [
        {
            "name": period.name,
            "duration_days": period.duration / DAY,
            "fluid": _fluid_name(period.fluid),
            "mass_flow_kg_s": period.mass_flow,
            "inlet_temperature_C": period.inlet_temperature,
            "inlet_pressure_bar": period.inlet_pressure / 1e5,
        }
        for period in cfg.periods
    ]
    well = _jsonable(cfg.well)
    if isinstance(well, dict):
        for key in ("trajectory", "injector", "producer", "laterals"):
            well.pop(key, None)  # geometry is in the network CSV files
    return {
        "clg_sam_version": __version__,
        "backend": result.backend,
        "topology": result.network.topology,
        "network": result.network.summary(),
        "well_type": type(cfg.well).__name__,
        "well_parameters": well,
        "rock": _jsonable(cfg.rock),
        "time_step_s": cfg.time_step,
        "time_step_growth": cfg.time_step_growth,
        "max_time_step_s": cfg.max_time_step,
        "steps": int(result.time.size),
        "periods": periods,
        "kernel_options": _jsonable(cfg.kernel),
        "solver_options": _jsonable(cfg.solver),
        "property_backend": cfg.property_backend,
        "energy_balance": result.energy_balance(),
        "final": {
            "outlet_temperature_C": float(result.outlet_temperature[-1]),
            "outlet_pressure_bar": float(result.outlet_pressure[-1] / 1e5),
            "rock_heat_flow_MW": float(result.rock_heat_flow[-1] / 1e6),
        },
        "convergence": {
            "mean_iterations": float(result.iterations.mean()),
            "max_iterations": int(result.iterations.max()),
            "unconverged_steps": int(np.sum(~result.converged)),
            "two_phase_steps": two_phase_steps,
            "two_phase_branches": two_phase_branches,
        },
        "timings_s": _jsonable(timings),
        "interacting_rock_pairs": int(
            result.rock_model.tables.n_pairs
            if result.rock_model.tables is not None
            else result.rock_model.n_pairs
        ),
    }


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def _matrix_csv(
    path: Path,
    time: NDArray[np.float64],
    matrix: NDArray[np.float64],
    prefix: str,
    fmt: str = "%.6g",
) -> None:
    header = ["time_s", "time_days"] + [f"{prefix}{j}" for j in range(matrix.shape[1])]
    data = np.column_stack([time, time / DAY, matrix])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, data, delimiter=",", header=",".join(header), comments="", fmt=fmt)


def export_csv(result: SimulationResult, outdir: str | Path) -> list[Path]:
    """CSV tables of one simulation (wellhead, network, field matrices) in ``outdir``."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    net = result.network
    segs = net.rock_segments
    written = []
    names = [b.name for b in net.branches]
    cumulative_heat_mwh = np.cumsum(result.rock_heat_flow * result.step_length) / 3.6e9
    travel_time_hours = (
        _hours(result.travel_time) if result.travel_time is not None else np.full(result.time.size, np.nan)
    )
    fluids = [_fluid_name(period.fluid) for period in result.config.periods]
    rows = []
    for k in range(result.time.size):
        period_index = int(result.period[k])
        rows.append(
            [
                f"{result.time[k]:.6g}",
                f"{result.time[k] / DAY:.6g}",
                result.period_names[period_index],
                fluids[period_index],
                result.mass_flow[k],
                result.inlet_temperature[k],
                f"{result.outlet_temperature[k]:.8g}",
                result.inlet_pressure[k] / 1e5,
                f"{result.outlet_pressure[k] / 1e5:.8g}",
                f"{result.rock_heat_flow[k]:.8g}",
                f"{result.fluid_heat_flow[k]:.8g}",
                f"{result.fluid_storage_heat_flow[k]:.6g}",
                f"{cumulative_heat_mwh[k]:.8g}",
                f"{travel_time_hours[k]:.6g}",
                int(result.iterations[k]),
                bool(result.converged[k]),
            ]
            + [f"{fraction:.6g}" for fraction in result.branch_fractions[k]]
        )
    csv_path = out / "wellhead.csv"
    _write_csv(
        csv_path,
        [
            "time_s",
            "time_days",
            "period",
            "fluid",
            "mass_flow_kg_s",
            "inlet_temperature_C",
            "outlet_temperature_C",
            "inlet_pressure_bar",
            "outlet_pressure_bar",
            "rock_heat_flow_W",
            "fluid_heat_flow_W",
            "fluid_storage_heat_flow_W",
            "cumulative_rock_heat_MWh",
            "travel_time_h",
            "iterations",
            "converged",
        ]
        + [f"fraction_{n}" for n in names],
        rows,
    )
    written.append(csv_path)

    along = along_hole_coordinate(net)
    csv_path = out / "network_nodes.csv"
    _write_csv(
        csv_path,
        ["node", "x_m", "y_m", "z_m", "along_hole_m", "role"],
        [
            [
                i,
                *net.node_xyz[i],
                f"{along[i]:.6g}",
                "inlet" if i == net.inlet_node else "outlet" if i == net.outlet_node else "",
            ]
            for i in range(net.n_nodes)
        ],
    )
    written.append(csv_path)
    csv_path = out / "network_cells.csv"
    cell_length = net.cell_length
    _write_csv(
        csv_path,
        [
            "cell",
            "branch",
            "kind",
            "up_node",
            "down_node",
            "length_m",
            "area_m2",
            "hydraulic_diameter_m",
            "rock_element",
        ],
        [
            [
                c,
                names[net.cell_branch[c]],
                "annulus" if net.cell_kind[c] == 1 else "pipe",
                net.cell_upstream_node[c],
                net.cell_downstream_node[c],
                f"{cell_length[c]:.6g}",
                f"{net.cell_area[c]:.6g}",
                f"{net.cell_hydraulic_diameter[c]:.6g}",
                net.cell_rock_element[c],
            ]
            for c in range(net.n_cells)
        ],
    )
    written.append(csv_path)
    geotherm_temperature = result.config.rock.initial_temperature(segs.midpoint[:, 2])
    csv_path = out / "rock_elements.csv"
    _write_csv(
        csv_path,
        [
            "element",
            "ax_m",
            "ay_m",
            "az_m",
            "bx_m",
            "by_m",
            "bz_m",
            "radius_m",
            "length_m",
            "cell",
            "geotherm_temperature_C",
        ],
        [
            [
                e,
                *segs.start[e],
                *segs.end[e],
                segs.radius[e],
                f"{segs.length[e]:.6g}",
                net.rock_element_cell[e],
                f"{geotherm_temperature[e]:.6g}",
            ]
            for e in range(segs.n_segments)
        ],
    )
    written.append(csv_path)
    for fname, matrix, prefix in (
        ("fluid_temperature.csv", result.node_temperature, "node"),
        ("fluid_pressure.csv", result.node_pressure / 1e5, "node"),
        ("fluid_enthalpy.csv", result.node_enthalpy / 1e3, "node"),
        ("rock_wall_temperature.csv", result.rock_wall_temperature, "element"),
        ("rock_heat_flux.csv", result.rock_heat_flux, "element"),
    ):
        csv_path = out / fname
        _matrix_csv(csv_path, result.time, matrix, prefix)
        written.append(csv_path)

    return written


def _table_rows(time: NDArray[np.float64], times: float | str | Sequence[float | str]) -> NDArray[np.int64]:
    """Indices of the time steps written to the results table, in order; the last step is always one.

    ``times``: an interval, or a list of times. Each time is taken at the nearest step; times after
    the end are left out. The work grows with the number of steps, however short the interval.
    """
    midpoints = 0.5 * (time[:-1] + time[1:])
    if isinstance(times, (str, int, float)):
        # step i is nearest to the times between the midpoints around it: does a multiple of the
        # interval lie there?
        interval = parse_time(times)
        multiples = np.floor(np.concatenate([[0.0], midpoints, time[-1:]]) / interval)
        rows = np.flatnonzero(np.diff(multiples) > 0)
    else:
        requested = np.array([parse_time(value) for value in times], dtype=float)
        rows = np.searchsorted(midpoints, requested[requested <= time[-1] * (1 + 1e-9)])
    return np.unique(np.append(rows, time.size - 1))


def _table_points(net: FlowNetwork) -> list[tuple[str, Branch, float]]:
    """``(column prefix, branch, position)`` of the points along the wells in the results table.

    The position is the along-hole coordinate [m]. U-loop: the bottom of the injector, then the
    start, middle and end of every lateral. Coaxial: the bottom of the well and the middle of its
    horizontal part, if it has one, both in the annulus (the channel in contact with the rock).
    """
    along = along_hole_coordinate(net)
    first = next(branch for branch in net.branches if net.cell_rock_element[branch.cells[0]] >= 0)
    ends = [net.cell_upstream_node[first.cells[0]], net.cell_downstream_node[first.cells[-1]]]
    points = [("bottom_hole", first, float(np.max(along[ends])))]  # CXC: the annulus starts at the bottom
    if net.topology.startswith("coaxial"):
        segments = net.rock_segments  # in order of measured depth
        rise = np.abs(segments.end[:, 2] - segments.start[:, 2]) / segments.length
        horizontal = np.flatnonzero(rise <= math.cos(math.radians(HORIZONTAL_INCLINATION)))
        if horizontal.size:
            runs = np.split(horizontal, np.flatnonzero(np.diff(horizontal) > 1) + 1)
            depth = np.concatenate([[0.0], np.cumsum(segments.length)])
            top, bottom = max(
                ((depth[run[0]], depth[run[-1] + 1]) for run in runs), key=lambda r: r[1] - r[0]
            )
            points.append((f"{first.name}_horizontal_middle", first, float(0.5 * (top + bottom))))
        return points
    for branch in net.branches:
        if branch.parallel_group is not None:
            start = float(along[net.cell_upstream_node[branch.cells[0]]])
            end = float(along[net.cell_downstream_node[branch.cells[-1]]])
            for name, position in (("start", start), ("middle", 0.5 * (start + end)), ("end", end)):
                points.append((f"{branch.name}_{name}", branch, position))
    return points


def _interpolation_weights(positions: NDArray[np.float64], position: float) -> NDArray[np.float64]:
    """Weights of the values at ``positions`` that give the value at ``position`` (linear, clamped)."""
    order = np.argsort(positions)
    weights = np.empty(positions.size)
    weights[order] = [np.interp(position, positions[order], unit) for unit in np.eye(positions.size)]
    return weights


def export_results_table(
    result: SimulationResult,
    path: str | Path,
    times: float | str | Sequence[float | str] = DEFAULT_RESULTS_TABLE,
) -> Path:
    """CSV table of the key results, one row per requested time; returns ``path``.

    ``times``: the interval between the rows, as days or with a unit ("1 month", "1 year"), or a list
    of times. A row holds the time step nearest to the requested time; the end of the run is the last
    row. Columns: wellhead, thermal power, bottom hole, and the start, middle and end of every lateral
    (coaxial: the middle of the horizontal part), see docs/POSTPROCESSING.md. The enthalpy columns are
    empty for results loaded from a file of version 0.1.0, which does not hold the enthalpy.
    """
    net = result.network
    rows = _table_rows(result.time, times)
    flowing = result.mass_flow[rows] > 0
    node_enthalpy = result.node_enthalpy[rows]
    columns: dict[str, NDArray[np.float64]] = {
        "mass_flow_kg_s": result.mass_flow[rows],
        # nothing is injected during shut-in: the prescribed inlet temperature is not that of a fluid
        "inlet_temperature_C": np.where(flowing, result.inlet_temperature[rows], np.nan),
        "inlet_pressure_bar": result.inlet_pressure[rows] / 1e5,
        "inlet_enthalpy_kJ_kg": np.where(flowing, node_enthalpy[:, net.inlet_node], np.nan) / 1e3,
        "outlet_temperature_C": result.outlet_temperature[rows],
        "outlet_pressure_bar": result.outlet_pressure[rows] / 1e5,
        "outlet_enthalpy_kJ_kg": node_enthalpy[:, net.outlet_node] / 1e3,
        "rock_heat_flow_W": result.rock_heat_flow[rows],
        "fluid_heat_flow_W": result.fluid_heat_flow[rows],
        "cumulative_rock_heat_MWh": np.cumsum(result.rock_heat_flow * result.step_length)[rows] / 3.6e9,
    }
    along = along_hole_coordinate(net)
    for name, branch, position in _table_points(net):
        if branch.parallel_group is not None:
            branch_fraction = result.branch_fractions[rows, net.cell_branch[branch.cells[0]]]
            columns.setdefault(f"{branch.name}_mass_flow_kg_s", result.mass_flow[rows] * branch_fraction)
        cells = branch.cells
        nodes = np.append(net.cell_upstream_node[cells[0]], net.cell_downstream_node[cells])
        weights = _interpolation_weights(along[nodes], position)
        centres = 0.5 * (along[net.cell_upstream_node[cells]] + along[net.cell_downstream_node[cells]])
        wall_temperature = result.rock_wall_temperature[np.ix_(rows, net.cell_rock_element[cells])]
        columns[f"{name}_fluid_temperature_C"] = result.node_temperature[np.ix_(rows, nodes)] @ weights
        columns[f"{name}_fluid_pressure_bar"] = result.node_pressure[np.ix_(rows, nodes)] @ weights / 1e5
        columns[f"{name}_fluid_enthalpy_kJ_kg"] = node_enthalpy[:, nodes] @ weights / 1e3
        columns[f"{name}_rock_wall_temperature_C"] = wall_temperature @ _interpolation_weights(
            centres, position
        )
    values = np.column_stack(list(columns.values()))
    path = Path(path)
    _write_csv(
        path,
        ["time_days", "time_years", "period", *columns],
        (
            [
                f"{result.time[step] / DAY:.8g}",
                f"{result.time[step] / TIME_UNITS['year']:.8g}",
                result.period_names[int(result.period[step])],
                *("" if math.isnan(value) else f"{value:.8g}" for value in row),
            ]
            for step, row in zip(rows, values.tolist())
        ),
    )
    return path


def export_section(
    result: SimulationResult,
    section: Section,
    steps: Sequence[int],
    fields: Sequence[NDArray[np.float64]],
    path: str | Path,
) -> Path:
    """Long-format CSV of a section: one row per grid point and time."""
    points = section.points()
    grid_u, grid_v = section.mesh()
    geotherm_temperature = result.config.rock.initial_temperature(points[:, 2])
    rows = []
    for step, field in zip(steps, fields):
        temperature = field.ravel()
        for i in range(points.shape[0]):
            point_temperature = temperature[i]
            rows.append(
                [
                    step,
                    f"{result.time[step - 1] / DAY:.6g}",
                    f"{points[i, 0]:.6g}",
                    f"{points[i, 1]:.6g}",
                    f"{points[i, 2]:.6g}",
                    f"{grid_u.ravel()[i]:.6g}",
                    f"{grid_v.ravel()[i]:.6g}",
                    "" if not np.isfinite(point_temperature) else f"{point_temperature:.6g}",
                    ""
                    if not np.isfinite(point_temperature)
                    else f"{point_temperature - geotherm_temperature[i]:.6g}",
                ]
            )
    _write_csv(
        Path(path),
        [
            "step",
            "time_days",
            "x_m",
            "y_m",
            "z_m",
            "s_u_m",
            "s_v_m",
            "temperature_C",
            "temperature_difference_K",
        ],
        rows,
    )
    return Path(path)


def export_summary(result: SimulationResult, outdir: str | Path, fmt: str = "json") -> Path:
    """``summary.json`` or ``summary.yaml``: configuration, energy balance, convergence, timings."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    summary_data = _jsonable(summary(result))
    if fmt == "yaml":
        try:
            import yaml as _yaml
        except ImportError:
            raise ImportError("YAML output needs PyYAML: pip install pyyaml") from None
        summary_path = out / "summary.yaml"
        summary_path.write_text(_yaml.safe_dump(summary_data, sort_keys=False), encoding="utf-8")
    else:
        summary_path = out / "summary.json"
        summary_path.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
    return summary_path


def _ds(
    group: Any,
    name: str,
    data: Any,
    units: str = "",
    description: str = "",
    compress: bool = False,
) -> Any:
    """Write an HDF5 dataset with ``units`` and ``description`` attributes (h5py objects are untyped)."""
    dataset = group.create_dataset(
        name, data=data, **({"compression": "gzip", "compression_opts": 4} if compress else {})
    )
    dataset.attrs["units"] = units
    dataset.attrs["description"] = description
    return dataset


def _attrs(group: Any, mapping: dict[str, Any]) -> None:
    """Store ``mapping`` as HDF5 attributes; lists, dicts and None as JSON text."""
    for k, v in mapping.items():
        v = _jsonable(v)
        group.attrs[k] = json.dumps(v) if isinstance(v, (dict, list)) or v is None else v


def export_hdf5(
    results: SimulationResult | dict[str, SimulationResult],
    path: str | Path,
    sections: Sequence[SectionData] | None = None,
    case: Case | None = None,
    comparison: dict[str, Any] | None = None,
) -> Path:
    """The master output file: every input, geometry, result and diagnostic of a case in one HDF5 file.

    Every dataset carries ``units`` and ``description`` attributes. Layout::

        /                       attrs: clg_sam_version, created, case_name, description,
                                       input_file, engines, primary_engine
        /input/                 attrs: text (the input file as written), format,
                                       case_json (the input as a dict), times (output.times)
        /network/nodes/         xyz_m [nodes x 3], along_hole_m, inlet_node, outlet_node
        /network/cells/         up_node, down_node, branch, kind, length_m, area_m2,
                                hydraulic_diameter_m, rock_element
        /network/rock_elements/ start_m, end_m [elements x 3], radius_m, length_m, cell,
                                geotherm_temperature_C
        /network/branches       branch names
        /<engine>/time/         time_s, time_days, period (index into attr period_names)
        /<engine>/wellhead/     inlet_temperature_C, outlet_temperature_C, inlet_pressure_bar,
                                outlet_pressure_bar, mass_flow_kg_s, rock_heat_flow_W,
                                fluid_heat_flow_W, fluid_storage_heat_flow_W,
                                cumulative_rock_heat_MWh, flow_fraction
        /<engine>/fields/       fluid_temperature_C, fluid_pressure_bar,
                                fluid_enthalpy_kJ_kg [steps x nodes],
                                rock_wall_temperature_C, rock_heat_flux_W_m [steps x elements]
        /<engine>/solver/       iterations, converged [steps]
        /<engine>/summary/      attrs: energy balance [J], final state, convergence, timings [s], options
        /sections/<name>/       points_m [M x 3], s_u_m, s_v_m, steps, time_days,
                                temperature_C and temperature_difference_K [times x nv x nu]
        /comparison/            attrs: engine agreement and kernel timings (several engines)

    :func:`~clg_sam.io.load_results` turns it back into ``{engine: SimulationResult}``
    for plotting without re-running; :func:`read_results` gives plain arrays. Also h5py
    (``h5file["Rust/wellhead/outlet_temperature_C"][:]``), HDFView, MATLAB ``h5read`` or ParaView.
    """
    try:
        import h5py
    except ImportError:
        raise ImportError("the output file needs h5py: pip install h5py") from None
    import datetime

    if not isinstance(results, dict):
        results = {results.backend: results}
    first = next(iter(results.values()))
    net = first.network
    segs = net.rock_segments
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5file:
        _attrs(
            h5file,
            {
                "clg_sam_version": __version__,
                "created": datetime.datetime.now().isoformat(timespec="seconds"),
                "engines": list(results),
                "primary_engine": case.primary_engine if case else first.backend,
                "case_name": case.name if case else "",
                "description": case.description if case else "",
                "input_file": str(case.source) if case and case.source else "",
                "topology": net.topology,
                "network": net.summary(),
            },
        )

        input_group = h5file.create_group("input")
        if case is not None:
            src = case.source
            readable = src is not None and Path(src).is_file()
            input_group.attrs["text"] = (
                Path(src).read_text(encoding="utf-8-sig") if src is not None and readable else ""
            )
            input_group.attrs["format"] = (
                Path(src).suffix.lstrip(".").lower() if src is not None and readable else "dict"
            )
            input_group.attrs["case_json"] = json.dumps(_jsonable(case.raw), indent=1)
            input_group.attrs["times"] = json.dumps(case.output.times)  # output.times, CSV files read

        nodes_group = h5file.create_group("network/nodes")
        _ds(nodes_group, "xyz_m", net.node_xyz, "m", "node coordinates (z up, ground surface at z = 0)")
        _ds(nodes_group, "along_hole_m", along_hole_coordinate(net), "m", "along-hole position of each node")
        nodes_group.attrs["inlet_node"] = int(net.inlet_node)
        nodes_group.attrs["outlet_node"] = int(net.outlet_node)
        cells_group = h5file.create_group("network/cells")
        _ds(cells_group, "up_node", net.cell_upstream_node, "", "upstream node of each flow cell")
        _ds(cells_group, "down_node", net.cell_downstream_node, "", "downstream node of each flow cell")
        _ds(cells_group, "branch", net.cell_branch, "", "branch index (see /network/branches)")
        _ds(cells_group, "kind", net.cell_kind, "", "0 = pipe, 1 = annulus")
        _ds(cells_group, "length_m", net.cell_length, "m", "cell length")
        _ds(cells_group, "area_m2", net.cell_area, "m2", "flow area")
        _ds(cells_group, "hydraulic_diameter_m", net.cell_hydraulic_diameter, "m", "hydraulic diameter")
        _ds(
            cells_group,
            "rock_element",
            net.cell_rock_element,
            "",
            "rock element exchanging heat with the cell (-1: none)",
        )
        elements_group = h5file.create_group("network/rock_elements")
        _ds(elements_group, "start_m", segs.start, "m", "start point of each SBT rock element")
        _ds(elements_group, "end_m", segs.end, "m", "end point of each SBT rock element")
        _ds(elements_group, "radius_m", segs.radius, "m", "borehole radius")
        _ds(elements_group, "length_m", segs.length, "m", "element length")
        _ds(elements_group, "cell", net.rock_element_cell, "", "flow cell attached to the element")
        _ds(
            elements_group,
            "geotherm_temperature_C",
            first.config.rock.initial_temperature(segs.midpoint[:, 2]),
            "degC",
            "undisturbed rock temperature at the element midpoint",
        )
        _ds(
            h5file["network"],
            "branches",
            np.array([b.name for b in net.branches], dtype="S"),
            "",
            "branch names",
        )

        for name, result in results.items():
            engine_group = h5file.create_group(name)
            time_group = engine_group.create_group("time")
            _ds(time_group, "time_s", result.time, "s", "end of each time step")
            _ds(time_group, "time_days", result.time / DAY, "d", "end of each time step")
            _ds(
                time_group,
                "period",
                result.period,
                "",
                "operating period of each step (index into attr period_names)",
            )
            _attrs(
                time_group,
                {
                    "period_names": result.period_names,
                    "period_fluids": [_fluid_name(period.fluid) for period in result.config.periods],
                },
            )
            wellhead_group = engine_group.create_group("wellhead")
            for key, arr, unit, desc in (
                ("inlet_temperature_C", result.inlet_temperature, "degC", "inlet temperature"),
                ("outlet_temperature_C", result.outlet_temperature, "degC", "outlet temperature"),
                ("inlet_pressure_bar", result.inlet_pressure / 1e5, "bar", "inlet pressure"),
                ("outlet_pressure_bar", result.outlet_pressure / 1e5, "bar", "outlet pressure"),
                ("mass_flow_kg_s", result.mass_flow, "kg/s", "loop mass flow"),
                (
                    "rock_heat_flow_W",
                    result.rock_heat_flow,
                    "W",
                    "heat from the rock into the fluid (negative while charging)",
                ),
                ("fluid_heat_flow_W", result.fluid_heat_flow, "W", "mass flow x (outlet - inlet enthalpy)"),
                (
                    "fluid_storage_heat_flow_W",
                    result.fluid_storage_heat_flow,
                    "W",
                    "rate of change of the fluid energy stored in the wells",
                ),
                (
                    "cumulative_rock_heat_MWh",
                    np.cumsum(result.rock_heat_flow * result.step_length) / 3.6e9,
                    "MWh",
                    "cumulative heat from the rock",
                ),
                (
                    "travel_time_h",
                    _hours(result.travel_time),
                    "h",
                    "fluid travel time from the injector to the producer wellhead "
                    "(mean over the flow; NaN: shut in)",
                ),
                (
                    "travel_time_min_h",
                    _hours(result.travel_time_min),
                    "h",
                    "travel time of the fastest flow path",
                ),
                (
                    "travel_time_max_h",
                    _hours(result.travel_time_max),
                    "h",
                    "travel time of the slowest flow path",
                ),
                (
                    "flow_fraction",
                    result.branch_fractions,
                    "-",
                    "[steps x branches] share of the loop flow per branch",
                ),
            ):
                _ds(wellhead_group, key, arr, unit, desc)
            fields_group = engine_group.create_group("fields")
            for key, arr, unit, desc in (
                ("fluid_temperature_C", result.node_temperature, "degC", "[steps x nodes] fluid temperature"),
                ("fluid_pressure_bar", result.node_pressure / 1e5, "bar", "[steps x nodes] fluid pressure"),
                (
                    "fluid_enthalpy_kJ_kg",
                    result.node_enthalpy / 1e3,
                    "kJ/kg",
                    "[steps x nodes] specific fluid enthalpy",
                ),
                (
                    "rock_wall_temperature_C",
                    result.rock_wall_temperature,
                    "degC",
                    "[steps x elements] borehole-wall temperature",
                ),
                (
                    "rock_heat_flux_W_m",
                    result.rock_heat_flux,
                    "W/m",
                    "[steps x elements] heat flux rock -> fluid",
                ),
            ):
                _ds(fields_group, key, arr, unit, desc, compress=True)
            solver_group = engine_group.create_group("solver")
            _ds(solver_group, "iterations", result.iterations, "", "non-linear iterations per step")
            _ds(solver_group, "converged", result.converged, "", "convergence flag per step")
            _attrs(engine_group.create_group("summary"), summary(result))
            # exact configuration, see load_results
            engine_group.attrs["config"] = json.dumps(config_to_dict(result.config))

        if sections:
            geotherm = first.config.rock.initial_temperature
            for sec, steps, fields in sections:
                section_group = h5file.create_group(f"sections/{sec.name}")
                section_group.attrs["title"] = sec.title
                points = sec.points()
                temperatures = np.stack(fields)
                _ds(section_group, "points_m", points, "m", "grid points of the plane [M x 3]", compress=True)
                _ds(section_group, "s_u_m", sec.u_coordinates, "m", "in-plane coordinate u")
                _ds(section_group, "s_v_m", sec.v_coordinates, "m", "in-plane coordinate v")
                _ds(section_group, "steps", np.asarray(steps), "", "completed steps of each snapshot")
                _ds(
                    section_group,
                    "time_days",
                    first.time[np.asarray(steps) - 1] / DAY,
                    "d",
                    "time of each snapshot",
                )
                _ds(
                    section_group,
                    "temperature_C",
                    temperatures,
                    "degC",
                    "[times x nv x nu] rock temperature (NaN inside boreholes)",
                    compress=True,
                )
                _ds(
                    section_group,
                    "temperature_difference_K",
                    temperatures - geotherm(points[:, 2]).reshape(temperatures.shape[1:]),
                    "K",
                    "[times x nv x nu] disturbance from the undisturbed geotherm",
                    compress=True,
                )
        if comparison:
            _attrs(h5file.create_group("comparison"), comparison)
    return path


def read_results(path: str | Path) -> dict[str, Any]:
    """Load a master output file into nested dictionaries of NumPy arrays and attributes.

    ``d = read_results("output/my_case/my_case.h5")``; ``d["Rust"]["wellhead"]["outlet_temperature_C"]``.
    Group and file attributes are in ``d[...]["attrs"]``.
    """
    import h5py

    def load(group: Any) -> dict[str, Any]:
        out: dict[str, Any] = {"attrs": {k: _decode(v) for k, v in group.attrs.items()}}
        for k, v in group.items():
            out[k] = load(v) if isinstance(v, h5py.Group) else v[()]
        return out

    with h5py.File(path, "r") as h5file:
        return load(h5file)


def _decode(v: Any) -> Any:
    """Attribute value as stored: bytes as text, JSON text as lists and dicts."""
    if isinstance(v, bytes):
        v = v.decode()
    if isinstance(v, str) and v[:1] in "[{":
        try:
            return json.loads(v)
        except ValueError:
            pass
    return v


# ---------------------------------------------------------------------------
# ParaView (VTK XML files)
# ---------------------------------------------------------------------------

_VTK_TYPES = {np.dtype(np.float64): "Float64", np.dtype(np.int64): "Int64", np.dtype(np.int32): "Int32"}


def _write_vtk(
    path: Path,
    vtk_type: str,
    open_tags: tuple[str, str],
    blocks: Sequence[tuple[str, Sequence[tuple[str, NDArray[Any], int]]]],
) -> None:
    """One VTK XML file with raw appended binary data (exact, compact, NaN-safe).

    ``blocks``: [(tag, [(name, array, n_components), ...]), ...] for PointData, CellData,
    Points, Lines ...; ``open_tags``: the dataset and piece opening tags.
    """
    xml, payload, offset = [], [], 0
    for tag, arrays in blocks:
        xml.append(f"<{tag}>")
        for name, arr, ncomp in arrays:
            arr = np.ascontiguousarray(arr)
            if arr.dtype not in _VTK_TYPES:
                arr = arr.astype(np.float64)
            raw = arr.tobytes()
            nm = f' Name="{name}"' if name else ""
            xml.append(
                f'<DataArray type="{_VTK_TYPES[arr.dtype]}"{nm} NumberOfComponents="{ncomp}" '
                f'format="appended" offset="{offset}"/>'
            )
            payload.append(np.uint64(len(raw)).tobytes() + raw)
            offset += 8 + len(raw)
        xml.append(f"</{tag}>")
    head = (
        f'<?xml version="1.0"?>\n<VTKFile type="{vtk_type}" version="1.0" byte_order="LittleEndian" '
        f'header_type="UInt64">\n{open_tags[0]}\n{open_tags[1]}\n'
        + "\n".join(xml)
        + f'\n</Piece>\n</{vtk_type}>\n<AppendedData encoding="raw">\n_'
    )
    with open(path, "wb") as fh:
        fh.write(head.encode())
        for b in payload:
            fh.write(b)
        fh.write(b"\n</AppendedData>\n</VTKFile>\n")


def _write_pvd(path: Path, entries: Iterable[tuple[float, str]]) -> None:
    """ParaView collection: [(time_days, file name), ...]."""
    rows = "\n".join(f'    <DataSet timestep="{t:.10g}" part="0" file="{f}"/>' for t, f in entries)
    path.write_text(
        '<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n  <Collection>\n'
        f"{rows}\n  </Collection>\n</VTKFile>\n",
        encoding="utf-8",
    )


def _paraview_steps(result: SimulationResult, max_times: int) -> np.ndarray:
    """Completed-step counts to export.

    All steps, or ``max_times`` spread over the run plus every period end.
    """
    n = result.time.size
    if n <= max_times:
        return np.arange(1, n + 1)
    picks = np.round(np.linspace(1, n, max_times)).astype(int)
    ends = result.period_end_steps()
    return np.unique(np.concatenate([picks, ends])) if len(ends) <= max_times // 2 else np.unique(picks)


def export_paraview(
    result: SimulationResult,
    outdir: str | Path,
    sections: str | Sequence[SectionData] | None = "auto",
    max_times: int = 200,
) -> list[Path]:
    """ParaView files of one result in ``<outdir>/paraview/`` (time in days).

    * ``wells.pvd`` + ``wells_NNNN.vtp``: the flow network as lines. Point data: fluid
      temperature and pressure, undisturbed temperature, radius (for the Tube filter); cell
      data: branch, flow fraction, rock-wall temperature and heat flux (NaN where a cell has
      no rock contact, e.g. the inner tube of a coaxial well).
    * ``section_<name>.pvd`` + ``section_<name>_NN.vts``: every rock section as a structured
      grid with rock temperature ``temperature_C`` and disturbance ``temperature_difference_K``
      (NaN inside boreholes).

    ``sections``: "auto" (the automatic planes at the period ends), None, or a list of
    ``(Section, steps, fields)`` as written to the master file. ``max_times`` limits the
    number of exported well time steps (spread over the run; period ends kept).
    Open ``wells.pvd`` in ParaView and press play.
    """
    if isinstance(sections, str) and sections == "auto":
        from ..viz import default_sections, section_fields, section_steps

        steps: Sequence[int] = section_steps(result, "period_ends")
        sections = [(sec, steps, section_fields(result, sec, steps)) for sec in default_sections(result)]
    out = Path(outdir) / "paraview"
    out.mkdir(parents=True, exist_ok=True)
    net, segs = result.network, result.network.rock_segments
    written = []
    # node radius (largest adjacent rock-face radius) for ParaView's Tube filter
    cell_radius = np.full(net.n_cells, np.nan)
    cell_radius[net.rock_element_cell] = segs.radius
    cell_radius = np.where(np.isnan(cell_radius), np.sqrt(net.cell_area / np.pi), cell_radius)
    node_radius = np.zeros(net.n_nodes)
    np.maximum.at(node_radius, net.cell_upstream_node, cell_radius)
    np.maximum.at(node_radius, net.cell_downstream_node, cell_radius)
    conn = np.column_stack([net.cell_upstream_node, net.cell_downstream_node]).astype(np.int64).ravel()
    offs = 2 * np.arange(1, net.n_cells + 1, dtype=np.int64)
    geotherm_temperature = result.config.rock.initial_temperature(net.node_xyz[:, 2])
    has_rock = np.full(net.n_cells, -1, dtype=np.int64)
    has_rock[net.rock_element_cell] = np.arange(segs.n_segments)
    entries = []
    for k, step in enumerate(_paraview_steps(result, max_times)):
        i = step - 1
        wall_temperature = np.where(
            has_rock >= 0, result.rock_wall_temperature[i][np.maximum(has_rock, 0)], np.nan
        )
        heat_flux = np.where(has_rock >= 0, result.rock_heat_flux[i][np.maximum(has_rock, 0)], np.nan)
        name = f"wells_{k:04d}.vtp"
        _write_vtk(
            out / name,
            "PolyData",
            (
                "<PolyData>",
                f'<Piece NumberOfPoints="{net.n_nodes}" NumberOfVerts="0" '
                f'NumberOfLines="{net.n_cells}" NumberOfStrips="0" NumberOfPolys="0">',
            ),
            [
                (
                    "PointData",
                    [
                        ("fluid_temperature_C", result.node_temperature[i], 1),
                        ("fluid_pressure_bar", result.node_pressure[i] / 1e5, 1),
                        ("undisturbed_temperature_C", geotherm_temperature, 1),
                        ("radius_m", node_radius, 1),
                    ],
                ),
                (
                    "CellData",
                    [
                        ("branch", net.cell_branch.astype(np.int64), 1),
                        ("flow_fraction", result.branch_fractions[i][net.cell_branch], 1),
                        ("rock_wall_temperature_C", wall_temperature, 1),
                        ("rock_heat_flux_W_m", heat_flux, 1),
                    ],
                ),
                ("Points", [("", net.node_xyz.astype(np.float64), 3)]),
                ("Lines", [("connectivity", conn, 1), ("offsets", offs, 1)]),
            ],
        )
        entries.append((result.time[i] / DAY, name))
    _write_pvd(out / "wells.pvd", entries)
    written.append(out / "wells.pvd")
    for sec, steps, fields in cast("Sequence[SectionData]", sections or []):
        points = sec.points()
        n_u, n_v = sec.u_coordinates.size, sec.v_coordinates.size
        section_geotherm_temperature = result.config.rock.initial_temperature(points[:, 2])
        ext = f"0 {n_u - 1} 0 {n_v - 1} 0 0"
        entries = []
        for k, (step, field) in enumerate(zip(steps, fields)):
            temperature = np.asarray(field, dtype=np.float64).ravel()
            name = f"section_{sec.name}_{k:02d}.vts"
            _write_vtk(
                out / name,
                "StructuredGrid",
                (f'<StructuredGrid WholeExtent="{ext}">', f'<Piece Extent="{ext}">'),
                [
                    (
                        "PointData",
                        [
                            ("temperature_C", temperature, 1),
                            ("temperature_difference_K", temperature - section_geotherm_temperature, 1),
                        ],
                    ),
                    ("Points", [("", points.astype(np.float64), 3)]),
                ],
            )
            entries.append((result.time[step - 1] / DAY, name))
        _write_pvd(out / f"section_{sec.name}.pvd", entries)
        written.append(out / f"section_{sec.name}.pvd")
    return written


def master_path(outdir: str | Path) -> Path:
    """``output/my_case/`` -> ``output/my_case/my_case.h5``."""
    out = Path(outdir)
    return out / f"{out.name}.h5"


def write_outputs(  # noqa: C901
    results: SimulationResult | dict[str, SimulationResult],
    outdir: str | Path,
    formats: Sequence[str] = (),
    sections: Sequence[SectionData] | None = None,
    case: Case | None = None,
    comparison: dict[str, Any] | None = None,
    results_table: float | str | Sequence[float | str] = DEFAULT_RESULTS_TABLE,
) -> list[Path]:
    """Write the master file ``<outdir>/<outdir name>.h5``, the results table and any optional extra exports.

    ``results``: a result or ``{engine: result}``. ``formats``: extra exports, ``csv``,
    ``json``, ``yaml`` (in ``<outdir>/data/``) and ``paraview`` (in ``<outdir>/paraview/``,
    primary engine); the master file is always written. ``results_table``: times of the rows of
    ``<outdir>/results_table.csv`` (primary engine), see :func:`export_results_table`, or "none".
    ``sections``: optional list of ``(Section, steps, fields)``. Returns the written files.
    """
    if not isinstance(results, dict):
        results = {results.backend: results}
    out = Path(outdir)
    written = [export_hdf5(results, master_path(out), sections, case=case, comparison=comparison)]
    first = next(iter(results.values()))
    primary = results.get(case.primary_engine if case is not None else "Rust", first)
    if results_table != "none":
        written.append(export_results_table(primary, out / "results_table.csv", results_table))
    for name, result in results.items():
        data_dir = out / "data" / name
        if "csv" in formats:
            written += export_csv(result, data_dir)
        if "json" in formats:
            written.append(export_summary(result, data_dir, "json"))
        if "yaml" in formats:
            written.append(export_summary(result, data_dir, "yaml"))
    if "csv" in formats:
        for sec, steps, fields in sections or []:
            written.append(
                export_section(first, sec, steps, fields, out / "data" / "sections" / f"{sec.name}.csv")
            )
    if "json" in formats:
        from ..viz.viewer import scene

        scene_path = out / "data" / "scene.json"
        scene_path.write_text(json.dumps(_jsonable(scene(first)), separators=(",", ":")), encoding="utf-8")
        written.append(scene_path)
    if "paraview" in formats:
        written += export_paraview(primary, out, sections if sections is not None else "auto")
    return written
