"""Trajectory parsers, plotting and reporting helpers."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .geometry import FlowNetwork, minimum_curvature

if TYPE_CHECKING:
    from .backends import ResponseTables
    from .orchestrator import SimulationResult

# ---------------------------------------------------------------------------
# trajectory parsers
# ---------------------------------------------------------------------------


def read_trajectory(path: str | Path, start: ArrayLike = (0.0, 0.0, 0.0)) -> np.ndarray:
    """Read a well path from CSV.

    Accepted headers (case-insensitive), the same names as the input-file keys:
    * ``x_m, y_m, z_m`` — Cartesian stations, z up (or ``true_vertical_depth_m``, positive down,
      instead of ``z_m``);
    * ``measured_depth_m, inclination_deg, azimuth_deg`` — directional survey, converted by
      minimum curvature.
    """
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path}: empty trajectory file")
    keys = {key.strip().lower(): key for key in rows[0]}

    def column(*names: str) -> NDArray[np.float64] | None:
        for name in names:
            if name in keys:
                return np.array([float(row[keys[name]]) for row in rows])
        return None

    measured_depth = column("measured_depth_m")
    inclination, azimuth = column("inclination_deg"), column("azimuth_deg")
    if measured_depth is not None and inclination is not None and azimuth is not None:
        return minimum_curvature(measured_depth, inclination, azimuth, start)
    x, y = column("x_m"), column("y_m")
    z, true_vertical_depth = column("z_m"), column("true_vertical_depth_m")
    if x is None or y is None or (z is None and true_vertical_depth is None):
        raise ValueError(
            f"{path}: need columns x_m,y_m,z_m (or true_vertical_depth_m) "
            "or measured_depth_m,inclination_deg,azimuth_deg"
        )
    if z is None:
        assert true_vertical_depth is not None  # checked above
        z = -true_vertical_depth
    return np.column_stack([x, y, z])


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def compare_results(result: SimulationResult, reference: SimulationResult) -> dict[str, float | bool]:
    """Numerical agreement between two :class:`SimulationResult` objects."""

    def relative_difference(values: NDArray[np.float64], reference_values: NDArray[np.float64]) -> float:
        scale = np.max(np.abs(reference_values)) or 1.0
        return float(np.max(np.abs(values - reference_values)) / scale)

    return {
        "outlet_temperature_max_abs_K": float(
            np.max(np.abs(result.outlet_temperature - reference.outlet_temperature))
        ),
        "outlet_pressure_max_abs_Pa": float(
            np.max(np.abs(result.outlet_pressure - reference.outlet_pressure))
        ),
        "rock_heat_flow_max_rel": relative_difference(result.rock_heat_flow, reference.rock_heat_flow),
        "rock_heat_flux_max_rel": relative_difference(result.rock_heat_flux, reference.rock_heat_flux),
        "node_temperature_max_abs_K": float(
            np.max(np.abs(result.node_temperature - reference.node_temperature))
        ),
        "iterations_identical": bool(np.array_equal(result.iterations, reference.iterations)),
    }


def table_agreement(tables: ResponseTables, reference: ResponseTables) -> dict[str, float]:
    """Agreement of two engines' response tables (same screening expected)."""
    same = bool(
        np.array_equal(tables.pair_row_offsets, reference.pair_row_offsets)
        and np.array_equal(tables.pair_columns, reference.pair_columns)
    )
    out: dict[str, float] = {"same_sparsity": same, "n_pairs": int(tables.n_pairs)}
    self_scale = np.max(np.abs(reference.self_step_response)) or 1.0
    out["self_max_rel"] = float(
        np.max(np.abs(tables.self_step_response - reference.self_step_response)) / self_scale
    )
    if same and tables.n_pairs:
        out["pair_max_rel"] = float(
            np.max(np.abs(tables.pair_step_response - reference.pair_step_response))
            / (np.max(np.abs(reference.pair_step_response)) or 1.0)
        )
    return out


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------


def _plt() -> ModuleType:
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    return plt


def plot_geometry(network: FlowNetwork, path: str | Path | None = None, ax: Any = None) -> Any:
    """Plot the branches of ``network`` in 3D; saves to ``path`` if given. Returns the (3D) axes."""
    plt = _plt()
    own = ax is None
    if own:
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111, projection="3d")
    for branch in network.branches:
        cells = branch.cells
        points = np.vstack(
            [
                network.node_xyz[network.cell_upstream_node[cells[0]]],
                network.node_xyz[network.cell_downstream_node[cells]],
            ]
        )
        ax.plot(points[:, 0], points[:, 1], points[:, 2], "-o", ms=2, lw=1.5, label=branch.name)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.legend(fontsize=7)
    if own and path:
        ax.figure.tight_layout()
        ax.figure.savefig(path, dpi=130)
        plt.close(ax.figure)
    return ax


def plot_time_series(results: Sequence[SimulationResult], path: str | Path, title: str = "") -> None:
    """Production temperature, pressures and heat rate for one or more results (overlayed)."""
    plt = _plt()
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    styles = ["-", "--", ":", "-."]
    for k, result in enumerate(results):
        time_days = result.time / 86400
        line_style = styles[k % len(styles)]
        label = result.backend
        axes[0].plot(time_days, result.outlet_temperature, line_style, lw=1.6, label=f"outlet ({label})")
        if k == 0:
            axes[0].plot(time_days, result.inlet_temperature, color="0.5", lw=1, label="inlet")
        axes[1].plot(time_days, result.outlet_pressure / 1e5, line_style, lw=1.6, label=f"outlet ({label})")
        if k == 0:
            axes[1].plot(time_days, result.inlet_pressure / 1e5, color="0.5", lw=1, label="inlet")
        axes[2].plot(
            time_days, result.rock_heat_flow / 1e6, line_style, lw=1.6, label=f"rock → fluid ({label})"
        )
    first = results[0]
    for ax in axes:
        for period_index in range(len(first.period_names)):
            in_period = np.where(first.period == period_index)[0]
            if period_index % 2 == 1 and in_period.size:
                ax.axvspan(
                    (first.time[in_period[0]] - first.step_length[in_period[0]]) / 86400,
                    first.time[in_period[-1]] / 86400,
                    color="0.92",
                    zorder=0,
                )
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    axes[0].set_ylabel("temperature [°C]")
    axes[1].set_ylabel("pressure [bar]")
    axes[2].set_ylabel("heat rate [MW]")
    axes[2].axhline(0, color="k", lw=0.6)
    axes[2].set_xlabel("time [days]")
    # period labels
    for period_index, name in enumerate(first.period_names):
        in_period = np.where(first.period == period_index)[0]
        if in_period.size:
            axes[0].text(
                0.5 * (first.time[in_period[0]] + first.time[in_period[-1]]) / 86400,
                axes[0].get_ylim()[1],
                name,
                ha="center",
                va="bottom",
                fontsize=8,
            )
    if title:
        fig.suptitle(title, y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def flow_path_distance(network: FlowNetwork) -> np.ndarray:
    """Distance of every node from the inlet along the flow path [m] (laterals averaged at the toe)."""
    net = network
    distance = np.full(net.n_nodes, np.nan)
    distance[net.inlet_node] = 0.0
    for branch in net.branches:
        start_node = net.cell_upstream_node[branch.cells[0]]
        if np.isnan(distance[start_node]):
            for mixing_node, incoming_nodes, _ in net.mixing:
                distance[mixing_node] = np.mean(distance[incoming_nodes])
        distance[net.cell_downstream_node[branch.cells]] = distance[start_node] + np.cumsum(
            net.cell_length[branch.cells]
        )
    return distance


def plot_profiles(result: SimulationResult, steps: Iterable[int], path: str | Path) -> None:
    """Temperature and pressure along the flow path at selected (1-based) step counts."""
    plt = _plt()
    net = result.network
    distance = flow_path_distance(net)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for k, step in enumerate(steps):
        temperature = result.node_temperature[step - 1]
        pressure = result.node_pressure[step - 1]
        color = colors[k % len(colors)]
        for branch_index, branch in enumerate(net.branches):
            nodes = np.concatenate(
                [[net.cell_upstream_node[branch.cells[0]]], net.cell_downstream_node[branch.cells]]
            )
            label = (
                f"t = {result.time[step - 1] / 86400:.2f} d ({result.period_names[result.period[step - 1]]})"
                if branch_index == 0
                else None
            )
            axes[0].plot(distance[nodes], temperature[nodes], color=color, lw=1.3, label=label)
            axes[1].plot(distance[nodes], pressure[nodes] / 1e5, color=color, lw=1.3)
    axes[0].set_ylabel("fluid temperature [°C]")
    axes[1].set_ylabel("pressure [bar]")
    axes[1].set_xlabel("distance along flow path [m]")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_field_slices(
    panels: Sequence[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    path: str | Path,
    xlabel: str = "x [m]",
    ylabel: str = "y [m]",
    lines: Sequence[tuple[ArrayLike, ArrayLike]] = (),
) -> None:
    """Rock-temperature disturbance panels with a shared symmetric colour scale.

    Each panel is ``(title, grid_x, grid_y, temperature_difference)``: the horizontal and vertical
    coordinates [m] and the rock temperature change [K].
    """
    plt = _plt()
    n_panels = len(panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.6 * n_panels, 4.4), squeeze=False)
    span = max(max(float(np.nanmax(np.abs(panel[3]))) for panel in panels), 1e-6)
    for ax, (title, grid_x, grid_y, temperature_difference) in zip(axes[0], panels):
        im = ax.pcolormesh(
            grid_x, grid_y, temperature_difference, cmap="RdBu_r", vmin=-span, vmax=span, shading="auto"
        )
        for xs, ys in lines:
            ax.plot(xs, ys, "k-", lw=0.6)
        ax.set_xlim(np.min(grid_x), np.max(grid_x))
        ax.set_ylim(np.min(grid_y), np.max(grid_y))
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        fig.colorbar(im, ax=ax, label="rock ΔT vs. undisturbed geotherm [K]")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_engine_timings(rows: Sequence[dict[str, Any]], path: str | Path) -> None:
    """Grouped bar chart of engine timings (rows: {'task', '<engine>': seconds, ...})."""
    plt = _plt()
    tasks = [row["task"] for row in rows]
    engines = [key for key in rows[0] if key != "task"]
    x = np.arange(len(tasks))
    bar_width = 0.8 / len(engines)
    fig, ax = plt.subplots(figsize=(1.6 * len(tasks) + 3, 4.2))
    for i, engine in enumerate(engines):
        ax.bar(
            x + (i - (len(engines) - 1) / 2) * bar_width,
            [row[engine] * 1e3 for row in rows],
            bar_width,
            label=engine,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("time [ms] (log)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_json(obj: Any, path: str | Path) -> None:
    """Write ``obj`` as indented JSON; NumPy values become lists and numbers, anything else a string."""

    def default(o: Any) -> Any:
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    Path(path).write_text(json.dumps(obj, indent=2, default=default))
