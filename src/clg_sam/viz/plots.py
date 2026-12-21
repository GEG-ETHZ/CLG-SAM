"""One function per figure (matplotlib only).

Conventions shared by every ``plot_*`` function:

* ``results``: a :class:`~clg_sam.orchestrator.SimulationResult`, or
  the ``{engine: result}`` mapping returned by
  :func:`~clg_sam.viz.run_backends`. Figures that compare engines
  (``plot_wellhead``, ``plot_engine_agreement``, ``plot_runtime``) overlay all
  of them; the others draw one result, chosen with ``engine=`` (default:
  Rust if present, else the first).
* ``path``: optional file name; the figure is saved there (format from the
  extension: .png, .pdf, .svg). The :class:`matplotlib.figure.Figure` is
  always returned, so it can be shown (``plt.show()``) or edited further.

See docs/POSTPROCESSING.md for the catalogue with examples.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, ParamSpec, TypeAlias, TypeVar

import numpy as np

from ..geometry import CoaxialWell, FlowNetwork, MultilateralULoop, WellSection, along_hole_coordinate
from ..io.case import DEFAULT_TIMES, TIME_UNITS, parse_time
from .sections import (
    FloatArray,
    Section,
    evaluate_section,
    plan_section,
    vertical_section,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..geometry import Branch
    from ..orchestrator import SimulationResult

    # one result, or the {engine: result} mapping from run_backends
    Results: TypeAlias = SimulationResult | Mapping[str, SimulationResult]

# radial layer (r_in [m], r_out [m], name, kind "fluid" or "solid", conductivity [W/m/K] or None)
Layer: TypeAlias = tuple[float, float, str, str, float | None]
_T = TypeVar("_T")
_P = ParamSpec("_P")
_R = TypeVar("_R")

STYLES = {"Rust": ("-", "#1f77b4"), "NumPy": (":", "#2ca02c")}
HOUR = 3600.0
DAY = 86400.0
YEAR = 365.25 * DAY
INLET_COLOR, OUTLET_COLOR = "#1f77b4", "#d62728"  # cold injection, warm production
ROCK_COLOR = "#e8d3b4"

# one look for every figure: applied while a figure is drawn, so a user's own settings are not changed
RC_STYLE: dict[str, Any] = {
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.formatter.useoffset": False,
    "grid.alpha": 0.35,
    "grid.linewidth": 0.6,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "0.85",
    "lines.linewidth": 1.6,
    "figure.titlesize": 13,
    "figure.titleweight": "bold",
    "savefig.dpi": 150,
}


def _plt() -> ModuleType:
    import matplotlib.pyplot as plt

    return plt


def _styled(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """Draw the figure with :data:`RC_STYLE`."""

    @functools.wraps(function)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with _plt().rc_context(RC_STYLE):
            return function(*args, **kwargs)

    return wrapper


def _time_axis(result: SimulationResult) -> tuple[float, str]:
    """Time unit for the length of the run: (seconds per unit, axis label)."""
    end_time = float(result.time[-1])
    if end_time > 2 * YEAR:
        return YEAR, "time [years]"
    if end_time > 2 * DAY:
        return DAY, "time [days]"
    return HOUR, "time [hours]"


def _energy_unit(values_mwh: Iterable[float]) -> tuple[float, str]:
    """Divide MWh by the factor to get the unit: GWh once values reach 10 000 MWh."""
    largest = max((abs(value) for value in values_mwh), default=0.0)
    return (1e3, "GWh") if largest >= 1e4 else (1.0, "MWh")


def _number(value: float) -> str:
    """Short, readable number: thousands separators, at most one decimal."""
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:,.1f}"


def _series_label(base: str, name: str, several: bool) -> str:
    """Name a result in a label only when several results share the figure."""
    return f"{name}: {base}" if several else base


def _header(
    fig: Figure,
    title: str,
    *,
    subtitle: str | None = None,
    handles: Sequence[Any] = (),
    labels: Sequence[str] = (),
    ncol: int = 5,
) -> None:
    """Title, optional subtitle and figure legend at the top; the panels start below them."""
    height = fig.get_figheight()
    y = 1 - 0.1 / height
    fig.suptitle(title, x=0.02, y=y, ha="left", va="top")
    y -= 0.42 / height
    if subtitle:
        fig.text(0.02, y, subtitle, fontsize=9, color="0.35", va="top")
        y -= 0.3 / height
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False)
        y -= (0.27 * -(-len(handles) // ncol) + 0.12) / height
    fig.subplots_adjust(top=y - 0.38 / height)


def _branch_nodes(net: FlowNetwork, branch: Branch) -> np.ndarray:
    """Nodes of ``branch`` from its upstream end to its downstream end."""
    return np.concatenate([[net.cell_upstream_node[branch.cells[0]]], net.cell_downstream_node[branch.cells]])


def _as_mapping(results: Results) -> dict[str, SimulationResult]:
    if isinstance(results, Mapping):
        return dict(results)
    return {results.backend: results}


_COMPARE_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf", "#7f7f7f")


def _style(label: str, index: int) -> tuple[str, str]:
    """(line style, colour) of the ``index``-th result in a comparison; the engines keep fixed ones."""
    if label in STYLES:
        return STYLES[label]
    return ["-", "--", ":", "-."][index % 4], _COMPARE_COLORS[index % len(_COMPARE_COLORS)]


def _finish(fig: Figure, path: str | Path | None) -> Figure:
    """Save the figure if a path is given; always return it."""
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def _one(results: Results, engine: str | None = None) -> SimulationResult:
    """Pick one result from a result or an {engine: result} mapping."""
    if not isinstance(results, Mapping):
        return results
    if engine is not None:
        if engine not in results:
            raise KeyError(f"engine {engine!r} not in results ({', '.join(results)})")
        return results[engine]
    return results["Rust"] if "Rust" in results else next(iter(results.values()))


MANY_PERIODS = 40  # above this, figures summarise periods by name instead of drawing each one


def _pick(items: Iterable[_T], n: int) -> list[_T]:
    """At most ``n`` items, spread evenly (first and last kept)."""
    seq = list(items)
    if len(seq) <= n:
        return seq
    return [seq[i] for i in np.unique(np.linspace(0, len(seq) - 1, n).round().astype(int))]


def _shade_periods(ax: Axes, res: SimulationResult, label: bool = False, time_scale: float = DAY) -> None:
    """Shade every second period; with ``label``, name the periods inside the top of the panel."""
    if len(res.period_names) > MANY_PERIODS:
        return
    step_end = res.time / time_scale
    step_start = (res.time - res.step_length) / time_scale  # start of every step
    total = step_end[-1] - step_start[0]
    for period_index, name in enumerate(res.period_names):
        period_steps = np.where(res.period == period_index)[0]
        if not period_steps.size:
            continue
        start, end = step_start[period_steps[0]], step_end[period_steps[-1]]
        if period_index % 2 == 1:
            ax.axvspan(start, end, color="0.94", zorder=0, lw=0)
        if (
            label
            and len(res.period_names) > 1
            and (len(res.period_names) <= 8 or name not in res.period_names[:period_index])
        ):  # many periods: name once
            narrow = end - start < 0.12 * total  # horizontal names would overlap
            ax.text(
                0.5 * (start + end),
                0.98,
                name,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                rotation=90 if narrow else 0,
                fontsize=8,
                color="0.35",
            )


def _element_along_hole(net: FlowNetwork, along_hole_distance: FloatArray) -> FloatArray:
    rock_cells = net.rock_element_cell
    element_midpoints: FloatArray = 0.5 * (
        along_hole_distance[net.cell_upstream_node[rock_cells]]
        + along_hole_distance[net.cell_downstream_node[rock_cells]]
    )
    return element_midpoints


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------


@_styled
def plot_3d(
    results: Results,
    path: str | Path | None = None,
    *,
    quantity: str = "fluid",
    step: int | None = None,
    engine: str | None = None,
) -> Figure:
    """3D view of the well paths coloured by ``quantity`` = "fluid" (fluid temperature) or
    "wall" (rock-wall temperature) after ``step`` completed steps (default: the end).
    """
    plt = _plt()
    result = _one(results, engine)
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    net = result.network
    step = len(result.time) if step is None else step
    segs = net.rock_segments
    if quantity == "wall":
        colour_values = result.rock_wall_temperature[step - 1]
        lines = np.stack([segs.start, segs.end], axis=1)
        label = "rock-wall temperature [\N{DEGREE SIGN}C]"
    else:
        node_temperature = result.node_temperature[step - 1]
        cells = np.where(net.cell_rock_element >= 0)[0]
        colour_values = 0.5 * (
            node_temperature[net.cell_upstream_node[cells]]
            + node_temperature[net.cell_downstream_node[cells]]
        )
        lines = np.stack(
            [net.node_xyz[net.cell_upstream_node[cells]], net.node_xyz[net.cell_downstream_node[cells]]],
            axis=1,
        )
        label = "fluid temperature [\N{DEGREE SIGN}C]" + (
            " (annulus)" if net.topology.startswith("coaxial") else ""
        )
    fig = plt.figure(figsize=(7.8, 7.5))
    ax = fig.add_subplot(111, projection="3d")
    line_collection = Line3DCollection(lines, cmap="inferno", linewidths=4.0)
    line_collection.set_array(colour_values)
    ax.add_collection(line_collection)
    line_points = lines.reshape(-1, 3)
    lower_corner, upper_corner = line_points.min(0), line_points.max(0)
    extent = np.maximum(upper_corner - lower_corner, 1.0)
    padding = 0.05 * extent
    ax.set_xlim(lower_corner[0] - padding[0], upper_corner[0] + padding[0])
    ax.set_ylim(lower_corner[1] - padding[1], upper_corner[1] + padding[1])
    ax.set_zlim(lower_corner[2] - padding[2], max(upper_corner[2], 0) + padding[2])
    aspect = np.maximum(extent, 0.2 * extent.max())
    ax.set_box_aspect(aspect)
    exaggerated = [
        axis_name
        for axis_name, axis_extent, axis_aspect in zip("xyz", extent, aspect)
        if axis_aspect > 1.01 * axis_extent
    ]
    inlet, outlet = net.node_xyz[net.inlet_node], net.node_xyz[net.outlet_node]
    ax.scatter(*inlet, color=INLET_COLOR, s=70, marker="v", label="inlet (injection)", depthshade=False)
    ax.scatter(*outlet, color=OUTLET_COLOR, s=70, marker="^", label="outlet (production)", depthshade=False)
    from matplotlib.ticker import FuncFormatter

    ax.set_xlabel("x [m]", labelpad=8)
    ax.set_ylabel("y [m]", labelpad=8)
    ax.set_zlabel("depth [m]", labelpad=10)
    ax.zaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(-v))}"))
    from matplotlib.ticker import MaxNLocator

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.97, 0.97, 0.97, 1.0))
        axis.set_major_locator(MaxNLocator(5))
    cb = fig.colorbar(line_collection, ax=ax, shrink=0.5, pad=0.0)
    cb.set_label(label)
    note = f" ({', '.join(exaggerated)} axis not to scale)" if exaggerated else ""
    ax.set_title(
        f"{net.topology} after {_time_label(result.time[step - 1])}{_period_note(result, step)}{note}",
        loc="center",
    )
    ax.legend(loc="upper left", frameon=False)
    return _finish(fig, path)


_LATERAL_COLORS = ("#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f")


def _branch_colors(net: FlowNetwork) -> list[str]:
    """Injecting branches blue, producing branches red, laterals from a palette without either."""
    colors, lateral_index = [], 0
    for branch in net.branches:
        name = branch.name.lower()
        if name.startswith("inject") or name.endswith("down"):
            colors.append(INLET_COLOR)
        elif name.startswith("produc") or name.endswith("up"):
            colors.append(OUTLET_COLOR)
        else:
            colors.append(_LATERAL_COLORS[lateral_index % len(_LATERAL_COLORS)])
            lateral_index += 1
    return colors


def _geotherm_background(ax: Axes, result: SimulationResult, deepest: float) -> None:
    """Undisturbed rock temperature as a pale colour band below the ground surface, with its scale."""
    from matplotlib.colors import LinearSegmentedColormap

    depth = np.linspace(0.0, deepest, 200)
    temperature = result.config.rock.initial_temperature(-depth)
    pale = LinearSegmentedColormap.from_list("geotherm", ["#fff7e0", "#fdd3a8", "#f4a582", "#e07b6a"])
    x_lo, x_hi = ax.get_xlim()
    image = ax.imshow(
        temperature[:, None],
        extent=(x_lo, x_hi, depth[-1], depth[0]),
        aspect="auto",
        cmap=pale,
        zorder=0,
        interpolation="bilinear",
    )
    ax.set_xlim(x_lo, x_hi)
    colorbar_ax = ax.inset_axes((1.02, 0.08, 0.025, 0.84))
    colorbar = ax.figure.colorbar(image, cax=colorbar_ax)
    colorbar.set_label("undisturbed rock [\N{DEGREE SIGN}C]", fontsize=9)
    colorbar.ax.tick_params(labelsize=8.5)
    colorbar.outline.set_visible(False)


def _draw_path(ax: Axes, horizontal: FloatArray, vertical: FloatArray, color: str, name: str) -> None:
    """One branch as a line with an arrow in the middle that shows the flow direction."""
    ax.plot(horizontal, vertical, "-", color=color, lw=2.2, label=name, solid_capstyle="round")
    middle = len(horizontal) // 2
    if len(horizontal) > 2 and np.hypot(
        horizontal[middle + 1] - horizontal[middle], vertical[middle + 1] - vertical[middle]
    ):
        ax.annotate(
            "",
            xy=(horizontal[middle + 1], vertical[middle + 1]),
            xytext=(horizontal[middle], vertical[middle]),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.6, "mutation_scale": 16},
        )


def _mark_wellheads(ax: Axes, net: FlowNetwork, plan: bool) -> None:
    """Inlet and outlet markers with their names (plan view: beside them; side view: below them)."""
    middle_x = 0.5 * (net.node_xyz[:, 0].min() + net.node_xyz[:, 0].max())
    shared_wellhead = bool(np.allclose(net.node_xyz[net.inlet_node], net.node_xyz[net.outlet_node]))
    for row, (node, node_label, marker_color, marker) in enumerate(
        ((net.inlet_node, "inlet", INLET_COLOR, "v"), (net.outlet_node, "outlet", OUTLET_COLOR, "^"))
    ):
        point = net.node_xyz[node]
        vertical_value = point[1] if plan else -point[2]
        ax.plot(point[0], vertical_value, marker, color=marker_color, ms=9, mec="white", mew=0.8, zorder=5)
        stack = 13 * row if shared_wellhead else 0  # a shared wellhead stacks the two names
        left_half = point[0] <= middle_x
        inward, offset = (
            ((-10 if left_half else 10), -stack) if plan else ((9 if left_half else -9), -(14 + stack))
        )
        ax.annotate(
            node_label,
            (point[0], vertical_value),
            textcoords="offset points",
            xytext=(inward, offset),
            fontsize=9,
            color=marker_color,
            fontweight="bold",
            ha="left" if inward > 0 else "right",
            va="center",
        )


def _plan_and_side(
    plan_ax: Axes | None, side_ax: Axes, result: SimulationResult, colors: Sequence[str]
) -> None:
    """Plan view and depth section of every branch with flow arrows, inlet, outlet and the geotherm."""
    net = result.network
    plan_extent = float(np.ptp(net.node_xyz[:, 1]))
    for branch_index, branch in enumerate(net.branches):
        branch_xyz = net.node_xyz[_branch_nodes(net, branch)]
        color = colors[branch_index % len(colors)]
        _draw_path(side_ax, branch_xyz[:, 0], -branch_xyz[:, 2], color, branch.name)
        if plan_ax is None:
            continue
        _draw_path(plan_ax, branch_xyz[:, 0], branch_xyz[:, 1], color, branch.name)
        if np.ptp(branch_xyz[:, 0]) > 1.0 and plan_extent > 1.0:
            middle = len(branch_xyz) // 2  # name the branch on the line instead of in a legend
            plan_ax.annotate(
                branch.name,
                (branch_xyz[middle, 0], branch_xyz[middle, 1]),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=color,
                fontweight="bold",
            )
    _mark_wellheads(side_ax, net, plan=False)
    if plan_ax is not None:
        _mark_wellheads(plan_ax, net, plan=True)
        plan_ax.set_xlabel("x [m]")
        plan_ax.set_ylabel("y [m]")
        plan_ax.set_title("plan view")
        plan_ax.margins(x=0.1, y=0.12)
    side_ax.set_xlabel("x [m]")
    side_ax.set_ylabel("depth [m]")
    side_ax.set_title("side view")
    side_ax.margins(x=0.06)
    deepest = float(-net.node_xyz[:, 2].min())
    side_ax.set_ylim(1.06 * deepest, -0.06 * deepest)
    side_ax.axhline(0, color="0.35", lw=0.9)
    _geotherm_background(side_ax, result, 1.06 * deepest)
    side_ax.grid(False)


# material colours and textures, identical in the top view and the longitudinal sketch
_MATERIALS: dict[str, tuple[str, str]] = {
    "steel": ("#5d6673", "////"),
    "cement": ("#c9c4b8", ".."),
    "insulation": ("#f1e3a0", "xx"),
    "other": ("#9a9a9a", ""),
    "cold": ("#a9cfe8", ""),
    "warm": ("#f6b9a0", ""),
}


def _material(name: str, kind: str, warm: bool = False) -> tuple[str, str]:
    """(face colour, hatch) of a layer: steel, cement, insulation, or fluid (cold down, warm up)."""
    lower_name = name.lower()
    if kind == "fluid":
        return _MATERIALS["warm" if warm else "cold"]
    if "cement" in lower_name or "grout" in lower_name:
        return _MATERIALS["cement"]
    if "insul" in lower_name or "vacuum" in lower_name:
        return _MATERIALS["insulation"]
    if any(word in lower_name for word in ("casing", "tubing", "steel", "liner", "wall")):
        return _MATERIALS["steel"]
    return _MATERIALS["other"]


def _layer_color(name: str, kind: str, warm: bool = False) -> str:
    """Face colour of a layer (see :func:`_material`)."""
    return _material(name, kind, warm)[0]


def _production_channel(well: CoaxialWell) -> str:
    """Name of the coaxial channel that carries the warm fluid up."""
    return "tube flow" if well.flow.upper() == "CXA" else "annulus flow"


def _coaxial_sketch(ax: Axes, well: CoaxialWell, net: FlowNetwork) -> None:
    """Longitudinal pipe-in-pipe sketch (radii not to scale): channels, walls, flow directions."""
    from matplotlib.patches import Rectangle

    along_hole_distance = along_hole_coordinate(net)
    total_depth = float(along_hole_distance[net.cell_downstream_node[net.branches[0].cells[-1]]])
    layers = _layers_from_config(well)["coaxial"]
    warm_channel = _production_channel(well)
    # half-widths of the sketch: equal visual width per layer, mirrored about the axis
    edges = np.arange(len(layers) + 1, dtype=float)
    rock_width = 1.5
    for side in (-1, 1):
        ax.add_patch(
            Rectangle(
                (side * edges[-1] if side > 0 else -edges[-1] - rock_width, 0),
                rock_width,
                total_depth,
                fc=ROCK_COLOR,
                ec="#cdb48f",
                hatch="..",
                lw=0,
            )
        )
    for i, (_inner_radius, _outer_radius, name, kind, _conductivity) in enumerate(layers):
        face_color, hatch = _material(name, kind, warm=name == warm_channel)
        pieces = (
            [(-edges[1], 2 * edges[1])]
            if i == 0
            else [
                (edges[i], edges[i + 1] - edges[i]),
                (-edges[i + 1], edges[i + 1] - edges[i]),
            ]
        )
        for x_left, width in pieces:
            ax.add_patch(
                Rectangle((x_left, 0), width, total_depth, fc=face_color, ec="0.25", lw=0.5, hatch=hatch)
            )
        ax.text(
            0.5 * (edges[i] + edges[i + 1]) if i else 0,
            -0.02 * total_depth,
            name,
            rotation=90,
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    annulus_layer = next(i for i, layer in enumerate(layers) if layer[2] == "annulus flow")
    annulus_x = 0.5 * (edges[annulus_layer] + edges[annulus_layer + 1])
    annulus_flows_down = well.flow.upper() == "CXA"
    arrow_style = {"arrowstyle": "-|>", "lw": 2.0, "mutation_scale": 16}
    for depth_fraction in (0.25, 0.6):
        arrow_top, arrow_bottom = depth_fraction * total_depth, (depth_fraction + 0.12) * total_depth
        for side in (-1, 1):  # annulus
            tail_y, head_y = (arrow_top, arrow_bottom) if annulus_flows_down else (arrow_bottom, arrow_top)
            ax.annotate(
                "",
                xy=(side * annulus_x, head_y),
                xytext=(side * annulus_x, tail_y),
                arrowprops=dict(color=INLET_COLOR if annulus_flows_down else OUTLET_COLOR, **arrow_style),
            )
        tail_y, head_y = (
            (arrow_bottom, arrow_top) if annulus_flows_down else (arrow_top, arrow_bottom)
        )  # tube
        ax.annotate(
            "",
            xy=(0, head_y),
            xytext=(0, tail_y),
            arrowprops=dict(color=OUTLET_COLOR if annulus_flows_down else INLET_COLOR, **arrow_style),
        )
    toe_depth = 0.96 * total_depth
    tip, tail = (
        ((0, toe_depth), (annulus_x, toe_depth))
        if annulus_flows_down
        else ((annulus_x, toe_depth), (0, toe_depth))
    )
    ax.annotate(
        "",
        xy=tip,
        xytext=tail,  # the turn at the toe: down-flowing channel into the up-flowing one
        arrowprops={"arrowstyle": "-|>", "lw": 1.3, "color": "0.25", "connectionstyle": "arc3,rad=0.3"},
    )
    ax.text(
        0,
        1.005 * total_depth,
        "toe: annulus and tube connect",
        ha="center",
        va="top",
        fontsize=8.5,
        color="0.3",
    )
    injection_channel, production_channel = ("annulus", "tube") if annulus_flows_down else ("tube", "annulus")
    ax.set_title(f"{well.flow.upper()}: down the {injection_channel}, up the {production_channel}")
    ax.set_xlim(-edges[-1] - rock_width, edges[-1] + rock_width)
    ax.set_ylim(1.05 * total_depth, -0.2 * total_depth)
    ax.set_yticks([tick for tick in ax.get_yticks() if 0 <= tick <= total_depth])  # none above ground
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("measured depth [m]")
    for side in (-1, 1):
        ax.text(
            side * (edges[-1] + 0.5 * rock_width),
            0.5 * total_depth,
            "rock",
            rotation=90,
            ha="center",
            va="center",
            fontsize=9,
            bbox={"fc": ROCK_COLOR, "ec": "none", "pad": 1.5},
        )
    ax.text(0, -0.19 * total_depth, "radii not to scale", ha="center", va="top", fontsize=8, color="0.4")


@_styled
def plot_schematic(results: Results, path: str | Path | None = None, *, engine: str | None = None) -> Figure:
    """Scheme of the AGS.

    U-loop: plan view and side view of the whole system with every lateral, flow directions, inlet
    and outlet over the undisturbed geotherm, and a to-scale top view of each wellbore build-up
    (vertical wells, laterals). Coaxial: the trajectory, a pipe-in-pipe sketch with the flow
    direction in each channel (CXA / CXC) and the top view of the build-up.
    """
    plt = _plt()
    result = _one(results, engine)
    net = result.network
    well = result.config.well
    builds = _layers_from_config(well)
    colors = _branch_colors(net)
    if isinstance(well, CoaxialWell):
        fig = plt.figure(figsize=(18, 7.6))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 0.85, 1.45], wspace=0.42)
        side_ax, sketch_ax, cross_section_ax = (fig.add_subplot(gs[0, i]) for i in range(3))
        node_x = net.node_xyz[:, 0]
        if np.ptp(node_x) < 1.0:  # vertical well: give the side view some width
            side_ax.set_xlim(node_x.min() - 200, node_x.max() + 200)
        _plan_and_side(None, side_ax, result, colors)
        side_ax.legend(loc="lower left", frameon=True)
        side_ax.set_title("trajectory (side view)")
        _coaxial_sketch(sketch_ax, well, net)
        _draw_build(
            cross_section_ax, "build-up (top view, to scale)", builds["coaxial"], **_build_options(well)
        )
    else:
        fig = plt.figure(figsize=(16, 11))
        gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.85], hspace=0.22)
        top = gs[0].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.22)
        plan_ax, side_ax = fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1])
        _plan_and_side(plan_ax, side_ax, result, colors)
        bottom = gs[1].subgridspec(1, len(builds), wspace=0.05)
        for column, (label, layers) in enumerate(builds.items()):
            _draw_build(fig.add_subplot(bottom[0, column]), f"{label}: build-up (top view, to scale)", layers)
    _header(fig, f"Closed loop: {net.topology}", subtitle=net.summary())
    return _finish(fig, path)


def _end_panels(result: SimulationResult, n_steps: int) -> list[Section]:
    """Planes of the end-of-run figure, about two thermal diffusion lengths around the wells.

    U-loops: vertical sections through the injector and the producer and a plan view of the
    laterals. Coaxial wells: the vertical plane that holds the whole well.
    """
    net = result.network
    segs = net.rock_segments
    # thermal diffusion length 2 sqrt(alpha t) at the drawn time
    length = 2.0 * float(np.sqrt(result.config.rock.diffusivity * float(result.time[n_steps - 1])))
    half_width = max(2.0 * length, 20.0 * float(segs.radius.max())) + float(segs.radius.max())
    deepest = float(min(segs.start[:, 2].min(), segs.end[:, 2].min()))
    z_range = (deepest - half_width, 0.0)
    if net.topology.startswith("u-loop"):
        wells = []
        for branch, top_node in ((net.branches[0], 0), (net.branches[-1], -1)):  # injector, producer
            top = net.node_xyz[_branch_nodes(net, branch)[top_node]]
            wells.append(
                vertical_section(
                    result,
                    top,
                    top + np.array([1.0, 0.0, 0.0]),
                    z_range,
                    half_width=half_width,
                    n=(81, 241),
                    name=f"vertical_{branch.name}",
                    title=branch.name,
                )
            )
        lateral_cells = np.concatenate([b.cells for b in net.branches if b.name.startswith("lateral")])
        lateral_nodes = np.concatenate(
            [net.cell_upstream_node[lateral_cells], net.cell_downstream_node[lateral_cells]]
        )
        points = net.node_xyz[lateral_nodes]
        (x_min, y_min), (x_max, y_max) = points[:, :2].min(0), points[:, :2].max(0)
        z_lateral = float(points[:, 2].mean())
        margin = 2.0 * half_width
        width, height = x_max - x_min + 2 * margin, y_max - y_min + 2 * margin
        plan = plan_section(
            result,
            z_lateral,
            ((x_min - margin, x_max + margin), (y_min - margin, y_max + margin)),
            (321, max(81, int(321 * height / width))),
            "plan_laterals",
            f"laterals, seen from above (depth {-z_lateral:.0f} m)",
        )
        return [wells[0], plan, wells[1]]
    ends = np.vstack([segs.start, segs.end])
    top = segs.start[0]
    far = ends[int(np.argmax(np.hypot(ends[:, 0] - top[0], ends[:, 1] - top[1])))]
    if np.hypot(far[0] - top[0], far[1] - top[1]) < half_width:  # a vertical well: zoom onto it
        return [
            vertical_section(
                result,
                top,
                top + np.array([1.0, 0.0, 0.0]),
                z_range,
                half_width=half_width,
                n=(81, 241),
                name="vertical_well",
                title="the well",
            )
        ]
    return [
        vertical_section(
            result, top, far, z_range, n=(321, 241), name="side_well", title="the well, side view"
        )
    ]


def _change_bounds(span: float) -> list[float]:
    """Colour-band edges [K] for a temperature change up to +-span: +-1, 2, 5, 10, 20, ..."""
    nice = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]
    top_level = next((level for level in nice if level >= span), nice[-1])
    positive = [level for level in nice if level <= top_level]
    return [-level for level in reversed(positive)] + positive


@_styled
def plot_rock_temperature(
    results: Results,
    path: str | Path | None = None,
    *,
    step: int | None = None,
    engine: str | None = None,
) -> Figure:
    """Change of the rock temperature around the wells at the end of the run (or after ``step`` steps).

    The counterpart of the side view in :func:`plot_schematic`, which shows the undisturbed rock.
    U-loops: vertical sections through the injector and the producer and a plan view of the
    laterals; coaxial wells: the vertical plane of the well. The heated or cooled zone is only tens
    of metres wide, so the sections of single wells are zoomed onto them, with a stretched
    horizontal axis.
    """
    plt = _plt()
    from matplotlib.colors import BoundaryNorm

    result = _one(results, engine)
    n_steps = int(result.time.size) if step is None else int(step)
    if not 1 <= n_steps <= result.time.size:
        raise ValueError(f"step must be between 1 and {result.time.size}, got {step}")
    panels = _end_panels(result, n_steps)
    changes = [
        evaluate_section(result, section, n_steps)
        - result.config.rock.initial_temperature(section.points()[:, 2]).reshape(section.shape)
        for section in panels
    ]
    # colour bands up to the largest change at the borehole wall; the field just outside a borehole
    # can locally exceed it and is clipped
    wall_change = result.rock_wall_temperature[n_steps - 1] - result.config.rock.initial_temperature(
        result.network.rock_segments.midpoint[:, 2]
    )
    norm = BoundaryNorm(_change_bounds(float(np.max(np.abs(wall_change)))), ncolors=256, extend="both")
    widths = [1.0 if section.name.startswith("vertical") else 2.6 for section in panels]
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(3.0 + 3.6 * sum(widths), 7.4),
        squeeze=False,
        gridspec_kw={"width_ratios": widths, "wspace": 0.35},
    )
    image = None
    for ax, section, change in zip(axes[0], panels, changes):
        grid_u, grid_v = section.mesh()
        vertical = not section.name.startswith("plan")
        image = ax.pcolormesh(
            grid_u,
            -grid_v if vertical else grid_v,  # vertical planes: depth downwards
            change,
            cmap="RdBu_r",
            norm=norm,
            shading="auto",
            rasterized=True,
        )
        for overlay_u, overlay_v in section.overlay:
            ax.plot(overlay_u, [-v for v in overlay_v] if vertical else overlay_v, color="0.25", lw=0.6)
        ax.set_xlim(float(section.u_coordinates.min()), float(section.u_coordinates.max()))
        ax.grid(False)
        ax.set_title(section.title)
        if vertical:
            ax.set_ylim(float(-section.v_coordinates.min()), float(-section.v_coordinates.max()))
            ax.set_ylabel("depth [m]")
            zoomed = section.name.startswith("vertical")
            ax.set_xlabel("distance from the well [m]" if zoomed else "horizontal distance [m]")
        else:
            ax.set_ylim(float(section.v_coordinates.min()), float(section.v_coordinates.max()))
            ax.set_aspect("equal")
            ax.set_xlabel("x [m]")
            ax.set_ylabel("y [m]")
    _header(
        fig,
        f"Rock temperature after {_time_label(float(result.time[n_steps - 1]))}: {result.network.topology}",
        subtitle="change from the undisturbed rock (blue: cooled, red: heated)"
        + (
            "; the sections through single wells are zoomed onto them, with a stretched horizontal axis"
            if any(section.name.startswith("vertical") for section in panels)
            else ""
        ),
    )
    if image is not None:
        colorbar = fig.colorbar(image, ax=list(axes[0]), shrink=0.85, pad=0.02, ticks=norm.boundaries)
        colorbar.set_label("rock temperature - undisturbed rock [K]")
        colorbar.outline.set_visible(False)
    return _finish(fig, path)


def _layers_from_config(well: CoaxialWell | MultilateralULoop | FlowNetwork) -> dict[str, list[Layer]]:
    """Radial build-up [(inner radius, outer radius, name, kind, conductivity)] from the axis outwards."""
    out: list[Layer] = []
    if isinstance(well, CoaxialWell):
        out.append((0.0, well.tube_inner_radius, "tube flow", "fluid", None))
        radius = well.tube_inner_radius
        for layer in well.tube_layers:
            out.append(
                (radius, radius + layer.thickness, layer.name or "tube wall", "solid", layer.conductivity)
            )
            radius += layer.thickness
        out.append((radius, well.annulus_outer_radius, "annulus flow", "fluid", None))
        radius = well.annulus_outer_radius
        for layer in well.outer_layers:
            out.append((radius, radius + layer.thickness, layer.name or "layer", "solid", layer.conductivity))
            radius += layer.thickness
        return {"coaxial": out}
    if isinstance(well, MultilateralULoop):
        builds: dict[str, list[Layer]] = {}
        depth_range = well.producer_section_depths
        producer_label = (
            "producer" if depth_range is None else f"producer {depth_range[0]:g}-{depth_range[1]:g} m"
        )
        sections: tuple[tuple[str, WellSection], ...] = (
            (
                ("injector" if depth_range is None else "injector / producer", well.vertical_section),
                (producer_label, well.producer_section),
            )
            if well.producer_section is not None
            else (("injector / producer", well.vertical_section),)
        )
        for label, section in sections + (("laterals", well.lateral_section),):
            section_layers: list[Layer] = [(0.0, section.inner_radius, "flow", "fluid", None)]
            radius = section.inner_radius
            for layer in section.layers:
                section_layers.append(
                    (radius, radius + layer.thickness, layer.name or "layer", "solid", layer.conductivity)
                )
                radius += layer.thickness
            builds[label] = section_layers
        return builds
    return {}


def _build_options(well: CoaxialWell | MultilateralULoop | FlowNetwork) -> dict[str, Any]:
    """Keyword arguments of :func:`_draw_build` for ``well``: coaxial channels get colours and flow marks."""
    if not isinstance(well, CoaxialWell):
        return {}
    annulus_down = well.flow.upper() == "CXA"
    return {
        "warm_channel": _production_channel(well),
        "flow_down": {"tube flow": not annulus_down, "annulus flow": annulus_down},
    }


def _draw_rings(
    ax: Axes, layers: Sequence[Layer], warm_channel: str | None, flow_down: Mapping[str, bool] | None
) -> None:
    """Rock, layers and flow-direction marks of a build-up, seen from above (to scale)."""
    from matplotlib.patches import Circle

    rock_face_radius = layers[-1][1]
    ax.add_patch(
        Circle((0, 0), 1.45 * rock_face_radius, fc=ROCK_COLOR, ec="#cdb48f", hatch="..", lw=0, zorder=0)
    )
    for _inner_radius, outer_radius, name, kind, _conductivity in reversed(layers):
        face_color, hatch = _material(name, kind, warm=name == warm_channel)
        ax.add_patch(Circle((0, 0), outer_radius, fc=face_color, ec="0.2", lw=0.6, hatch=hatch))
    for inner_radius, outer_radius, name, _kind, _conductivity in layers:
        if not flow_down or name not in flow_down:
            continue
        middle = 0.5 * (inner_radius + outer_radius)
        angles = np.radians([45, 135, 225, 315])
        points = (
            [(0.0, 0.0)] if inner_radius == 0 else list(zip(middle * np.cos(angles), middle * np.sin(angles)))
        )
        for x, y in points:  # into the page (down): a cross; out of it (up): a dot
            ax.plot(x, y, "o", ms=11, mfc="white", mec="0.15", mew=1.0, zorder=6)
            ax.plot(
                x,
                y,
                "x" if flow_down[name] else ".",
                ms=7 if flow_down[name] else 6,
                color="0.15",
                mew=1.4,
                zorder=7,
            )
    if flow_down:
        ax.text(
            0,
            1.55 * rock_face_radius,
            "\N{CIRCLED TIMES} flow down    \N{CIRCLED DOT OPERATOR} flow up",
            ha="center",
            va="bottom",
            fontsize=9,
            color="0.25",
        )


def _layer_detail(inner_radius: float, outer_radius: float, kind: str, conductivity: float | None) -> str:
    """Radii, thickness and conductivity of a layer, as written in the layer table."""
    if kind == "rock":
        return f"from {inner_radius * 1e3:.0f} mm"
    detail = f"{inner_radius * 1e3:.0f}-{outer_radius * 1e3:.0f} mm"
    if kind == "solid":
        detail += f", {(outer_radius - inner_radius) * 1e3:.0f} mm thick"
        if conductivity is not None:
            detail += f", k = {conductivity:g} W/m/K"
    return detail


def _draw_layer_table(ax: Axes, layers: Sequence[Layer], warm_channel: str | None) -> float:
    """Table of the layers to the right of the rings, inner layer first, with a leader to each ring.

    Returns the height of the table's first row above the centre, to size the axes.
    """
    from matplotlib.patches import Rectangle

    rock_face_radius = layers[-1][1]
    table_x, swatch = 1.75 * rock_face_radius, 0.22 * rock_face_radius
    rows = list(layers) + [(rock_face_radius, np.inf, "rock", "rock", None)]
    row_height = 0.5 * rock_face_radius
    first_row_y = 0.5 * (len(rows) - 1) * row_height
    for i, (inner_radius, outer_radius, name, kind, conductivity) in enumerate(rows):
        row_y = first_row_y - i * row_height
        if kind == "rock":
            face_color, hatch, edge = ROCK_COLOR, "..", "#cdb48f"
        else:
            (face_color, hatch), edge = _material(name, kind, warm=name == warm_channel), "0.2"
            angle = np.radians(70 - 140 * i / max(len(rows) - 2, 1))  # leaders fan out and never cross
            anchor = 0.5 * (inner_radius + outer_radius) * np.array([np.cos(angle), np.sin(angle)])
            ax.plot(
                [anchor[0], table_x - 0.06 * rock_face_radius],
                [anchor[1], row_y],
                color="0.3",
                lw=0.5,
                zorder=5,
            )
            ax.plot(*anchor, "o", ms=2.5, color="0.15", zorder=6)
        ax.add_patch(
            Rectangle(
                (table_x, row_y - 0.5 * swatch), swatch, swatch, fc=face_color, ec=edge, lw=0.6, hatch=hatch
            )
        )
        text_x = table_x + 1.4 * swatch
        ax.text(text_x, row_y + 0.02 * rock_face_radius, name, fontsize=9.5, fontweight="bold", va="bottom")
        ax.text(
            text_x,
            row_y - 0.02 * rock_face_radius,
            _layer_detail(inner_radius, outer_radius, kind, conductivity),
            fontsize=8.5,
            color="0.3",
            va="top",
        )
    return first_row_y


def _draw_diameter(ax: Axes, rock_face_radius: float) -> None:
    """Dimension line of the borehole diameter below the rings."""
    dimension_y = -1.62 * rock_face_radius
    ax.annotate(
        "",
        xy=(rock_face_radius, dimension_y),
        xytext=(-rock_face_radius, dimension_y),
        arrowprops={"arrowstyle": "<|-|>", "lw": 0.8, "color": "0.2", "shrinkA": 0, "shrinkB": 0},
    )
    for side in (-1, 1):
        ax.plot(
            [side * rock_face_radius] * 2,
            [dimension_y - 0.05 * rock_face_radius, -0.98 * rock_face_radius],
            color="0.45",
            lw=0.5,
            ls=":",
        )
    ax.text(
        0,
        dimension_y - 0.07 * rock_face_radius,
        f"borehole diameter {2 * rock_face_radius * 1e3:.0f} mm",
        ha="center",
        va="top",
        fontsize=9,
    )


def _draw_build(
    ax: Axes,
    title: str,
    layers: Sequence[Layer],
    *,
    warm_channel: str | None = None,
    flow_down: Mapping[str, bool] | None = None,
) -> None:
    """Top view of one radial build-up, to scale, with a table of the layers to its right.

    ``warm_channel`` names the fluid layer that carries the warm production flow (coloured red);
    ``flow_down`` marks the flow direction of the named fluid layers: down (into the page) or up.
    """
    rock_face_radius = layers[-1][1]
    _draw_rings(ax, layers, warm_channel, flow_down)
    first_row_y = _draw_layer_table(ax, layers, warm_channel)
    _draw_diameter(ax, rock_face_radius)
    ax.set_xlim(-1.5 * rock_face_radius, 4.7 * rock_face_radius)
    ax.set_ylim(
        min(-1.95 * rock_face_radius, -first_row_y - 0.35 * rock_face_radius),
        max(1.8 * rock_face_radius, first_row_y + 0.35 * rock_face_radius),
    )
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title.replace(": build-up", ": open hole") if len(layers) == 1 else title)


@_styled
def plot_wellbore_build(
    results: Results, path: str | Path | None = None, *, engine: str | None = None
) -> Figure | None:
    """Top view, to scale, of each radial build-up with the radii, thicknesses and conductivities.

    Layers: flow channels, tubing, insulation, casing, cement and the rock around them.
    """
    plt = _plt()
    result = _one(results, engine)
    well = result.config.well
    builds = _layers_from_config(well)
    if not builds:
        return None
    fig, axes = plt.subplots(1, len(builds), figsize=(7.2 * len(builds), 5.2), squeeze=False)
    for ax, (label, layers) in zip(axes[0], builds.items()):
        _draw_build(ax, f"{label}: build-up (top view, to scale)", layers, **_build_options(well))
    fig.tight_layout()
    return _finish(fig, path)


# ---------------------------------------------------------------------------
# wellhead and loop performance
# ---------------------------------------------------------------------------


def _wellhead_series(
    ax: Sequence[Axes],
    result: SimulationResult,
    name: str,
    style: tuple[str, str | None],
    several: bool,
    scales: tuple[float, float],
) -> None:
    """Draw one result in the first six wellhead panels; ``scales``: time unit [s], energy unit [MWh]."""
    line_style, color = style
    time = result.time / scales[0]

    def label(base: str) -> str:
        return _series_label(base, name, several)

    ax[0].plot(
        time, result.outlet_temperature, line_style, color=color or OUTLET_COLOR, label=label("outlet")
    )
    ax[1].plot(
        time, result.outlet_pressure / 1e5, line_style, color=color or OUTLET_COLOR, label=label("outlet")
    )
    ax[2].plot(
        time,
        result.fluid_heat_flow / 1e6,
        line_style,
        color=color or "#c44e00",
        label=label("produced, $\\dot{m}\\,\\Delta h$"),
    )
    ax[2].plot(
        time,
        result.rock_heat_flow / 1e6,
        "--",
        color=color or "0.15",
        lw=0.9,
        label=label("rock \N{RIGHTWARDS ARROW} fluid"),
    )
    pressure_difference = (result.outlet_pressure - result.inlet_pressure) / 1e5
    ax[3].plot(
        time, pressure_difference, line_style, color=color or "#6a3d9a", label=name if several else None
    )
    cumulative_energy = np.cumsum(result.rock_heat_flow * result.step_length) / 3.6e9 / scales[1]
    ax[4].plot(time, cumulative_energy, line_style, color=color or "#8c510a", label=name if several else None)
    ax[5].plot(time, result.mass_flow, line_style, color=color or "0.2", label=name if several else None)


def _lateral_shares(ax: Axes, result: SimulationResult, time_scale: float) -> None:
    """Share of the flow [%] in each parallel lateral over time."""
    names = [b.name for b in result.network.branches]
    parallel = [i for group in result.network.parallel_groups().values() for i in group]
    for j, branch_index in enumerate(parallel):
        ax.plot(
            result.time / time_scale,
            result.branch_fractions[:, branch_index] * 100,
            ["-", "--", ":", "-."][j % 4],
            color=_LATERAL_COLORS[j % len(_LATERAL_COLORS)],
            lw=1.4,
            label=names[branch_index],
        )
    ax.legend(loc="best", ncol=min(4, len(parallel)))


@_styled
def plot_wellhead(results: Results, path: str | Path | None = None) -> Figure:
    """Wellhead conditions and loop performance; several results are overlaid.

    Temperature and pressure at the inlet and outlet, thermal power, the thermosiphon pressure
    difference, the cumulative energy from the rock and the mass flow; with parallel laterals, also
    the share of the flow in each lateral. A result is named in the labels only when several are
    drawn.
    """
    plt = _plt()
    results_by_engine = _as_mapping(results)
    several = len(results_by_engine) > 1
    ref = next(iter(results_by_engine.values()))
    time_scale, time_label = _time_axis(ref)
    groups = any(result.network.parallel_groups() for result in results_by_engine.values())
    energy_factor, energy_unit = _energy_unit(
        float(np.sum(result.rock_heat_flow * result.step_length) / 3.6e9)
        for result in results_by_engine.values()
    )
    rows = 4 if groups else 3
    fig = plt.figure(figsize=(14, 3.0 * rows + 0.8))
    grid = fig.add_gridspec(rows, 2, hspace=0.42, wspace=0.16)
    ax = [fig.add_subplot(grid[i // 2, i % 2]) for i in range(6)]
    for panel in ax[1:]:
        panel.sharex(ax[0])
    for k, (name, result) in enumerate(results_by_engine.items()):
        style = _style(name, k) if several else ("-", None)
        _wellhead_series(ax, result, name, style, several, (time_scale, energy_factor))
    inlet_color = "0.55" if several else INLET_COLOR  # several results: keep the colours for them
    ax[0].plot(ref.time / time_scale, ref.inlet_temperature, color=inlet_color, lw=1.2, label="inlet")
    ax[1].plot(ref.time / time_scale, ref.inlet_pressure / 1e5, color=inlet_color, lw=1.2, label="inlet")
    titles = [
        "wellhead temperature [\N{DEGREE SIGN}C]",
        "wellhead pressure [bar]",
        "thermal power [MW]",
        "thermosiphon: outlet - inlet pressure [bar]",
        f"cumulative energy from the rock [{energy_unit}] (< 0: stored)",
        "mass flow [kg/s]",
    ]
    for panel, panel_title in zip(ax, titles):
        panel.set_title(panel_title)
        _shade_periods(panel, ref, label=panel in ax[:2], time_scale=time_scale)
        if panel.get_legend_handles_labels()[0]:
            panel.legend(loc="best")
        panel.tick_params(labelbottom=False)
    for panel in (ax[2], ax[3], ax[4]):
        panel.axhline(0, color="0.2", lw=0.7)
    mass_flow_peak = max(float(np.max(result.mass_flow)) for result in results_by_engine.values())
    ax[5].set_ylim(0, 1.2 * mass_flow_peak if mass_flow_peak > 0 else 1.0)
    if groups:  # the result with laterals, on a full-width bottom row
        ax.append(fig.add_subplot(grid[3, :], sharex=ax[0]))
        with_laterals = next(r for r in results_by_engine.values() if r.network.parallel_groups())
        _lateral_shares(ax[6], with_laterals, time_scale)
        ax[6].set_title("flow share of each lateral [%]")
        _shade_periods(ax[6], ref, time_scale=time_scale)
    for panel in ax[6:] if groups else ax[4:6]:  # the bottom row
        panel.tick_params(labelbottom=True)
        panel.set_xlabel(time_label)
    ax[0].set_xlim(0, max(float(result.time[-1]) for result in results_by_engine.values()) / time_scale)
    topologies = dict.fromkeys(result.network.topology for result in results_by_engine.values())
    title = " vs ".join(results_by_engine) if several else " vs ".join(topologies)
    _header(fig, f"Wellhead conditions: {title}")
    return _finish(fig, path)


@_styled
def plot_energy(results: Results, path: str | Path | None = None, *, engine: str | None = None) -> Figure:
    """Energy exchanged with the rock (stored < 0 < extracted) and the recovery ratio.

    One bar per period name (periods with the same name are summed). A run longer than two years
    whose periods all have the same name is split into one bar per year instead; a remainder
    shorter than three weeks after the last full year is added to that year.
    """
    plt = _plt()
    result = _one(results, engine)
    energy_per_step = result.rock_heat_flow * result.step_length / 3.6e9  # MWh
    names = list(dict.fromkeys(result.period_names))
    if len(names) == 1 and result.time[-1] > 2 * YEAR:
        # power is constant within a step, so the cumulative energy is linear between step ends
        step_ends = np.concatenate([[result.time[0] - result.step_length[0]], result.time])
        cumulative = np.concatenate([[0.0], np.cumsum(energy_per_step)])
        boundaries = np.append(np.arange(0.0, step_ends[-1] - 21 * DAY, YEAR), step_ends[-1])
        energy_mwh = [float(e) for e in np.diff(np.interp(boundaries, step_ends, cumulative))]
        labels = [f"year {year + 1}" for year in range(len(energy_mwh))]
        subtitle = f"{names[0]}, per year"
    else:
        name_index = np.array([names.index(name) for name in result.period_names])[result.period]
        labels = names
        energy_mwh = [float(np.sum(energy_per_step[name_index == i])) for i in range(len(names))]
        subtitle = "per period" if len(names) > 1 else names[0]
    factor, unit = _energy_unit(energy_mwh)
    energy = [value / factor for value in energy_mwh]
    fig, ax = plt.subplots(figsize=(max(0.75 * len(energy) + 3.5, 6.5), 4.4))
    bar_colors = [INLET_COLOR if value < 0 else OUTLET_COLOR for value in energy]
    ax.bar(labels, energy, color=bar_colors, width=0.7, edgecolor="white", lw=0.8)
    for i, value in enumerate(energy):
        ax.annotate(
            _number(value),
            (i, value),
            textcoords="offset points",
            xytext=(0, 3 if value >= 0 else -3),
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=8.5,
        )
    ax.axhline(0, color="0.2", lw=0.8)
    stored = -sum(value for value in energy if value < 0)
    recovered = sum(value for value in energy if value > 0)
    if stored > 0:
        title = (
            f"stored {_number(stored)} {unit}, extracted {_number(recovered)} {unit} "
            f"(recovery ratio {recovered / stored:.2f})"
        )
    else:
        title = f"extracted {_number(recovered)} {unit} in total"
    ax.set_title(f"Energy from the rock, {subtitle}: {title}", fontsize=10.5)
    ax.set_ylabel(f"energy from the rock [{unit}]")
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.12)
    if len(labels) > 6 or max(len(label) for label in labels) > 10:
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    return _finish(fig, path)


# ---------------------------------------------------------------------------
# along-hole and well profiles
# ---------------------------------------------------------------------------


def _time_colors(n: int) -> list[Any]:
    """One colour per snapshot time, from early (dark) to late (light)."""
    cmap = _plt().get_cmap("viridis")
    return [cmap(0.1 + 0.75 * k / max(n - 1, 1)) for k in range(n)]


Times: TypeAlias = "str | Sequence[float | str]"


def _requested_label(value: float | str) -> str:
    """A requested time as written for people: ``"6 months"``, ``"21 days"``."""
    if isinstance(value, str):
        parts = value.strip().lower().split()
        if len(parts) == 2:
            number, unit = float(parts[0]), parts[1].removesuffix("s")
            if unit in TIME_UNITS:
                return f"{number:g} {unit}" + ("" if number == 1 else "s")
    return _time_label(parse_time(value))


def snapshot_times(
    results: Results, times: Times = "auto", engine: str | None = None, max_times: int = 6
) -> list[tuple[int, str]]:
    """``(completed steps, label)`` of the times drawn in the profile and section figures.

    ``times``: "auto" (1 day, 1 month, 6 months, 1 year and 10 years, as far as the run goes, and
    its end), "period_ends" (at most ``max_times``), "end", or a list of times: numbers of days or
    texts such as "6 months". Each time is taken at the nearest time step; it keeps its own name
    when that step lies within 5 % of it and inside the run, else the step's own time names it.
    Times after the end of the run are left out.
    """
    result = _one(results, engine)
    time, n_steps = result.time, int(result.time.size)
    end_time = float(time[-1])
    if isinstance(times, str) and times in ("end", "period_ends"):
        steps = section_steps(result, times, max_times=max_times)
        return [(step, _time_label(float(time[step - 1]))) for step in steps]
    if isinstance(times, str) and times == "auto":
        requested: list[float | str] = [t for t in DEFAULT_TIMES if parse_time(t) <= 1.05 * end_time]
        add_end = True
    else:
        requested = [times] if isinstance(times, str) else list(times)
        add_end = False
    picks: dict[int, tuple[float, str]] = {}  # step -> (relative distance to the request, label)
    for value in requested:
        target = parse_time(value)
        if target > 1.05 * end_time:
            continue
        step = int(np.argmin(np.abs(time - target))) + 1
        actual = float(time[step - 1])
        distance = abs(actual - target) / target
        close = distance <= 0.05 and target <= end_time * (1 + 1e-9)
        label = _requested_label(value) if close else _time_label(actual)
        if step not in picks or distance < picks[step][0]:  # the closest request names a shared step
            picks[step] = (distance, label)
    if add_end or not picks:
        picks.setdefault(n_steps, (0.0, _time_label(end_time)))
    return sorted((step, label) for step, (_, label) in picks.items())


def _snapshots(
    result: SimulationResult, steps: Sequence[int] | None, times: Times, max_times: int = 6
) -> list[tuple[int, str]]:
    """``(step, legend label)`` for ``steps`` if given, else for ``times``; with the period name."""
    picks = (
        [(int(step), _time_label(float(result.time[int(step) - 1]))) for step in steps]
        if steps is not None
        else snapshot_times(result, times, max_times=max_times)
    )
    return [(step, f"{label}{_period_note(result, step)}") for step, label in picks]


@_styled
def plot_profiles(
    results: Results,
    path: str | Path | None = None,
    *,
    steps: Sequence[int] | None = None,
    times: Times = "auto",
    engine: str | None = None,
) -> Figure:
    """Fluid T, rock-wall T, geotherm, heat flux and pressure along the hole at several times.

    ``times`` as in :func:`snapshot_times` (default: 1 day, 1 month, 6 months, 1 year, 10 years and
    the end of the run); ``steps`` (completed time steps) instead of ``times``.
    """
    plt = _plt()
    from matplotlib.lines import Line2D

    result = _one(results, engine)
    net = result.network
    along_hole_distance = along_hole_coordinate(net)
    element_along_hole = _element_along_hole(net, along_hole_distance)
    order = np.argsort(element_along_hole)
    snapshots = _snapshots(result, steps, times)
    steps = [step for step, _ in snapshots]
    is_coaxial = net.topology.startswith("coaxial")
    xlabel = "measured depth [m]" if is_coaxial else "distance along the flow path [m]"
    geotherm_temperature = result.config.rock.initial_temperature(net.rock_segments.midpoint[:, 2])
    fig, axes = plt.subplots(3, 1, figsize=(12, 10.5), sharex=True, gridspec_kw={"hspace": 0.18})
    colors = _time_colors(len(steps))
    if not is_coaxial:  # name the stretches of the flow path: injector, laterals, producer
        stretches: dict[str, list[float]] = {}
        for branch in net.branches:
            distances = along_hole_distance[_branch_nodes(net, branch)]
            key = "laterals" if branch.name.startswith("lateral") else branch.name
            low, high = stretches.get(key, [np.inf, -np.inf])
            stretches[key] = [min(low, float(distances.min())), max(high, float(distances.max()))]
        for index, (name, (start, end)) in enumerate(stretches.items()):
            for panel in axes:
                if index % 2 == 1:
                    panel.axvspan(start, end, color="0.94", zorder=0, lw=0)
            axes[0].text(
                0.5 * (start + end),
                1.01,
                name,
                transform=axes[0].get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=9,
                color="0.3",
            )
    for k, step in enumerate(steps):
        color = colors[k]
        node_temperature, node_pressure = result.node_temperature[step - 1], result.node_pressure[step - 1]
        for branch_index, branch in enumerate(net.branches):
            nodes = _branch_nodes(net, branch)
            line_style = "-" if (not is_coaxial or branch_index == 0) else "--"
            axes[0].plot(along_hole_distance[nodes], node_temperature[nodes], line_style, color=color)
            axes[2].plot(
                along_hole_distance[nodes], node_pressure[nodes] / 1e5, line_style, color=color, lw=1.4
            )
        axes[0].plot(
            element_along_hole[order], result.rock_wall_temperature[step - 1][order], ":", color=color, lw=1.4
        )
        axes[1].plot(
            element_along_hole[order], result.rock_heat_flux[step - 1][order], "-", color=color, lw=1.4
        )
    axes[0].plot(element_along_hole[order], geotherm_temperature[order], color="0.45", lw=1.2, ls="-.")
    axes[0].set_ylabel("temperature [\N{DEGREE SIGN}C]")
    axes[1].set_ylabel("heat flux rock \N{RIGHTWARDS ARROW} fluid [W/m]")
    axes[1].axhline(0, color="0.2", lw=0.7)
    axes[2].set_ylabel("pressure [bar]")
    axes[2].set_xlabel(xlabel)
    axes[0].set_xlim(0, float(along_hole_distance.max()))
    handles = [Line2D([], [], color=color, lw=2.2) for color in colors]
    labels = [label for _, label in snapshots]
    handles += [Line2D([], [], color="0.2", ls="-")]
    labels += [f"(solid line) fluid, {net.branches[0].name}" if is_coaxial else "(solid line) fluid"]
    if is_coaxial:
        handles += [Line2D([], [], color="0.2", ls="--")]
        labels += [f"(dashed line) fluid, {net.branches[1].name}"]
    handles += [Line2D([], [], color="0.2", ls=":"), Line2D([], [], color="0.45", ls="-.")]
    labels += ["(dotted line) rock wall", "(dash-dot line) undisturbed rock"]
    _header(fig, f"Along-hole profiles: {net.topology}", handles=handles, labels=labels)
    return _finish(fig, path)


def _time_label(time: float) -> str:
    """Elapsed time in the largest sensible unit, e.g. ``3.8 days`` or ``10 years``."""
    days = time / DAY
    if days >= 365.25:
        value, unit = days / 365.25, "year"
    elif days >= 1:
        value, unit = days, "day"
    else:
        value, unit = days * 24, "hour"
    text = f"{value:.3g}"
    return f"{text} {unit}" + ("" if text == "1" else "s")


def _period_note(result: SimulationResult, step: int) -> str:
    """`` (period name)`` when the run has several periods, else nothing."""
    if len(set(result.period_names)) < 2:
        return ""
    return f" ({result.period_names[result.period[step - 1]]})"


@_styled
def plot_well_profiles(
    results: Results,
    path: str | Path | None = None,
    *,
    steps: Sequence[int] | None = None,
    times: Times = "auto",
    engine: str | None = None,
) -> Figure:
    """Pressure and temperature of the injection and production wells versus depth, and along every lateral.

    Top row: injector (solid, down) and producer (dashed, up) against true vertical depth, with the
    undisturbed geotherm. Bottom row (U-loops): the laterals against the distance from the injector
    toe, one line style per lateral, labelled with its share of the flow. Coaxial wells: the down- and
    up-flowing channels against measured depth. Colours mark the times (``times`` or ``steps`` as in
    :func:`plot_profiles`); one legend at the top names them.
    """
    plt = _plt()
    from matplotlib.lines import Line2D

    result = _one(results, engine)
    net = result.network
    snapshots = _snapshots(result, steps, times)
    steps = [step for step, _ in snapshots]
    is_coaxial = net.topology.startswith("coaxial")
    along_hole_distance = along_hole_coordinate(net)
    wells = [b for b in net.branches if not b.name.startswith("lateral")]
    laterals = [(index, b) for index, b in enumerate(net.branches) if b.name.startswith("lateral")]
    rows = 2 if laterals else 1
    fig, axes = plt.subplots(
        rows, 2, figsize=(13, 5.0 * rows + 0.9), squeeze=False, gridspec_kw={"hspace": 0.3, "wspace": 0.18}
    )
    colors = _time_colors(len(steps))
    depth = -net.node_xyz[:, 2]
    first_well_nodes = _branch_nodes(net, wells[0])  # undisturbed geotherm along the first well
    axes[0, 0].plot(
        result.config.rock.initial_temperature(net.node_xyz[first_well_nodes, 2]),
        along_hole_distance[first_well_nodes] if is_coaxial else depth[first_well_nodes],
        color="0.45",
        lw=1.2,
        ls="-.",
    )
    lateral_styles = ["-", "--", ":", "-."]
    lateral_share: dict[str, float] = {}
    for k, step in enumerate(steps):
        color = colors[k]
        node_temperature = result.node_temperature[step - 1]
        node_pressure_bar = result.node_pressure[step - 1] / 1e5
        for well_index, well in enumerate(wells):
            well_nodes = _branch_nodes(net, well)
            vertical_position = along_hole_distance[well_nodes] if is_coaxial else depth[well_nodes]
            line_style = "-" if well_index == 0 else "--"
            axes[0, 0].plot(node_temperature[well_nodes], vertical_position, line_style, color=color)
            axes[0, 1].plot(node_pressure_bar[well_nodes], vertical_position, line_style, color=color)
        for j, (branch_index, lateral) in enumerate(laterals):
            lateral_nodes = _branch_nodes(net, lateral)
            distance_from_toe = np.concatenate([[0.0], np.cumsum(net.cell_length[lateral.cells])])
            line_props = {"color": color, "lw": 1.3, "ls": lateral_styles[j % 4]}
            axes[1, 0].plot(distance_from_toe, node_temperature[lateral_nodes], **line_props)
            axes[1, 1].plot(distance_from_toe, node_pressure_bar[lateral_nodes], **line_props)
            lateral_share[lateral.name] = float(result.branch_fractions[step - 1, branch_index] * 100)
    names = [b.name for b in wells]
    depth_label = "measured depth [m]" if is_coaxial else "depth [m]"
    for ax, x_label in ((axes[0, 0], "temperature [\N{DEGREE SIGN}C]"), (axes[0, 1], "pressure [bar]")):
        ax.set_xlabel(x_label)
        ax.set_ylabel(depth_label)
        ax.invert_yaxis()
    axes[0, 0].set_title("temperature")
    axes[0, 1].set_title("pressure")
    if laterals:
        for ax, y_label in ((axes[1, 0], "temperature [\N{DEGREE SIGN}C]"), (axes[1, 1], "pressure [bar]")):
            ax.set_xlabel("distance along the lateral from the injector toe [m]")
            ax.set_ylabel(y_label)
        axes[1, 0].set_title("laterals: temperature")
        axes[1, 1].set_title("laterals: pressure")
        fig.legend(  # below the laterals panels, where it covers no line
            [Line2D([], [], color="0.2", ls=lateral_styles[j % 4]) for j in range(len(laterals))],
            [
                f"({['solid', 'dashed', 'dotted', 'dash-dot'][j % 4]} line) {name}: {share:.0f} % of the flow"
                for j, (name, share) in enumerate(lateral_share.items())
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=min(4, len(laterals)),
            frameon=False,
        )
        fig.subplots_adjust(bottom=0.1)
    handles = [Line2D([], [], color=color, lw=2.2) for color in colors]
    labels = [label for _, label in snapshots]
    handles += [
        Line2D([], [], color="0.2", ls="-"),
        Line2D([], [], color="0.2", ls="--"),
        Line2D([], [], color="0.45", ls="-."),
    ]
    labels += [
        f"(solid line) {names[0]}",
        f"(dashed line) {names[1] if len(names) > 1 else 'return'}",
        "(dash-dot line) undisturbed rock",
    ]
    _header(fig, f"Well profiles: {net.topology}", handles=handles, labels=labels)
    return _finish(fig, path)


@_styled
def plot_reference_comparison(
    results: Results,
    reference: Mapping[str, Any],
    path: str | Path | None = None,
    *,
    label: str = "reference",
    engine: str | None = None,
) -> Figure:
    """Production temperature of CLG-SAM (line) against one or more reference models (markers).

    ``reference``: ``{"time_s": [...], "outlet_temperature_C": [...]}``, or several as ``{label: {...}, ...}``
    (e.g. ``{"NREL SBT v1": ref1, "NREL SBT v2": ref2}`` from ``validation/compare_with_nrel_sbt.py``).
    The lower panel shows CLG-SAM minus each reference at the reference times.
    """
    plt = _plt()
    result = _one(results, engine)
    refs: dict[str, Any] = {label: reference} if "time_s" in reference else dict(reference)
    time, outlet_temperature = result.time, result.outlet_temperature
    fig, (ax, difference_ax) = plt.subplots(
        2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]}
    )
    min_time = min(
        [time[0]]
        + [float(np.min(np.asarray(r["time_s"])[np.asarray(r["time_s"]) > 0])) for r in refs.values()]
    )
    log_time_axis = time[-1] / max(min_time, 1.0) > 300
    time_scale, time_unit = (365.25 * DAY, "years") if time[-1] > 2 * 365.25 * DAY else (DAY, "days")
    ax.plot(
        time / time_scale,
        outlet_temperature,
        "-",
        color="#1f77b4",
        lw=2.0,
        label="CLG-SAM",
        zorder=2,
    )
    ax.plot(
        time / time_scale,
        result.inlet_temperature,
        color=INLET_COLOR,
        lw=1,
        ls="--",
        label="injection temperature",
    )
    markers = [("o", "k"), ("s", "#d62728"), ("^", "#2ca02c"), ("D", "#9467bd")]
    notes: list[str] = []
    for k, (reference_label, ref) in enumerate(refs.items()):
        reference_time = np.asarray(ref["time_s"], dtype=float)
        reference_outlet_temperature = np.asarray(ref["outlet_temperature_C"], dtype=float)
        marker, marker_color = markers[k % len(markers)]
        ax.plot(
            reference_time / time_scale,
            reference_outlet_temperature,
            marker,
            ms=4.5,
            mfc="none",
            mec=marker_color,
            mew=1.0,
            label=reference_label,
            zorder=3,
        )
        inside = (reference_time >= time[0]) & (reference_time <= time[-1])
        difference = (
            np.interp(reference_time[inside], time, outlet_temperature) - reference_outlet_temperature[inside]
        )
        difference_ax.plot(
            reference_time[inside] / time_scale,
            difference,
            marker + "-",
            ms=3,
            color=marker_color,
            mfc="none",
            lw=0.8,
            label=reference_label,
        )
        compared_time = reference_time[inside]
        late = compared_time > compared_time[0] + 0.01 * (compared_time[-1] - compared_time[0])
        if late.any():
            notes.append(
                f"{reference_label}: {np.max(np.abs(difference[late])):.2f} K, "
                f"end {reference_outlet_temperature[-1]:.2f} \N{DEGREE SIGN}C"
            )
    ax.set_ylabel("production temperature [\N{DEGREE SIGN}C]")
    ax.legend()
    difference_ax.axhline(0, color="0.5", lw=0.8)
    difference_ax.set_ylabel("model - ref. [K]")
    difference_ax.set_xlabel(f"time [{time_unit}]")
    if log_time_axis:
        difference_ax.set_xscale("log")
    ax.set_title(
        f"{result.network.topology}: CLG-SAM ends at {outlet_temperature[-1]:.2f} \N{DEGREE SIGN}C; "
        "max |difference| after the first 1 % of the run: " + "; ".join(notes),
        fontsize=9.5,
        loc="center",
    )
    fig.tight_layout()
    return _finish(fig, path)


# ---------------------------------------------------------------------------
# rock temperature sections
# ---------------------------------------------------------------------------


def section_steps(
    results: Results,
    times: Times = "auto",
    engine: str | None = None,
    max_times: int = 6,
) -> list[int]:
    """Completed-step counts for ``times`` as in :func:`snapshot_times`."""
    result = _one(results, engine)
    n_steps = int(result.time.size)
    if times == "end":
        return [n_steps]
    if times == "period_ends":
        ends = result.period_end_steps()
        if len(ends) <= max_times:
            return ends
        picked = np.unique(np.linspace(0, len(ends) - 1, max_times).round().astype(int))
        return [ends[i] for i in picked]
    return [step for step, _ in snapshot_times(result, times, max_times=max_times)]


def section_fields(
    results: Results, section: Section, steps: Sequence[int], engine: str | None = None
) -> list[FloatArray]:
    """Rock temperature [degC] on ``section`` for each entry of ``steps`` (NaN inside boreholes)."""
    result = _one(results, engine)
    return [evaluate_section(result, section, step) for step in steps]


@_styled
def plot_section(
    results: Results,
    section: Section,
    path: str | Path | None = None,
    *,
    steps: Sequence[int] | None = None,
    times: Times = "auto",
    fields: Sequence[FloatArray] | None = None,
    engine: str | None = None,
) -> Figure:
    """Rock-temperature disturbance (T - geotherm) on one section plane at several times.

    ``times`` or ``steps`` as in :func:`plot_profiles`; precomputed ``fields`` (from
    :func:`section_fields`, for the same times) can be passed to avoid evaluating them twice.
    """
    plt = _plt()
    result = _one(results, engine)
    snapshots = _snapshots(result, steps, times)
    steps = [step for step, _ in snapshots]
    grid_u, grid_v = section.mesh()
    grid_points = section.points()
    geotherm_temperature = result.config.rock.initial_temperature(grid_points[:, 2]).reshape(section.shape)
    if fields is None:
        fields = [evaluate_section(result, section, step) for step in steps]
    temperature_disturbances = [field - geotherm_temperature for field in fields]
    span = (
        max(
            float(np.nanmax(np.abs(disturbance))) if np.isfinite(disturbance).any() else 0.0
            for disturbance in temperature_disturbances
        )
        or 1e-6
    )
    n_panels = len(steps)
    u_coordinates, v_coordinates = section.u_coordinates, section.v_coordinates
    tall = (np.ptp(v_coordinates) / max(np.ptp(u_coordinates), 1e-9)) > 3
    figsize = (2.6 * n_panels + 1.5, 7.5) if tall else (4.6 * n_panels + 1, 4.2)
    fig, axes = plt.subplots(1, n_panels, figsize=figsize, squeeze=False, sharey=True)
    for ax, (step, label), disturbance in zip(axes[0], snapshots, temperature_disturbances):
        im = ax.pcolormesh(grid_u, grid_v, disturbance, cmap="RdBu_r", vmin=-span, vmax=span, shading="auto")
        for overlay_u, overlay_v in section.overlay:
            ax.plot(overlay_u, overlay_v, "k-", lw=0.7)
        ax.set_xlim(u_coordinates.min(), u_coordinates.max())
        ax.set_ylim(v_coordinates.min(), v_coordinates.max())
        if not tall and abs(np.ptp(u_coordinates) - np.ptp(v_coordinates)) < 1e-6:
            ax.set_aspect("equal")
        ax.set_title(label, loc="center", fontsize=10)
        ax.set_xlabel(section.xlabel)
        ax.grid(False)
    axes[0][0].set_ylabel(section.ylabel)
    _header(fig, f"Rock temperature: {section.title}")  # before the colour bar takes its space
    cb = fig.colorbar(im, ax=list(axes[0]), shrink=0.9, pad=0.02)
    cb.set_label("rock temperature - undisturbed rock [K]")
    cb.outline.set_visible(False)
    return _finish(fig, path)


# ---------------------------------------------------------------------------
# backend comparison
# ---------------------------------------------------------------------------


@_styled
def plot_engine_agreement(
    results: Results, path: str | Path | None = None, *, reference: str = "NumPy"
) -> Figure:
    """How closely the engines agree: outlet temperature overlay and differences against ``reference``."""
    plt = _plt()
    results_by_engine = _as_mapping(results)
    ref_name = reference if reference in results_by_engine else next(iter(results_by_engine))
    ref = results_by_engine[ref_name]
    time_scale, time_label = _time_axis(ref)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for k, (engine_name, result) in enumerate(results_by_engine.items()):
        line_style, color = _style(engine_name, k)
        time_days = result.time / time_scale
        axes[0].plot(time_days, result.outlet_temperature, line_style, color=color, lw=1.6, label=engine_name)
        if engine_name != ref_name:
            max_temperature_difference = np.max(
                np.abs(result.node_temperature - ref.node_temperature), axis=1
            )
            max_heat_flux_difference = np.max(np.abs(result.rock_heat_flux - ref.rock_heat_flux), axis=1)
            axes[1].semilogy(
                time_days,
                np.maximum(max_temperature_difference, 1e-17),
                line_style,
                color=color,
                lw=1.2,
                label=f"{engine_name} - {ref_name}",
            )
            axes[2].semilogy(
                time_days,
                np.maximum(max_heat_flux_difference, 1e-17),
                line_style,
                color=color,
                lw=1.2,
                label=f"{engine_name} - {ref_name}",
            )
    axes[0].set_title("outlet temperature [\N{DEGREE SIGN}C]")
    axes[1].set_title("largest fluid-temperature difference [K]")
    axes[2].set_title("largest heat-flux difference [W/m]")
    for panel in axes:
        panel.grid(alpha=0.35, which="both")
        panel.set_xlabel(time_label)
        if panel.get_legend_handles_labels()[0]:
            panel.legend()
        _shade_periods(panel, ref, time_scale=time_scale)
    fig.tight_layout()
    _header(
        fig,
        f"Engine agreement (reference: {ref_name})",
        subtitle="differences shown at 1e-17 are exact matches",
    )
    return _finish(fig, path)


@_styled
def plot_runtime(
    results: Results,
    path: str | Path | None = None,
    *,
    kernels: Mapping[str, Mapping[str, float]] | None = None,
) -> Figure:
    """Run-time comparison of the engines.

    Left: time of the full coupled simulation by component (engine tables,
    engine history convolution, CoolProp, sparse solves, rest of Python).
    Right (if ``kernels`` from :func:`~clg_sam.viz.benchmark_engines` is
    given): the isolated engine kernels on this case, with the speed-up
    relative to NumPy.
    """
    plt = _plt()
    results_by_engine = _as_mapping(results)
    names = list(results_by_engine)
    n_columns = 2 if kernels else 1
    fig, axes = plt.subplots(1, n_columns, figsize=(6.5 * n_columns + 1, 4.6), squeeze=False)
    ax = axes[0][0]
    parts = {
        "engine: response tables": [results_by_engine[name].timings.engine_build for name in names],
        "engine: history convolution": [results_by_engine[name].timings.engine_history for name in names],
        "CoolProp properties": [results_by_engine[name].timings.properties for name in names],
        "sparse linear solves": [results_by_engine[name].timings.linear_solve for name in names],
    }
    rest = [
        max(results_by_engine[name].timings.wall - sum(parts[part][i] for part in parts), 0.0)
        for i, name in enumerate(names)
    ]
    parts["other Python (hydraulics, assembly)"] = rest
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    bottom = np.zeros(len(names))
    for (part_name, part_times), color in zip(parts.items(), colors):
        ax.bar(names, part_times, bottom=bottom, label=part_name, color=color)
        bottom += np.asarray(part_times)
    for i, total_time in enumerate(bottom):
        ax.text(i, total_time, f"{total_time:.2f} s", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("wall time [s]")
    ax.set_title("full simulation, by component", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1.12 * max(bottom.max(), 1e-9))
    if kernels:
        ax = axes[0][1]
        tasks = list(next(iter(kernels.values())))
        engines = [name for name in names if name in kernels] or list(kernels)
        task_positions = np.arange(len(tasks))
        bar_width = 0.8 / len(engines)
        for k, engine_name in enumerate(engines):
            _, engine_color = _style(engine_name, k)
            task_times = [kernels[engine_name][task] for task in tasks]
            bars = ax.bar(
                task_positions + (k - (len(engines) - 1) / 2) * bar_width,
                task_times,
                bar_width,
                label=engine_name,
                color=engine_color,
            )
            if "NumPy" in kernels and engine_name != "NumPy":
                for bar, task in zip(bars, tasks):
                    speedup = kernels["NumPy"][task] / max(kernels[engine_name][task], 1e-12)
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                        f"{speedup:.0f}\N{MULTIPLICATION SIGN}"
                        if speedup >= 10
                        else f"{speedup:.1f}\N{MULTIPLICATION SIGN}",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                    )
        ax.set_yscale("log")
        ax.set_xticks(task_positions)
        ax.set_xticklabels(tasks, fontsize=9)
        ax.set_ylabel("time [s] (log scale, best of repeats)")
        ax.set_title("isolated engine kernels on this case (labels: speed-up vs NumPy)", fontsize=10)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(engines), frameon=False)
        ax.grid(axis="y", which="both", alpha=0.35)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _header(fig, "Engine run-time comparison")
    return _finish(fig, path)
