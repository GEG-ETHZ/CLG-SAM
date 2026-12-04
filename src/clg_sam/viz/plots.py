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

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar

import numpy as np

from ..geometry import CoaxialWell, FlowNetwork, MultilateralULoop, WellSection, along_hole_coordinate
from .sections import FloatArray, Section, evaluate_section

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..geometry import Branch
    from ..orchestrator import SimulationResult

    # one result, or the {engine: result} mapping from run_backends
    Results: TypeAlias = SimulationResult | Mapping[str, SimulationResult]

# radial layer (r_in [m], r_out [m], name, kind "fluid" or "solid")
Layer: TypeAlias = tuple[float, float, str, str]
_T = TypeVar("_T")

STYLES = {"Rust": ("-", "#1f77b4"), "NumPy": (":", "#2ca02c")}
DAY = 86400.0


def _plt() -> ModuleType:
    import matplotlib.pyplot as plt

    return plt


def _as_mapping(results: Results) -> dict[str, SimulationResult]:
    if isinstance(results, Mapping):
        return dict(results)
    return {results.backend: results}


def _style(label: str, index: int) -> tuple[str, str | None]:
    if label in STYLES:
        return STYLES[label]
    line_styles = ["-", "--", ":", "-."]
    return line_styles[index % 4], None


def _finish(fig: Figure, path: str | Path | None) -> Figure:
    """Save the figure if a path is given; always return it."""
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=140, bbox_inches="tight")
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


def _shade_periods(ax: Axes, res: SimulationResult, label: bool = False) -> None:
    if len(res.period_names) > MANY_PERIODS:
        return
    step_end_days = res.time / DAY
    step_start_days = (res.time - res.step_length) / DAY  # start of every step
    total_days = step_end_days[-1] - step_start_days[0]
    for period_index, name in enumerate(res.period_names):
        period_steps = np.where(res.period == period_index)[0]
        if not period_steps.size:
            continue
        start_day, end_day = step_start_days[period_steps[0]], step_end_days[period_steps[-1]]
        if period_index % 2 == 1:
            ax.axvspan(start_day, end_day, color="0.93", zorder=0, lw=0)
        if label and (
            len(res.period_names) <= 8 or name not in res.period_names[:period_index]
        ):  # many periods: name once
            narrow = end_day - start_day < 0.12 * total_days  # horizontal names would overlap
            ax.text(
                0.5 * (start_day + end_day),
                0.97,
                name,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                rotation=90 if narrow else 0,
                fontsize=7 if narrow else 7.5,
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
    fig = plt.figure(figsize=(9, 7.5))
    ax = fig.add_subplot(111, projection="3d")
    line_collection = Line3DCollection(lines, cmap="inferno", linewidths=3.5)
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
    ax.scatter(*inlet, color="#1f77b4", s=60, marker="v", label="inlet (injection)", depthshade=False)
    ax.scatter(*outlet, color="#d62728", s=60, marker="^", label="outlet (production)", depthshade=False)
    from matplotlib.ticker import FuncFormatter

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("depth [m]")
    ax.zaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(-v))}"))
    cb = fig.colorbar(line_collection, ax=ax, shrink=0.6, pad=0.1)
    cb.set_label(label)
    time_days = result.time[step - 1] / DAY
    note = f"; {', '.join(exaggerated)} axis not to scale" if exaggerated else ""
    ax.set_title(
        f"{net.topology}: t = {time_days:.2f} d ({result.period_names[result.period[step - 1]]}){note}",
        fontsize=10,
    )
    ax.legend(loc="upper left", fontsize=8)
    return _finish(fig, path)


def _plan_and_side(plan_ax: Axes | None, side_ax: Axes, net: FlowNetwork, colors: Sequence[str]) -> None:
    """Plan and side view of every branch with flow arrows, inlet and outlet."""
    for branch_index, branch in enumerate(net.branches):
        nodes = np.concatenate(
            [[net.cell_upstream_node[branch.cells[0]]], net.cell_downstream_node[branch.cells]]
        )
        branch_xyz = net.node_xyz[nodes]
        color = colors[branch_index % len(colors)]
        for ax, column in ((plan_ax, 1), (side_ax, 2)):
            if ax is None:
                continue
            ax.plot(branch_xyz[:, 0], branch_xyz[:, column], "-", color=color, lw=2, label=branch.name)
            middle = len(branch_xyz) // 2
            if len(branch_xyz) > 2:
                ax.annotate(
                    "",
                    xy=(branch_xyz[middle + 1, 0], branch_xyz[middle + 1, column]),
                    xytext=(branch_xyz[middle, 0], branch_xyz[middle, column]),
                    arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.5},
                )
    node_x = net.node_xyz[:, 0]
    middle_x = 0.5 * (node_x.min() + node_x.max())
    shared_wellhead = bool(np.allclose(net.node_xyz[net.inlet_node], net.node_xyz[net.outlet_node]))
    for ax, column in ((plan_ax, 1), (side_ax, 2)):
        if ax is None:
            continue
        for row, (node, node_label, marker_color) in enumerate(
            ((net.inlet_node, "inlet", "#1f77b4"), (net.outlet_node, "outlet", "#d62728"))
        ):
            point = net.node_xyz[node]
            ax.plot(point[0], point[column], "o", color=marker_color, ms=8, zorder=5)
            # labels point into the plot so they stay inside the axes; a shared wellhead stacks them
            inward = 8 if point[0] <= middle_x else -8
            vertical = (-12 if column == 2 else 6) - (12 * row if shared_wellhead else 0)
            ax.annotate(
                node_label,
                (point[0], point[column]),
                textcoords="offset points",
                xytext=(inward, vertical),
                fontsize=8,
                color=marker_color,
                ha="left" if inward > 0 else "right",
                va="center",
            )
        ax.grid(alpha=0.3)
    if plan_ax is not None:
        plan_ax.set_xlabel("x [m]")
        plan_ax.set_ylabel("y [m]")
        plan_ax.set_title("plan view")
        plan_ax.legend(fontsize=7, loc="best")
    side_ax.set_xlabel("x [m]")
    side_ax.set_ylabel("z [m]")
    side_ax.set_title("side view (x-z)")
    side_ax.axhline(0, color="0.4", lw=0.8)
    side_ax.text(
        sum(side_ax.get_xlim()) / 2, 0, "ground surface", ha="center", va="bottom", fontsize=8, color="0.4"
    )


def _layer_color(name: str, kind: str) -> str:
    """Colour by material, identical in the cross-section and the longitudinal sketch."""
    lower_name = name.lower()
    if kind == "fluid":
        return "#c6dbef" if "tube" in lower_name else "#9ecae1"
    if "cement" in lower_name:
        return "#a6a6a6"
    if "insul" in lower_name:
        return "#ebebeb"
    if any(word in lower_name for word in ("casing", "tubing", "steel", "liner")):
        return "#5f5f5f"
    return "#8c8c8c"


def _coaxial_sketch(ax: Axes, well: CoaxialWell, net: FlowNetwork) -> None:
    """Longitudinal pipe-in-pipe sketch (radii not to scale): channels, walls, flow directions."""
    from matplotlib.patches import Rectangle

    along_hole_distance = along_hole_coordinate(net)
    total_depth = float(along_hole_distance[net.cell_downstream_node[net.branches[0].cells[-1]]])
    layers = _layers_from_config(well)["coaxial"]
    # half-widths of the sketch: equal visual width per layer, mirrored about the axis
    edges = np.arange(len(layers) + 1, dtype=float)
    rock_width = 1.5
    for side in (-1, 1):
        ax.add_patch(
            Rectangle(
                (side * edges[-1] if side > 0 else -edges[-1] - rock_width, 0),
                rock_width,
                total_depth,
                color="#e6c9a8",
                lw=0,
            )
        )
    for i, (_inner_radius, _outer_radius, name, kind) in enumerate(layers):
        layer_color = _layer_color(name, kind)
        if i == 0:
            ax.add_patch(
                Rectangle((-edges[1], 0), 2 * edges[1], total_depth, color=layer_color, ec="k", lw=0.4)
            )
        else:
            for side in (-1, 1):
                x_left = edges[i] if side > 0 else -edges[i + 1]
                ax.add_patch(
                    Rectangle(
                        (x_left, 0), edges[i + 1] - edges[i], total_depth, color=layer_color, ec="k", lw=0.4
                    )
                )
        ax.text(
            0.5 * (edges[i] + edges[i + 1]) if i else 0,
            -0.02 * total_depth,
            name,
            rotation=90,
            ha="center",
            va="bottom",
            fontsize=7,
        )
    annulus_layer = next(i for i, layer in enumerate(layers) if layer[2] == "annulus flow")
    annulus_x = 0.5 * (edges[annulus_layer] + edges[annulus_layer + 1])
    annulus_flows_down = well.flow.upper() == "CXA"
    arrow_style = {"arrowstyle": "-|>", "lw": 1.8, "mutation_scale": 14}
    for depth_fraction in (0.25, 0.6):
        arrow_top, arrow_bottom = depth_fraction * total_depth, (depth_fraction + 0.12) * total_depth
        for side in (-1, 1):  # annulus
            tail_y, head_y = (arrow_top, arrow_bottom) if annulus_flows_down else (arrow_bottom, arrow_top)
            ax.annotate(
                "",
                xy=(side * annulus_x, head_y),
                xytext=(side * annulus_x, tail_y),
                arrowprops=dict(color="#1f77b4" if annulus_flows_down else "#d62728", **arrow_style),
            )
        tail_y, head_y = (
            (arrow_bottom, arrow_top) if annulus_flows_down else (arrow_top, arrow_bottom)
        )  # tube
        ax.annotate(
            "",
            xy=(0, head_y),
            xytext=(0, tail_y),
            arrowprops=dict(color="#d62728" if annulus_flows_down else "#1f77b4", **arrow_style),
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
        arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": "0.3", "connectionstyle": "arc3,rad=0.3"},
    )
    ax.text(
        0,
        1.005 * total_depth,
        "toe: annulus and tube connect",
        ha="center",
        va="top",
        fontsize=7.5,
        color="0.3",
    )
    injection_channel, production_channel = ("annulus", "tube") if annulus_flows_down else ("tube", "annulus")
    ax.set_title(
        f"{well.flow.upper()}: injection down the {injection_channel}, "
        f"production up the {production_channel}",
        fontsize=9.5,
    )
    ax.set_xlim(-edges[-1] - rock_width, edges[-1] + rock_width)
    ax.set_ylim(1.04 * total_depth, -0.18 * total_depth)
    ax.set_xticks([])
    ax.set_ylabel("measured depth [m]")
    ax.text(
        -edges[-1] - 0.5 * rock_width,
        0.5 * total_depth,
        "rock",
        rotation=90,
        ha="center",
        va="center",
        fontsize=8,
    )
    ax.text(
        edges[-1] + 0.5 * rock_width,
        0.5 * total_depth,
        "rock",
        rotation=90,
        ha="center",
        va="center",
        fontsize=8,
    )
    ax.text(0, -0.17 * total_depth, "radii not to scale", ha="center", va="top", fontsize=7, color="0.4")


def plot_schematic(results: Results, path: str | Path | None = None, *, engine: str | None = None) -> Figure:
    """Scheme of the AGS.

    U-loop: plan and side view of the whole system with every lateral, flow directions, inlet and
    outlet, and the cross-sections of the vertical wells and the laterals (casing, cement).
    Coaxial: the trajectory, a pipe-in-pipe sketch with the flow direction in each channel
    (CXA / CXC) and the cross-section with tube, insulation, annulus, casing and cement.
    """
    plt = _plt()
    result = _one(results, engine)
    net = result.network
    well = result.config.well
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    builds = _layers_from_config(well)
    if isinstance(well, CoaxialWell):
        fig = plt.figure(figsize=(16, 6.2))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.0, 1.25])
        side_ax, sketch_ax, cross_section_ax = (fig.add_subplot(gs[0, i]) for i in range(3))
        _plan_and_side(None, side_ax, net, ["#1f77b4", "#d62728"])
        side_ax.legend(fontsize=7, loc="lower left")
        node_x = net.node_xyz[:, 0]
        if np.ptp(node_x) < 1.0:  # vertical well: give the side view some width
            side_ax.set_xlim(node_x.min() - 200, node_x.max() + 200)
        side_ax.set_title("trajectory (side view x-z)")
        _coaxial_sketch(sketch_ax, well, net)
        _draw_build(cross_section_ax, "coaxial cross-section", builds["coaxial"])
    else:
        fig = plt.figure(figsize=(15, 9.5))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.9])
        plan_ax, side_ax = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        _plan_and_side(plan_ax, side_ax, net, colors)
        for column, (label, layers) in enumerate(builds.items()):
            _draw_build(fig.add_subplot(gs[1, column]), f"{label}: cross-section", layers)
    fig.suptitle(net.summary(), fontsize=9)
    fig.tight_layout()
    return _finish(fig, path)


def _layers_from_config(well: CoaxialWell | MultilateralULoop | FlowNetwork) -> dict[str, list[Layer]]:
    """Radial build-up [(inner radius, outer radius, name, kind)] from the axis to the rock face."""
    out: list[Layer] = []
    if isinstance(well, CoaxialWell):
        out.append((0.0, well.tube_inner_radius, "tube flow", "fluid"))
        radius = well.tube_inner_radius
        for layer in well.tube_layers:
            out.append((radius, radius + layer.thickness, layer.name or "tube wall", "solid"))
            radius += layer.thickness
        out.append((radius, well.annulus_outer_radius, "annulus flow", "fluid"))
        radius = well.annulus_outer_radius
        for layer in well.outer_layers:
            out.append((radius, radius + layer.thickness, layer.name or "layer", "solid"))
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
            section_layers: list[Layer] = [(0.0, section.inner_radius, "flow", "fluid")]
            radius = section.inner_radius
            for layer in section.layers:
                section_layers.append((radius, radius + layer.thickness, layer.name or "layer", "solid"))
                radius += layer.thickness
            builds[label] = section_layers
        return builds
    return {}


def _draw_build(ax: Axes, title: str, layers: Sequence[Layer]) -> None:
    """Cross-section of one radial build-up (to scale), labelled from the axis outwards."""
    from matplotlib.patches import Circle

    rock_face_radius = layers[-1][1]
    ax.add_patch(Circle((0, 0), 1.35 * rock_face_radius, color="#e6c9a8", zorder=0))
    ax.text(0, -1.25 * rock_face_radius, "rock", ha="center", fontsize=8)
    for _inner_radius, outer_radius, name, kind in reversed(layers):
        ax.add_patch(Circle((0, 0), outer_radius, color=_layer_color(name, kind), ec="k", lw=0.5))
    if len(layers) == 1:
        title += " (open hole)"
    n_layers = len(layers)
    for i, (inner_radius, outer_radius, name, kind) in enumerate(layers):
        # anchors along the +x radius, labels stacked top (inner) to bottom (outer): leaders never cross
        ax.annotate(
            f"{name}: {inner_radius * 1e3:.0f}-{outer_radius * 1e3:.0f} mm",
            (0.5 * (inner_radius + outer_radius), 0.0),
            xytext=(1.5 * rock_face_radius, (0.95 - 1.9 * i / max(n_layers - 1, 1)) * rock_face_radius),
            fontsize=7.5,
            va="center",
            arrowprops={"arrowstyle": "-", "lw": 0.5, "color": "0.2"},
        )
    ax.set_xlim(-1.4 * rock_face_radius, 2.9 * rock_face_radius)
    ax.set_ylim(-1.4 * rock_face_radius, 1.4 * rock_face_radius)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10)


def plot_wellbore_build(
    results: Results, path: str | Path | None = None, *, engine: str | None = None
) -> Figure | None:
    """Sketch of the radial build-up (flow channels, tubing, insulation, casing, cement, rock)."""
    plt = _plt()
    result = _one(results, engine)
    builds = _layers_from_config(result.config.well)
    if not builds:
        return None
    fig, axes = plt.subplots(1, len(builds), figsize=(5.2 * len(builds), 5), squeeze=False)
    for ax, (label, layers) in zip(axes[0], builds.items()):
        _draw_build(ax, f"{label}: radial build-up", layers)
    return _finish(fig, path)


# ---------------------------------------------------------------------------
# wellhead and loop performance
# ---------------------------------------------------------------------------


def plot_wellhead(results: Results, path: str | Path | None = None) -> Figure:
    """Wellhead conditions and loop performance; several results are overlaid."""
    plt = _plt()
    results_by_engine = _as_mapping(results)
    ref = next(iter(results_by_engine.values()))
    groups = any(
        result.network.parallel_groups() for result in results_by_engine.values()
    )  # any result with parallel laterals
    rows = 4 if groups else 3
    fig, axes = plt.subplots(rows, 2, figsize=(13, 3.1 * rows), sharex=True)
    ax = axes.ravel()
    for k, (engine_name, result) in enumerate(results_by_engine.items()):
        line_style, color = _style(engine_name, k)
        time_days = result.time / DAY
        fluid_heat_flow_mw = result.fluid_heat_flow / 1e6
        ax[0].plot(
            time_days,
            result.outlet_temperature,
            line_style,
            color=color,
            lw=1.6,
            label=f"outlet ({engine_name})",
        )
        ax[1].plot(
            time_days,
            result.outlet_pressure / 1e5,
            line_style,
            color=color,
            lw=1.6,
            label=f"outlet ({engine_name})",
        )
        ax[2].plot(
            time_days,
            fluid_heat_flow_mw,
            line_style,
            color=color,
            lw=1.6,
            label=f"$\\dot{{m}}\\,\\Delta h$ ({engine_name})",
        )
        ax[2].plot(
            time_days,
            result.rock_heat_flow / 1e6,
            line_style,
            color=color,
            lw=0.8,
            alpha=0.6,
            label=f"rock \N{RIGHTWARDS ARROW} fluid ({engine_name})",
        )
        ax[3].plot(
            time_days,
            (result.outlet_pressure - result.inlet_pressure) / 1e5,
            line_style,
            color=color,
            lw=1.6,
            label=f"outlet - inlet ({engine_name})",
        )
        cumulative_heat_mwh = np.cumsum(result.rock_heat_flow * result.step_length) / 3.6e9
        ax[4].plot(
            time_days,
            cumulative_heat_mwh,
            line_style,
            color=color,
            lw=1.6,
            label=f"cumulative ({engine_name})",
        )
        ax[5].plot(time_days, result.iterations, line_style, color=color, lw=1.0, label=engine_name)
        if groups:
            names = [b.name for b in result.network.branches]
            for branch_index in [i for group in result.network.parallel_groups().values() for i in group]:
                ax[6].plot(
                    time_days,
                    result.branch_fractions[:, branch_index],
                    line_style,
                    lw=1.3,
                    label=f"{names[branch_index]} ({engine_name})" if k == 0 else None,
                )
            ax[7].plot(time_days, result.mass_flow, line_style, color=color, lw=1.6, label=engine_name)
        if k == 0:
            ax[0].plot(time_days, result.inlet_temperature, color="0.5", lw=1, label="inlet")
            ax[1].plot(time_days, result.inlet_pressure / 1e5, color="0.5", lw=1, label="inlet")
    titles = [
        "wellhead temperature [\N{DEGREE SIGN}C]",
        "wellhead pressure [bar]",
        "thermal power [MW]",
        "thermosiphon: outlet - inlet pressure [bar]",
        "energy from rock (- = stored) [MWh]",
        "Picard iterations per step",
    ] + (["lateral flow fraction [-]", "mass flow [kg/s]"] if groups else [])
    for panel, panel_title in zip(ax, titles):
        panel.set_title(panel_title, fontsize=9.5)
        panel.grid(alpha=0.3)
        _shade_periods(panel, ref)
        panel.legend(fontsize=7, loc="best")
    for panel in (ax[2], ax[3], ax[4]):
        panel.axhline(0, color="k", lw=0.6)
    _shade_periods(ax[0], ref, label=True)
    _shade_periods(ax[1], ref, label=True)
    for panel in axes[-1]:
        panel.set_xlabel("time [days]")
    topologies = dict.fromkeys(result.network.topology for result in results_by_engine.values())
    fig.suptitle(f"Wellhead conditions: {' vs '.join(topologies)}", y=1.0)
    fig.tight_layout()
    return _finish(fig, path)


def plot_energy(results: Results, path: str | Path | None = None, *, engine: str | None = None) -> Figure:
    """Energy exchanged with the rock per period (charging < 0 < extraction) and the recovery ratio."""
    plt = _plt()
    result = _one(results, engine)
    step_length = result.step_length
    names = list(dict.fromkeys(result.period_names))  # periods with the same name are summed
    name_index = np.array([names.index(name) for name in result.period_names])[result.period]
    energy_mwh = [
        float(np.sum((result.rock_heat_flow * step_length)[name_index == i]) / 3.6e9)
        for i in range(len(names))
    ]
    fig, ax = plt.subplots(figsize=(1.3 * len(energy_mwh) + 4, 4))
    bar_colors = ["#d62728" if energy < 0 else "#1f77b4" for energy in energy_mwh]
    ax.bar(names, energy_mwh, color=bar_colors)
    for i, energy in enumerate(energy_mwh):
        ax.text(i, energy, f"{energy:.1f}", ha="center", va="bottom" if energy >= 0 else "top", fontsize=8)
    ax.axhline(0, color="k", lw=0.7)
    stored = -sum(energy for energy in energy_mwh if energy < 0)
    recovered = sum(energy for energy in energy_mwh if energy > 0)
    if stored > 0:
        ax.set_title(
            f"energy exchanged with the rock: stored {stored:.1f} MWh, extracted {recovered:.1f} MWh "
            f"(ratio {recovered / stored:.2f})",
            fontsize=9.5,
        )
    else:
        ax.set_title(f"energy extracted from the rock: {recovered:.1f} MWh", fontsize=9.5)
    ax.set_ylabel("energy from rock [MWh]")
    ax.grid(alpha=0.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    return _finish(fig, path)


# ---------------------------------------------------------------------------
# along-hole profiles and space-time maps
# ---------------------------------------------------------------------------


def plot_profiles(
    results: Results,
    path: str | Path | None = None,
    *,
    steps: Sequence[int] | None = None,
    engine: str | None = None,
) -> Figure:
    """Fluid T, rock-wall T, geotherm, heat flux and pressure along the hole after ``steps``
    completed time steps (default: the end of every period).
    """
    plt = _plt()
    result = _one(results, engine)
    net = result.network
    along_hole_distance = along_hole_coordinate(net)
    element_along_hole = _element_along_hole(net, along_hole_distance)
    order = np.argsort(element_along_hole)
    if steps is None:
        steps = _pick(result.period_end_steps(), 6)
    is_coaxial = net.topology.startswith("coaxial")
    xlabel = "measured depth [m]" if is_coaxial else "distance along flow path [m]"
    geotherm_temperature = result.config.rock.initial_temperature(net.rock_segments.midpoint[:, 2])
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for k, step in enumerate(steps):
        color = colors[k % len(colors)]
        label = f"t = {result.time[step - 1] / DAY:.2f} d ({result.period_names[result.period[step - 1]]})"
        node_temperature, node_pressure = result.node_temperature[step - 1], result.node_pressure[step - 1]
        for branch_index, branch in enumerate(net.branches):
            nodes = np.concatenate(
                [[net.cell_upstream_node[branch.cells[0]]], net.cell_downstream_node[branch.cells]]
            )
            line_style = "-" if (not is_coaxial or branch_index == 0) else "--"
            axes[0].plot(
                along_hole_distance[nodes],
                node_temperature[nodes],
                line_style,
                color=color,
                lw=1.4,
                label=label if branch_index == 0 else None,
            )
            axes[2].plot(
                along_hole_distance[nodes], node_pressure[nodes] / 1e5, line_style, color=color, lw=1.3
            )
        axes[0].plot(
            element_along_hole[order], result.rock_wall_temperature[step - 1][order], ":", color=color, lw=1.2
        )
        axes[1].plot(
            element_along_hole[order],
            result.rock_heat_flux[step - 1][order],
            "-",
            color=color,
            lw=1.3,
            label=label,
        )
    axes[0].plot(
        element_along_hole[order],
        geotherm_temperature[order],
        color="0.5",
        lw=1,
        label="undisturbed geotherm",
    )
    axes[0].set_ylabel("temperature [\N{DEGREE SIGN}C]")
    axes[0].set_title(
        "fluid (solid" + (": down, dashed: up" if is_coaxial else "") + "), rock wall (dotted)", fontsize=9.5
    )
    axes[1].set_ylabel("heat flux rock \N{RIGHTWARDS ARROW} fluid [W/m]")
    axes[1].axhline(0, color="k", lw=0.6)
    axes[2].set_ylabel("pressure [bar]")
    axes[2].set_xlabel(xlabel)
    for panel in axes:
        panel.grid(alpha=0.3)
    axes[0].legend(fontsize=7.5)
    axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    return _finish(fig, path)


def _profile_steps(result: SimulationResult, steps: Sequence[int] | None, n: int = 4) -> list[int]:
    """Default snapshot times: the end of every period, or log-spaced times for a single long period."""
    if steps is not None:
        return list(steps)
    ends = result.period_end_steps()
    if 1 < len(ends) <= 6:
        return ends
    end_time = result.time[-1]
    target_times = (
        end_time * np.logspace(-(n - 1), 0, n) if end_time > 30 * DAY else end_time * np.linspace(1 / n, 1, n)
    )
    return sorted({int(np.argmin(np.abs(result.time - target))) + 1 for target in target_times})


def _time_label(time: float) -> str:
    days = time / DAY
    return (
        f"{days / 365.25:.3g} yr"
        if days >= 365.25
        else f"{days:.3g} d"
        if days >= 1
        else f"{days * 24:.3g} h"
    )


def plot_well_profiles(
    results: Results,
    path: str | Path | None = None,
    *,
    steps: Sequence[int] | None = None,
    engine: str | None = None,
) -> Figure:
    """Pressure and temperature of the injection and production wells versus depth, and along every lateral.

    Top row: injector (solid, down) and producer (dashed, up) against true vertical depth, with the
    undisturbed geotherm. Bottom row (U-loops): the laterals against the distance from the injector
    toe, one line per lateral, labelled with its share of the flow. Coaxial wells: the down- and
    up-flowing channels against measured depth. Colours mark the times (default: the end of every
    period, or four log-spaced times for a single period).
    """
    plt = _plt()
    result = _one(results, engine)
    net = result.network
    steps = _profile_steps(result, steps)
    is_coaxial = net.topology.startswith("coaxial")
    along_hole_distance = along_hole_coordinate(net)

    def nodes_of(branch: Branch) -> np.ndarray:
        return np.concatenate(
            [[net.cell_upstream_node[branch.cells[0]]], net.cell_downstream_node[branch.cells]]
        )

    wells = [b for b in net.branches if not b.name.startswith("lateral")]
    laterals = [(index, b) for index, b in enumerate(net.branches) if b.name.startswith("lateral")]
    rows = 2 if laterals else 1
    fig, axes = plt.subplots(rows, 2, figsize=(12, 5.2 * rows), squeeze=False)
    cmap = plt.get_cmap("viridis")
    colors = [cmap(0.15 + 0.7 * k / max(len(steps) - 1, 1)) for k in range(len(steps))]
    depth = -net.node_xyz[:, 2]
    first_well_nodes = nodes_of(wells[0])  # undisturbed geotherm along the first well
    axes[0, 0].plot(
        result.config.rock.initial_temperature(net.node_xyz[first_well_nodes, 2]),
        along_hole_distance[first_well_nodes] if is_coaxial else depth[first_well_nodes],
        color="0.55",
        lw=1.2,
        label="undisturbed geotherm",
    )
    for k, step in enumerate(steps):
        color = colors[k]
        node_temperature = result.node_temperature[step - 1]
        node_pressure_bar = result.node_pressure[step - 1] / 1e5
        time_label = _time_label(result.time[step - 1])
        for well_index, well in enumerate(wells):
            well_nodes = nodes_of(well)
            vertical_position = along_hole_distance[well_nodes] if is_coaxial else depth[well_nodes]
            line_style = "-" if well_index == 0 else "--"
            axes[0, 0].plot(
                node_temperature[well_nodes],
                vertical_position,
                line_style,
                color=color,
                lw=1.6,
                label=f"{time_label}" if well_index == 0 else None,
            )
            axes[0, 1].plot(node_pressure_bar[well_nodes], vertical_position, line_style, color=color, lw=1.6)
        for j, (branch_index, lateral) in enumerate(laterals):
            lateral_nodes = nodes_of(lateral)
            distance_from_toe = np.concatenate([[0.0], np.cumsum(net.cell_length[lateral.cells])])
            flow_share_percent = result.branch_fractions[step - 1, branch_index] * 100
            line_props = {"color": color, "lw": 1.2, "alpha": 0.85, "ls": ["-", "--", ":", "-."][j % 4]}
            axes[1, 0].plot(
                distance_from_toe,
                node_temperature[lateral_nodes],
                label=f"{lateral.name} ({flow_share_percent:.0f} %)" if k == len(steps) - 1 else None,
                **line_props,
            )
            axes[1, 1].plot(distance_from_toe, node_pressure_bar[lateral_nodes], **line_props)
    names = [b.name for b in wells]
    depth_label = "measured depth [m]" if is_coaxial else "true vertical depth [m]"
    for ax, x_label in ((axes[0, 0], "temperature [\N{DEGREE SIGN}C]"), (axes[0, 1], "pressure [bar]")):
        ax.set_xlabel(x_label)
        ax.set_ylabel(depth_label)
        ax.invert_yaxis()
        ax.grid(alpha=0.3)
    axes[0, 0].set_title(f"{names[0]} (solid) and {names[1]} (dashed)", fontsize=10)
    axes[0, 1].set_title("pressure", fontsize=10)
    axes[0, 0].legend(fontsize=8, title="time", title_fontsize=8, loc="lower left")
    if laterals:
        for ax, y_label in ((axes[1, 0], "temperature [\N{DEGREE SIGN}C]"), (axes[1, 1], "pressure [bar]")):
            ax.set_xlabel("distance along the lateral from the injector toe [m]")
            ax.set_ylabel(y_label)
            ax.grid(alpha=0.3)
        axes[1, 0].set_title("laterals (share of the flow at the last time)", fontsize=10)
        axes[1, 1].set_title("laterals: pressure", fontsize=10)
        axes[1, 0].legend(fontsize=8)
    fig.suptitle(f"Well profiles: {net.topology}", y=1.0)
    fig.tight_layout()
    return _finish(fig, path)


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
        label=f"CLG-SAM ({result.backend})",
        zorder=2,
    )
    ax.plot(
        time / time_scale, result.inlet_temperature, color="0.6", lw=1, ls="--", label="injection temperature"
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
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    difference_ax.axhline(0, color="0.5", lw=0.8)
    difference_ax.set_ylabel("model - ref. [K]")
    difference_ax.set_xlabel(f"time [{time_unit}]")
    difference_ax.grid(alpha=0.3)
    if log_time_axis:
        difference_ax.set_xscale("log")
    ax.set_title(
        f"{result.network.topology}: CLG-SAM ends at {outlet_temperature[-1]:.2f} \N{DEGREE SIGN}C; "
        "max |difference| after the first 1 % of the run: " + "; ".join(notes),
        fontsize=9,
    )
    fig.tight_layout()
    return _finish(fig, path)


def plot_space_time(results: Results, path: str | Path | None = None, *, engine: str | None = None) -> Figure:
    """Space-time maps along the hole: fluid temperature, rock-wall temperature change, heat flux."""
    plt = _plt()
    result = _one(results, engine)
    net = result.network
    along_hole_distance = along_hole_coordinate(net)
    element_along_hole = _element_along_hole(net, along_hole_distance)
    order = np.argsort(element_along_hole)
    time_days = result.time / DAY
    geotherm_temperature = result.config.rock.initial_temperature(net.rock_segments.midpoint[:, 2])
    fluid_cells = net.rock_element_cell[order]
    fluid_temperature = 0.5 * (
        result.node_temperature[:, net.cell_upstream_node[fluid_cells]]
        + result.node_temperature[:, net.cell_downstream_node[fluid_cells]]
    )
    wall_temperature_change = result.rock_wall_temperature[:, order] - geotherm_temperature[order][None, :]
    rock_heat_flux = result.rock_heat_flux[:, order]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    element_position = element_along_hole[order]
    for ax, data, colorbar_label, cmap, symmetric in (
        (
            axes[0],
            fluid_temperature,
            "fluid temperature (rock-side channel) [\N{DEGREE SIGN}C]",
            "inferno",
            False,
        ),
        (axes[1], wall_temperature_change, "rock-wall temperature - geotherm [K]", "RdBu_r", True),
        (axes[2], rock_heat_flux, "heat flux rock \N{RIGHTWARDS ARROW} fluid [W/m]", "PuOr_r", True),
    ):
        color_limits: dict[str, float] = {}
        if symmetric:  # robust symmetric limits: the first-hour start-up transient would dominate otherwise
            limit = float(np.nanpercentile(np.abs(data), 99)) or 1.0
            color_limits = {"vmin": -limit, "vmax": limit}
        im = ax.pcolormesh(element_position, time_days, data, cmap=cmap, shading="nearest", **color_limits)
        fig.colorbar(im, ax=ax).set_label(colorbar_label, fontsize=8.5)
        ax.set_xlabel(
            "measured depth [m]" if net.topology.startswith("coaxial") else "distance along flow path [m]"
        )
        for period_index in range(
            1, len(result.period_names) if len(result.period_names) <= MANY_PERIODS else 0
        ):
            period_steps = np.where(result.period == period_index)[0]
            if period_steps.size:
                ax.axhline(
                    (result.time[period_steps[0]] - result.step_length[period_steps[0]]) / DAY,
                    color="w",
                    lw=0.6,
                    ls="--",
                )
    axes[0].set_ylabel("time [days]")
    fig.suptitle(
        "space-time evolution along the hole (dashed: start of a new period; colour limits at the 99th "
        "percentile)",
        fontsize=10,
    )
    fig.tight_layout()
    return _finish(fig, path)


# ---------------------------------------------------------------------------
# rock temperature sections
# ---------------------------------------------------------------------------


def section_steps(
    results: Results,
    times: str | Sequence[float] = "period_ends",
    engine: str | None = None,
    max_times: int = 4,
) -> list[int]:
    """Completed-step counts for ``times`` = "period_ends", "end" or a list of days."""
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
    return sorted({int(np.argmin(np.abs(result.time - float(days) * DAY))) + 1 for days in times})


def section_fields(
    results: Results, section: Section, steps: Sequence[int], engine: str | None = None
) -> list[FloatArray]:
    """Rock temperature [degC] on ``section`` for each entry of ``steps`` (NaN inside boreholes)."""
    result = _one(results, engine)
    return [evaluate_section(result, section, step) for step in steps]


def plot_section(
    results: Results,
    section: Section,
    path: str | Path | None = None,
    *,
    steps: Sequence[int] | None = None,
    fields: Sequence[FloatArray] | None = None,
    engine: str | None = None,
) -> Figure:
    """Rock-temperature disturbance (T - geotherm) on one section plane at several times.

    ``steps`` defaults to the end of every period; precomputed ``fields`` (from
    :func:`section_fields`) can be passed to avoid evaluating them twice.
    """
    plt = _plt()
    result = _one(results, engine)
    steps = section_steps(result) if steps is None else list(steps)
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
    for ax, step, disturbance in zip(axes[0], steps, temperature_disturbances):
        im = ax.pcolormesh(grid_u, grid_v, disturbance, cmap="RdBu_r", vmin=-span, vmax=span, shading="auto")
        for overlay_u, overlay_v in section.overlay:
            ax.plot(overlay_u, overlay_v, "k-", lw=0.7)
        ax.set_xlim(u_coordinates.min(), u_coordinates.max())
        ax.set_ylim(v_coordinates.min(), v_coordinates.max())
        if not tall and abs(np.ptp(u_coordinates) - np.ptp(v_coordinates)) < 1e-6:
            ax.set_aspect("equal")
        ax.set_title(
            f"t = {result.time[step - 1] / DAY:.2f} d\n({result.period_names[result.period[step - 1]]})",
            fontsize=8.5,
        )
        ax.set_xlabel(section.xlabel, fontsize=8.5)
    axes[0][0].set_ylabel(section.ylabel, fontsize=8.5)
    cb = fig.colorbar(im, ax=list(axes[0]), shrink=0.9)
    cb.set_label("rock T - undisturbed geotherm [K]")
    fig.suptitle(section.title, fontsize=10, y=1.06 if not tall else 1.02)
    return _finish(fig, path)


# ---------------------------------------------------------------------------
# backend comparison
# ---------------------------------------------------------------------------


def plot_engine_agreement(
    results: Results, path: str | Path | None = None, *, reference: str = "NumPy"
) -> Figure:
    """How closely the engines agree: outlet temperature overlay and differences against ``reference``."""
    plt = _plt()
    results_by_engine = _as_mapping(results)
    ref_name = reference if reference in results_by_engine else next(iter(results_by_engine))
    ref = results_by_engine[ref_name]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for k, (engine_name, result) in enumerate(results_by_engine.items()):
        line_style, color = _style(engine_name, k)
        time_days = result.time / DAY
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
    axes[0].set_title("outlet temperature [\N{DEGREE SIGN}C]", fontsize=9.5)
    axes[1].set_title("largest fluid-temperature difference [K]", fontsize=9.5)
    axes[2].set_title("largest heat-flux difference [W/m]", fontsize=9.5)
    for panel in axes:
        panel.grid(alpha=0.3, which="both")
        panel.set_xlabel("time [days]")
        panel.legend(fontsize=7.5)
        _shade_periods(panel, ref)
    fig.suptitle(f"Engine agreement (reference: {ref_name}; values at 1e-17 are exact matches)", y=1.02)
    fig.tight_layout()
    return _finish(fig, path)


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
        ax.text(i, total_time, f"{total_time:.2f} s", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylabel("wall time [s]")
    ax.set_title("full simulation, by component", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)
    ax.grid(alpha=0.3, axis="y")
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
                        fontsize=7,
                    )
        ax.set_yscale("log")
        ax.set_xticks(task_positions)
        ax.set_xticklabels(tasks, fontsize=8)
        ax.set_ylabel("time [s] (log scale, best of repeats)")
        ax.set_title("isolated engine kernels on this case (labels: speed-up vs NumPy)", fontsize=10)
        ax.legend(
            fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(engines), frameon=False
        )
        ax.grid(alpha=0.3, axis="y", which="both")
    fig.suptitle("Engine run-time comparison", y=1.02)
    fig.tight_layout()
    return _finish(fig, path)
