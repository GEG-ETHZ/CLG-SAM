"""Planar sections through the rock for temperature-field visualisation.

A :class:`Section` is a rectangular grid on a plane ``origin + s_u u + s_v v``
(``u`` and ``v`` orthonormal; :attr:`Section.u_axis` and :attr:`Section.v_axis` in the code).
The rock temperature on it is evaluated with the
3D Green's-function superposition of the SBT model (the selected backend's
``rock_temperature_change``); points inside a borehole are masked.

:func:`default_sections` chooses sections that resolve the thermal halo
around every well: its widths scale with the diffusion length
``L_d = 2 sqrt(alpha t_end)``, which is only a few metres after days and
tens of metres after decades.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from ..backends.base import SBTBackend, SegmentArrays
    from ..geometry import Branch
    from ..orchestrator import SimulationResult

FloatArray: TypeAlias = NDArray[np.float64]
# (s_u, s_v) coordinates of one polyline in the section plane
Polyline: TypeAlias = tuple[list[float], list[float]]


@dataclass
class Section:
    """Rectangular grid on the plane ``origin + s_u u + s_v v`` through the rock.

    Attributes:
        name: Short identifier, used in file names.
        title: Figure title.
        origin: Point of the plane at ``s_u = s_v = 0`` [m].
        u_axis: First in-plane unit vector ``u``.
        v_axis: Second in-plane unit vector ``v``, orthogonal to ``u``.
        u_coordinates: Grid coordinates along ``u`` [m].
        v_coordinates: Grid coordinates along ``v`` [m].
        xlabel: Axis label for ``u``.
        ylabel: Axis label for ``v``.
        overlay: Polylines of the well axes projected onto the plane, drawn over the field.
    """

    name: str
    title: str
    origin: FloatArray
    u_axis: FloatArray
    v_axis: FloatArray
    u_coordinates: FloatArray  # grid coordinates along u [m]
    v_coordinates: FloatArray  # grid coordinates along v [m]
    xlabel: str = "u [m]"
    ylabel: str = "v [m]"
    # (s_u, s_v) polylines of well axes projected onto the plane, for overlays
    overlay: list[Polyline] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        """Grid shape ``(len(v_coordinates), len(u_coordinates))``, the shape of the evaluated field."""
        return self.v_coordinates.size, self.u_coordinates.size

    def mesh(self) -> tuple[FloatArray, FloatArray]:
        """In-plane coordinate grids ``(grid_u, grid_v)`` from :func:`numpy.meshgrid`."""
        grid_u, grid_v = np.meshgrid(self.u_coordinates, self.v_coordinates)
        return grid_u, grid_v

    def points(self) -> FloatArray:
        """3D coordinates [m] of every grid point, shape ``[len(v_coordinates) * len(u_coordinates), 3]``."""
        grid_u, grid_v = self.mesh()
        grid_points: FloatArray = (
            self.origin[None, :]
            + grid_u.ravel()[:, None] * self.u_axis[None, :]
            + grid_v.ravel()[:, None] * self.v_axis[None, :]
        )
        return grid_points


def diffusion_length(result: SimulationResult) -> float:
    """Thermal diffusion length ``2 sqrt(alpha t_end)`` [m] at the end of the run."""
    rock = result.config.rock
    return 2.0 * math.sqrt(rock.diffusivity * float(result.time[-1]))


def _unit(vector: ArrayLike) -> FloatArray:
    vector = np.asarray(vector, dtype=float)
    unit: FloatArray = vector / np.linalg.norm(vector)
    return unit


def _project_overlay(
    segs: SegmentArrays, origin: FloatArray, u_axis: FloatArray, v_axis: FloatArray, max_offplane: float
) -> list[Polyline]:
    """Segments lying within ``max_offplane`` of the plane, projected to (s_u, s_v)."""
    normal = np.cross(u_axis, v_axis)
    lines: list[Polyline] = []
    for start, end in zip(segs.start, segs.end):
        start_offset, end_offset = (start - origin) @ normal, (end - origin) @ normal
        if abs(start_offset) <= max_offplane and abs(end_offset) <= max_offplane:
            lines.append(
                (
                    [float((start - origin) @ u_axis), float((end - origin) @ u_axis)],
                    [float((start - origin) @ v_axis), float((end - origin) @ v_axis)],
                )
            )
    return lines


def borehole_mask(points: FloatArray, segs: SegmentArrays) -> NDArray[np.bool_]:
    """True for points inside any borehole (distance to an element axis < its radius)."""
    inside = np.zeros(points.shape[0], dtype=bool)
    for start, end, radius in zip(segs.start, segs.end, segs.radius):
        axis = end - start
        axis_fraction = np.clip(((points - start) @ axis) / (axis @ axis), 0.0, 1.0)
        distance = np.linalg.norm(points - (start + axis_fraction[:, None] * axis), axis=1)
        inside |= distance < radius
    return inside


def evaluate_section(
    result: SimulationResult, section: Section, step: int | None = None, backend: SBTBackend | None = None
) -> FloatArray:
    """Rock temperature [degC] on ``section`` after ``step`` completed steps (NaN inside boreholes).

    ``backend`` overrides the result's own engine (for cross-engine checks).
    """
    grid_points = section.points()
    rock_model = result.rock_model
    n_steps = rock_model.n_steps if step is None else int(step)
    if backend is None:
        temperature = rock_model.temperature_field(grid_points, n_steps=n_steps)
    else:
        block_start_times, block_heat_extraction = rock_model.blocks(n_steps)
        temperature_change = backend.rock_temperature_change(
            np.ascontiguousarray(grid_points),
            rock_model.segments,
            rock_model.rock.diffusivity,
            rock_model.rock.conductivity,
            block_start_times,
            block_heat_extraction,
            float(rock_model.step_end_times[n_steps]),
            rock_model.options,
        )
        temperature = rock_model.rock.initial_temperature(grid_points[:, 2]) + temperature_change
    temperature = np.where(borehole_mask(grid_points, rock_model.segments), np.nan, temperature)
    field_: FloatArray = temperature.reshape(section.shape)
    return field_


# ---------------------------------------------------------------------------
# section builders
# ---------------------------------------------------------------------------


def plan_section(
    result: SimulationResult,
    z: float,
    xy_bounds: tuple[tuple[float, float], tuple[float, float]],
    n: tuple[int, int] = (241, 121),
    name: str = "plan",
    title: str | None = None,
) -> Section:
    """Horizontal plane at depth ``z`` over ``xy_bounds = ((x0, x1), (y0, y1))`` with ``n`` points."""
    (x_min, x_max), (y_min, y_max) = xy_bounds
    segs = result.network.rock_segments
    origin = np.array([0.0, 0.0, z])
    u_axis, v_axis = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    return Section(
        name,
        title or f"plan view at z = {z:.0f} m",
        origin,
        u_axis,
        v_axis,
        np.linspace(x_min, x_max, n[0]),
        np.linspace(y_min, y_max, n[1]),
        "x [m]",
        "y [m]",
        _project_overlay(segs, origin, u_axis, v_axis, 2.0),
    )


def vertical_section(
    result: SimulationResult,
    start_point: ArrayLike,
    end_point: ArrayLike,
    z_range: tuple[float, float],
    half_width: float | None = None,
    n: tuple[int, int] = (121, 241),
    name: str = "vertical",
    title: str | None = None,
) -> Section:
    """Vertical plane through the horizontal direction start_point -> end_point (u along it, v = z)."""
    start_point, end_point = np.asarray(start_point, float), np.asarray(end_point, float)
    direction = end_point - start_point
    direction[2] = 0.0
    u_axis = _unit(direction) if np.linalg.norm(direction) > 0 else np.array([1.0, 0, 0])
    v_axis = np.array([0, 0, 1.0])
    origin = np.array([start_point[0], start_point[1], 0.0])
    length = float(np.linalg.norm(direction))
    if half_width is None:
        u_coordinates = np.linspace(-0.05 * length - 10, 1.05 * length + 10, n[0])
    else:
        u_coordinates = np.linspace(-half_width, half_width, n[0])
    v_coordinates = np.linspace(z_range[0], z_range[1], n[1])
    segs = result.network.rock_segments
    return Section(
        name,
        title or "vertical section",
        origin,
        u_axis,
        v_axis,
        u_coordinates,
        v_coordinates,
        "horizontal distance [m]",
        "z [m]",
        _project_overlay(segs, origin, u_axis, v_axis, 2.0),
    )


def cross_section(
    result: SimulationResult,
    element: int,
    half_width: float,
    n: int = 101,
    name: str | None = None,
    title: str | None = None,
) -> Section:
    """Plane perpendicular to rock element ``element`` through its midpoint."""
    segs = result.network.rock_segments
    start, end = segs.start[element], segs.end[element]
    axis = _unit(end - start)
    reference_direction = np.array([0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0, 0])
    u_axis = _unit(np.cross(reference_direction, axis))
    v_axis = np.cross(axis, u_axis)
    if abs(axis[2]) >= 0.9:  # vertical well: u = x, v = y
        u_axis, v_axis = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    midpoint = 0.5 * (start + end)
    coordinates = np.linspace(-half_width, half_width, n)
    if abs(axis[2]) >= 0.9:
        labels = ("x - x_well [m]", "y - y_well [m]")
    else:
        labels = ("horizontal offset [m]", "vertical offset [m]")
    angle = np.linspace(0, 2 * np.pi, 80)
    radius = float(segs.radius[element])
    return Section(
        name or f"cross_{element}",
        title or f"cross-section at element {element}",
        midpoint,
        u_axis,
        v_axis,
        coordinates,
        coordinates,
        *labels,
        [(list(radius * np.cos(angle)), list(radius * np.sin(angle)))],
    )


def _element_at_fraction(result: SimulationResult, branch: Branch, length_fraction: float) -> int:
    net = result.network
    cells = branch.cells
    cumulative_length = np.cumsum(net.cell_length[cells])
    position = np.searchsorted(cumulative_length, length_fraction * cumulative_length[-1])
    cell = cells[int(position.clip(0, len(cells) - 1))]
    return int(net.cell_rock_element[cell])


def default_sections(result: SimulationResult, n_cross: int = 101) -> list[Section]:
    """Sections resolving the near-well thermal halo for the result's topology."""
    net = result.network
    segs = net.rock_segments
    rock_diffusion_length = diffusion_length(result)
    # half-width of the cross-sections
    half_width = max(4.0, 4.0 * rock_diffusion_length) + float(segs.radius.max())
    sections: list[Section] = []
    z_min = float(min(segs.start[:, 2].min(), segs.end[:, 2].min()))
    if net.topology.startswith("u-loop"):
        lateral_branches = [b for b in net.branches if b.name.startswith("lateral")]
        lateral_cells = np.concatenate([b.cells for b in lateral_branches])
        lateral_points = np.vstack(
            [
                net.node_xyz[net.cell_upstream_node[lateral_cells]],
                net.node_xyz[net.cell_downstream_node[lateral_cells]],
            ]
        )
        z_lateral = float(np.mean(lateral_points[:, 2]))
        (x_min, y_min), (x_max, y_max) = lateral_points[:, :2].min(0), lateral_points[:, :2].max(0)
        x_margin, y_margin = 0.05 * (x_max - x_min) + 2 * half_width, 0.15 * (y_max - y_min) + 2 * half_width
        sections.append(
            plan_section(
                result,
                z_lateral,
                ((x_min - x_margin, x_max + x_margin), (y_min - y_margin, y_max + y_margin)),
                (321, 161),
                "plan_laterals",
                f"plan view of the laterals (z = {z_lateral:.0f} m)",
            )
        )
        injector = net.branches[0]
        toe = net.node_xyz[net.cell_downstream_node[injector.cells[-1]]]
        # a square around the toe, always smaller than the laterals
        zoom_extent = min(max(60.0, 25 * half_width), 0.25 * max(x_max - x_min, y_max - y_min))
        sections.append(
            plan_section(
                result,
                z_lateral,
                (
                    (toe[0] - zoom_extent, toe[0] + zoom_extent),
                    (toe[1] - zoom_extent, toe[1] + zoom_extent),
                ),
                (171, 171),
                "plan_junction",
                "plan view at the injector-toe junction (zoom)",
            )
        )
        producer = [b for b in net.branches if b.name == "producer"][0]
        injector_top = net.node_xyz[net.cell_upstream_node[injector.cells[0]]]
        producer_top = net.node_xyz[net.cell_downstream_node[producer.cells[-1]]]
        for b, top in ((injector, injector_top), (producer, producer_top)):
            sections.append(
                vertical_section(
                    result,
                    top,
                    top + np.array([1.0, 0, 0]),
                    (z_min - 4 * half_width, 0.0),
                    half_width=half_width,
                    n=(81, 241),
                    name=f"vertical_{b.name}",
                    title=f"vertical section through the {b.name} (zoom, x)",
                )
            )
        for b in [injector] + lateral_branches + [producer]:
            element = _element_at_fraction(result, b, 0.5)
            sections.append(
                cross_section(
                    result,
                    element,
                    half_width,
                    n_cross,
                    f"cross_{b.name}",
                    f"cross-section, {b.name} mid-length",
                )
            )
    else:  # coaxial
        is_vertical = np.abs(segs.end[:, 2] - segs.start[:, 2]) > 0.9 * segs.length
        if np.any(is_vertical):
            top = segs.start[0]
            z_bottom = float(segs.end[is_vertical, 2].min())
            sections.append(
                vertical_section(
                    result,
                    top,
                    top + np.array([1.0, 0, 0]),
                    (z_bottom - 4 * half_width, 0.0),
                    half_width=half_width,
                    n=(81, 241),
                    name="vertical_well",
                    title="vertical section along the vertical part (zoom)",
                )
            )
        is_horizontal = np.abs(segs.end[:, 2] - segs.start[:, 2]) < 0.01 * segs.length
        if np.any(is_horizontal):
            horizontal = np.where(is_horizontal)[0]
            leg_start, leg_end = segs.start[horizontal[0]], segs.end[horizontal[-1]]
            z_leg = float(np.median(segs.midpoint[horizontal, 2]))
            leg_direction = _unit((leg_end - leg_start) * np.array([1, 1, 0]))
            leg_origin = np.array([leg_start[0], leg_start[1], z_leg])
            sections.append(
                Section(
                    "horizontal_leg",
                    "vertical section along the horizontal leg (zoom)",
                    leg_origin,
                    leg_direction,
                    np.array([0, 0, 1.0]),
                    np.linspace(-half_width, float(np.linalg.norm(leg_end - leg_start)) + half_width, 241),
                    np.linspace(-half_width, half_width, 81),
                    "distance along leg [m]",
                    "z - z_leg [m]",
                    _project_overlay(segs, leg_origin, leg_direction, np.array([0, 0, 1.0]), 2.0),
                )
            )
        n_segments = segs.n_segments
        for depth_fraction, label in ((0.25, "upper"), (0.5, "middle"), (0.9, "deep")):
            element = int(min(n_segments - 1, round(depth_fraction * (n_segments - 1))))
            depth = -0.5 * (segs.start[element, 2] + segs.end[element, 2])
            sections.append(
                cross_section(
                    result,
                    element,
                    half_width,
                    n_cross,
                    f"cross_{label}",
                    f"cross-section, {label} part (depth {depth:.0f} m)",
                )
            )
    return sections
