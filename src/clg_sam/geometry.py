"""Well geometries, trajectories and the 1D flow network they discretise into.

Two topologies are supported and both reduce to the same :class:`FlowNetwork`
(a directed graph of finite-volume *cells* between *nodes*), so a single
hydraulic-thermal solver handles both:

* :class:`CoaxialWell`: pipe-in-pipe heat exchanger along an arbitrary
  trajectory, injection in the annulus (CXA) or the centre tube (CXC). Each
  depth interval holds an annulus cell (in contact with the casing / cement /
  rock) and a tube cell, coupled through the tube wall (conjugate heat
  transfer, counter-current flow).
* :class:`MultilateralULoop`: injector, any number of laterals with
  arbitrary 3D paths, and a producer. Flow splits at the injector toe,
  is balanced across the laterals so that their outlet pressures match, and
  mixes at the producer toe. Every cell exchanges heat with the rock, and
  segments that share rock volume interfere through the SBT kernels.

Coordinates: metres, z axis **up**, ground surface at z = 0 (depth = -z).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .backends import SegmentArrays

# ---------------------------------------------------------------------------
# trajectory utilities
# ---------------------------------------------------------------------------


def resample_polyline(points: np.ndarray, max_length: float) -> np.ndarray:
    """Subdivide each polyline leg into equal pieces no longer than ``max_length``."""
    vertices = np.asarray(points, dtype=float)
    out = [vertices[0]]
    for leg_start, leg_end in zip(vertices[:-1], vertices[1:]):
        n_pieces = max(1, math.ceil(np.linalg.norm(leg_end - leg_start) / max_length - 1e-9))
        for k in range(1, n_pieces + 1):
            out.append(leg_start + (leg_end - leg_start) * k / n_pieces)
    return np.asarray(out)


def refine_ends(points: np.ndarray, first_length: float, start: bool = True, end: bool = True) -> np.ndarray:
    """Subdivide the legs near the ``start`` and ``end`` of a polyline; all vertices are kept.

    The pieces are ``first_length`` long at the end of the polyline and then 2, 4, 8, ... times as
    long, up to the length of the legs. Next to a short leg they start again from twice its length.
    No piece is shorter than ``first_length``, except legs that already are.
    """
    vertices = np.asarray(points, dtype=float)
    leg_lengths = np.linalg.norm(np.diff(vertices, axis=0), axis=1)

    def first_pieces(lengths: np.ndarray) -> list[float]:
        """Length of the first piece of every leg, counted from one end of the polyline."""
        pieces = [first_length]
        for length in lengths[:-1]:
            # after a distance x the doubling sequence has grown by x
            pieces.append(max(first_length, min(pieces[-1] + length, 2 * length)))
        return pieces

    unlimited = [math.inf] * leg_lengths.size
    from_starts = first_pieces(leg_lengths) if start else unlimited
    from_ends = first_pieces(leg_lengths[::-1])[::-1] if end else unlimited
    out = [vertices[0]]
    for i, (leg_length, from_start, from_end) in enumerate(zip(leg_lengths, from_starts, from_ends)):
        rest = leg_length
        start_pieces: list[float] = []
        end_pieces: list[float] = []
        while rest >= 2 * min(from_start, from_end):
            if from_start <= from_end:
                start_pieces.append(from_start)
                rest -= from_start
                from_start *= 2
            else:
                end_pieces.insert(0, from_end)
                rest -= from_end
                from_end *= 2
        n_rest = max(1, min(round(rest / min(from_start, from_end)), int(rest / first_length)))
        pieces = start_pieces + [rest / n_rest] * n_rest + end_pieces
        for position in np.cumsum(pieces[:-1]):
            out.append(vertices[i] + (vertices[i + 1] - vertices[i]) * position / leg_length)
        out.append(vertices[i + 1])
    return np.asarray(out)


def vertical_trajectory(
    depth: float, x: float = 0.0, y: float = 0.0, top: float = 0.0, max_length: float = 100.0
) -> np.ndarray:
    """Straight vertical well from ``top`` (z) down to ``-depth``."""
    return resample_polyline(np.array([[x, y, top], [x, y, -depth]]), max_length)


def minimum_curvature(
    measured_depth: ArrayLike,
    inclination_deg: ArrayLike,
    azimuth_deg: ArrayLike,
    start: ArrayLike = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Directional-survey stations (measured depth, inclination, azimuth) -> xyz (minimum curvature).

    Inclination is measured from vertical, azimuth clockwise from north (+y).
    """
    measured_depths = np.asarray(measured_depth, dtype=float)
    inclination = np.radians(inclination_deg)
    azimuth = np.radians(azimuth_deg)
    points = [np.asarray(start, dtype=float)]
    for i in range(1, measured_depths.size):
        depth_step = measured_depths[i] - measured_depths[i - 1]
        inclination_1, inclination_2 = inclination[i - 1], inclination[i]
        azimuth_1, azimuth_2 = azimuth[i - 1], azimuth[i]
        cos_dogleg = math.cos(inclination_2 - inclination_1) - math.sin(inclination_1) * math.sin(
            inclination_2
        ) * (1 - math.cos(azimuth_2 - azimuth_1))
        dogleg = math.acos(min(1.0, max(-1.0, cos_dogleg)))
        ratio_factor = 1.0 if dogleg < 1e-12 else 2.0 / dogleg * math.tan(dogleg / 2)
        north_step = (
            0.5
            * depth_step
            * (math.sin(inclination_1) * math.cos(azimuth_1) + math.sin(inclination_2) * math.cos(azimuth_2))
            * ratio_factor
        )
        east_step = (
            0.5
            * depth_step
            * (math.sin(inclination_1) * math.sin(azimuth_1) + math.sin(inclination_2) * math.sin(azimuth_2))
            * ratio_factor
        )
        vertical_step = 0.5 * depth_step * (math.cos(inclination_1) + math.cos(inclination_2)) * ratio_factor
        points.append(points[-1] + np.array([east_step, north_step, -vertical_step]))
    return np.asarray(points)


def fan_lateral(
    start: np.ndarray, end: np.ndarray, offset: float, taper: float = 0.2, n_segments: int = 20
) -> np.ndarray:
    """Curved lateral from ``start`` to ``end`` displaced sideways by ``offset``.

    The plan-view offset grows smoothly (half-sine) over the first and last
    ``taper`` fraction of the length, so all laterals of a fan share the
    junction points and diverge into separate rock volumes.
    """
    start, end = np.asarray(start, float), np.asarray(end, float)
    chord = end - start
    horizontal = np.array([chord[0], chord[1], 0.0])
    side = np.cross([0.0, 0.0, 1.0], horizontal)
    side = side / (np.linalg.norm(side) or 1.0)
    fraction = np.linspace(0.0, 1.0, n_segments + 1)
    offset_profile = np.ones_like(fraction)
    if taper > 0:
        near_start = fraction < taper
        near_end = fraction > 1 - taper
        offset_profile[near_start] = np.sin(0.5 * np.pi * fraction[near_start] / taper)
        offset_profile[near_end] = np.sin(0.5 * np.pi * (1 - fraction[near_end]) / taper)
    out: NDArray[np.float64] = (
        start + fraction[:, None] * chord[None, :] + offset * offset_profile[:, None] * side[None, :]
    )
    return out


# ---------------------------------------------------------------------------
# radial build-up of the wellbore
# ---------------------------------------------------------------------------


@dataclass
class WallLayer:
    """Annular solid layer (casing steel, cement, insulation, ...)."""

    thickness: float  # [m]
    conductivity: float  # [W/m/K]
    name: str = ""
    density: float | None = None  # [kg/m3]; with heat_capacity: the layer stores heat
    heat_capacity: float | None = None  # [J/kg/K]


def layers_capacity(inner_radius: float, layers: Sequence[WallLayer]) -> float:
    """Heat capacity per unit length [J/(m K)] of the layers that have a density and a heat capacity."""
    radius, heat_capacity = inner_radius, 0.0
    for layer in layers:
        outer_radius = radius + layer.thickness
        if layer.density and layer.heat_capacity:
            heat_capacity += layer.density * layer.heat_capacity * math.pi * (outer_radius**2 - radius**2)
        radius = outer_radius
    return heat_capacity


def layers_resistance(inner_radius: float, layers: Sequence[WallLayer]) -> tuple[float, float]:
    """Series conduction resistance [m K/W] of ``layers`` from ``inner_radius``.

    Returns:
        (resistance [m K/W], outer radius of the last layer [m]).
    """
    radius = inner_radius
    resistance = 0.0
    for layer in layers:
        outer_radius = radius + layer.thickness
        resistance += math.log(outer_radius / radius) / (2 * math.pi * layer.conductivity)
        radius = outer_radius
    return resistance, radius


STEEL = 45.0
CEMENT = 1.0


@dataclass
class WellSection:
    """Single-bore section: flow radius and the solid layers out to the rock face."""

    inner_radius: float = 0.1
    layers: list[WallLayer] = field(default_factory=list)
    roughness: float = 4.5e-5  # absolute roughness [m]

    @property
    def borehole_radius(self) -> float:
        """Rock-face radius [m]: flow radius plus all layers."""
        return self.inner_radius + sum(layer.thickness for layer in self.layers)


@dataclass
class CoaxialWell:
    """Pipe-in-pipe closed loop.

    Radial build-up from the axis: tube bore ``tube_inner_radius`` ->
    ``tube_layers`` (steel and/or vacuum-insulation) -> annulus ->
    ``annulus_outer_radius`` -> ``outer_layers`` (casing, cement) -> rock face.
    """

    trajectory: np.ndarray
    annulus_outer_radius: float = 0.1080
    outer_layers: list[WallLayer] = field(
        default_factory=lambda: [WallLayer(0.0110, STEEL, "casing"), WallLayer(0.0250, CEMENT, "cement")]
    )
    tube_inner_radius: float = 0.0500
    tube_layers: list[WallLayer] = field(
        default_factory=lambda: [WallLayer(0.0080, STEEL, "tubing"), WallLayer(0.0100, 0.06, "insulation")]
    )
    flow: str = "CXA"  # CXA: down the annulus, up the tube; CXC: the reverse
    roughness: float = 4.5e-5
    max_segment_length: float = 100.0

    @property
    def tube_outer_radius(self) -> float:
        """Outer radius of the tube wall [m]."""
        return self.tube_inner_radius + sum(layer.thickness for layer in self.tube_layers)

    @property
    def borehole_radius(self) -> float:
        """Rock-face radius [m]: annulus outer radius plus the outer layers."""
        return self.annulus_outer_radius + sum(layer.thickness for layer in self.outer_layers)


@dataclass
class MultilateralULoop:
    """Injector -> N laterals -> producer closed loop with arbitrary 3D paths.

    ``injector`` and ``producer`` are given top -> bottom; each lateral runs
    from the injector toe to the producer toe. ``producer_section`` gives the
    producer its own build-up (e.g. insulated tubing); ``None`` uses
    ``vertical_section`` for both vertical wells. ``producer_section_depths``
    ``(top, bottom)`` [m below the surface] limits it to that depth interval
    (cells whose midpoint lies inside); elsewhere the producer has
    ``vertical_section``. ``None``: the whole producer.

    ``junction_segment_length`` is the length of the segments next to the two toes, where the
    wells meet; away from there the segments double in length up to ``max_segment_length``
    (:func:`refine_ends`). It is raised to 10 rock-face radii where it is shorter. A value of
    ``max_segment_length`` or more leaves the segments uniform.
    """

    injector: np.ndarray
    producer: np.ndarray
    laterals: list[np.ndarray]
    vertical_section: WellSection = field(
        default_factory=lambda: WellSection(
            0.1080, [WallLayer(0.0110, STEEL, "casing"), WallLayer(0.0250, CEMENT, "cement")]
        )
    )
    lateral_section: WellSection = field(default_factory=lambda: WellSection(0.1080, []))
    producer_section: WellSection | None = None
    producer_section_depths: Sequence[float] | None = None
    lateral_allocation: Sequence[float] | None = None
    balance_laterals: bool = True
    max_segment_length: float = 100.0
    junction_segment_length: float = 2.0


# ---------------------------------------------------------------------------
# flow network
# ---------------------------------------------------------------------------

PIPE, ANNULUS = 0, 1


@dataclass
class Branch:
    """Ordered chain of cells carrying a fixed fraction of the loop mass flow."""

    name: str
    cells: np.ndarray
    fraction: float = 1.0
    parallel_group: int | None = None


@dataclass
class FlowNetwork:
    """Directed finite-volume network shared by all topologies.

    Every cell owns its outlet node; mixing nodes combine the private outlet
    nodes of several branches. Cell arrays are indexed by cell id.
    """

    topology: str
    node_xyz: np.ndarray
    inlet_node: int
    outlet_node: int
    cell_upstream_node: np.ndarray
    cell_downstream_node: np.ndarray
    cell_area: np.ndarray
    cell_hydraulic_diameter: np.ndarray
    cell_roughness: np.ndarray
    cell_kind: np.ndarray  # PIPE / ANNULUS
    cell_radius_ratio: np.ndarray  # annulus radius ratio r_i / r_o (0 for pipes)
    cell_branch: np.ndarray
    # radial heat-transfer description
    cell_film_radius_outer: np.ndarray  # radius of the wall facing the rock side [m]
    cell_wall_resistance_outer: np.ndarray  # conduction from that wall to the rock face [m K/W]
    cell_rock_element: np.ndarray  # rock-segment index or -1
    branches: list[Branch]
    mixing: list[tuple[int, list[int], list[int]]]  # (mix node, incoming nodes, incoming branches)
    rock_segments: SegmentArrays
    rock_element_cell: np.ndarray  # cell of every rock element
    # conjugate coupling between channels: (annulus cell, tube cell)
    pair_annulus_cell: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    pair_tube_cell: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    pair_tube_radius_in: float = 0.0
    pair_tube_radius_out: float = 0.0
    pair_wall_resistance: float = 0.0
    balance_laterals: bool = False
    # heat capacity of the solid layers [J/(m K)] (0: steady layers)
    cell_wall_capacity_outer: np.ndarray | None = None  # layers between a cell and the rock face
    pair_wall_capacity: float = 0.0  # tube wall between the coaxial channels

    # -- derived quantities --------------------------------------------------
    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return int(self.node_xyz.shape[0])

    @property
    def n_cells(self) -> int:
        """Number of cells."""
        return int(self.cell_upstream_node.shape[0])

    @property
    def cell_length(self) -> NDArray[np.float64]:
        """Length of every cell [m]."""
        out: NDArray[np.float64] = np.linalg.norm(
            self.node_xyz[self.cell_downstream_node] - self.node_xyz[self.cell_upstream_node], axis=1
        )
        return out

    @property
    def cell_elevation_change(self) -> NDArray[np.float64]:
        """Elevation change of every cell in the flow direction [m]."""
        out: NDArray[np.float64] = (
            self.node_xyz[self.cell_downstream_node, 2] - self.node_xyz[self.cell_upstream_node, 2]
        )
        return out

    @property
    def cell_mid_z(self) -> NDArray[np.float64]:
        """Elevation of every cell midpoint [m]."""
        out: NDArray[np.float64] = 0.5 * (
            self.node_xyz[self.cell_downstream_node, 2] + self.node_xyz[self.cell_upstream_node, 2]
        )
        return out

    def parallel_groups(self) -> dict[int, list[int]]:
        """Branch indices of each parallel group (e.g. the laterals of a U-loop)."""
        groups: dict[int, list[int]] = {}
        for branch_index, branch in enumerate(self.branches):
            if branch.parallel_group is not None:
                groups.setdefault(branch.parallel_group, []).append(branch_index)
        return groups

    def cell_fraction(self) -> np.ndarray:
        """Fraction of the loop mass flow in every cell (that of its branch)."""
        fractions = np.empty(self.n_cells)
        for branch in self.branches:
            fractions[branch.cells] = branch.fraction
        return fractions

    def summary(self) -> str:
        """One-line description: topology, cell, node, rock-element and branch counts, lengths."""
        cell_length = self.cell_length
        return (
            f"{self.topology}: {self.n_cells} cells, {self.n_nodes} nodes, "
            f"{self.rock_segments.n_segments} rock elements, {len(self.branches)} branches, "
            f"heat-exchanging length {self.rock_segments.length.sum():.0f} m, "
            f"cell length {cell_length.min():.1f}-{cell_length.max():.1f} m"
        )


MIN_SLENDERNESS = 10.0  # shortest rock element, in rock-face radii, for slender-body theory


def _validate_slenderness(lengths: np.ndarray, radius: np.ndarray) -> None:
    if np.any(lengths / radius < MIN_SLENDERNESS * (1 - 1e-9)):
        import warnings

        warnings.warn("some segments have L/R < 10; slender-body assumptions degrade", stacklevel=3)


def build_coaxial_network(well: CoaxialWell) -> FlowNetwork:
    """Flow network of a coaxial well: a down channel and an up channel coupled through the tube wall.

    Raises:
        ValueError: If ``flow`` is not "CXA" or "CXC", or the radii are not increasing.
    """
    trajectory = resample_polyline(well.trajectory, well.max_segment_length)
    n_intervals = trajectory.shape[0] - 1  # depth intervals
    if well.flow.upper() not in ("CXA", "CXC"):
        raise ValueError("CoaxialWell.flow must be 'CXA' or 'CXC'")
    annulus_down = well.flow.upper() == "CXA"
    annulus_outer_radius = well.annulus_outer_radius
    tube_inner_radius, tube_outer_radius = well.tube_inner_radius, well.tube_outer_radius
    if not (tube_inner_radius < tube_outer_radius < annulus_outer_radius):
        raise ValueError("coaxial radii must satisfy tube_inner < tube_outer < annulus_outer")
    outer_layers_resistance, borehole_radius = layers_resistance(annulus_outer_radius, well.outer_layers)
    tube_layers_resistance, _ = layers_resistance(tube_inner_radius, well.tube_layers)
    outer_layers_capacity = layers_capacity(annulus_outer_radius, well.outer_layers)
    tube_layers_capacity = layers_capacity(tube_inner_radius, well.tube_layers)

    # nodes (m = n_intervals): 0..m down channel (0 = inlet, m = toe), m+1..2m up channel (2m = outlet)
    node_xyz = np.vstack([trajectory, trajectory[-2::-1]])
    annulus_area = math.pi * (annulus_outer_radius**2 - tube_outer_radius**2)
    tube_area = math.pi * tube_inner_radius**2
    annulus_hydraulic_diameter = 2 * (annulus_outer_radius - tube_outer_radius)
    tube_hydraulic_diameter = 2 * tube_inner_radius
    radius_ratio = tube_outer_radius / annulus_outer_radius

    upstream_node = np.concatenate(
        [np.arange(n_intervals), [n_intervals], n_intervals + 1 + np.arange(n_intervals - 1)]
    )
    downstream_node = np.concatenate(
        [np.arange(1, n_intervals + 1), n_intervals + 1 + np.arange(n_intervals)]
    )
    kind = np.array(
        [ANNULUS if annulus_down else PIPE] * n_intervals + [PIPE if annulus_down else ANNULUS] * n_intervals
    )
    area = np.where(kind == ANNULUS, annulus_area, tube_area)
    hydraulic_diameter = np.where(kind == ANNULUS, annulus_hydraulic_diameter, tube_hydraulic_diameter)
    cell_radius_ratio = np.where(kind == ANNULUS, radius_ratio, 0.0)
    branch = np.array([0] * n_intervals + [1] * n_intervals)
    # depth interval of each cell: down cell s -> s ; up cell u -> n_intervals-1-u
    interval = np.concatenate([np.arange(n_intervals), n_intervals - 1 - np.arange(n_intervals)])
    annulus_cells = np.where(kind == ANNULUS)[0]
    tube_cells = np.where(kind == PIPE)[0]
    # order both lists by depth interval
    annulus_cells = annulus_cells[np.argsort(interval[annulus_cells])]
    tube_cells = tube_cells[np.argsort(interval[tube_cells])]

    cell_rock_element = np.full(2 * n_intervals, -1)
    cell_rock_element[annulus_cells] = np.arange(n_intervals)
    film_radius_outer = np.where(kind == ANNULUS, annulus_outer_radius, tube_inner_radius)
    wall_resistance_outer = np.where(kind == ANNULUS, outer_layers_resistance, 0.0)

    segments = SegmentArrays(trajectory[:-1], trajectory[1:], np.full(n_intervals, borehole_radius))
    _validate_slenderness(segments.length, segments.radius)
    names = ("annulus-down", "tube-up") if annulus_down else ("tube-down", "annulus-up")
    return FlowNetwork(
        topology=f"coaxial-{well.flow.upper()}",
        node_xyz=node_xyz,
        inlet_node=0,
        outlet_node=2 * n_intervals,
        cell_upstream_node=upstream_node,
        cell_downstream_node=downstream_node,
        cell_area=area,
        cell_hydraulic_diameter=hydraulic_diameter,
        cell_roughness=np.full(2 * n_intervals, well.roughness),
        cell_kind=kind,
        cell_radius_ratio=cell_radius_ratio,
        cell_branch=branch,
        cell_film_radius_outer=film_radius_outer,
        cell_wall_resistance_outer=wall_resistance_outer,
        cell_rock_element=cell_rock_element,
        branches=[
            Branch(names[0], np.arange(n_intervals)),
            Branch(names[1], n_intervals + np.arange(n_intervals)),
        ],
        mixing=[],
        rock_segments=segments,
        rock_element_cell=annulus_cells,
        pair_annulus_cell=annulus_cells,
        pair_tube_cell=tube_cells,
        pair_tube_radius_in=tube_inner_radius,
        pair_tube_radius_out=tube_outer_radius,
        pair_wall_resistance=tube_layers_resistance,
        cell_wall_capacity_outer=np.where(kind == ANNULUS, outer_layers_capacity, 0.0),
        pair_wall_capacity=tube_layers_capacity,
    )


def build_uloop_network(loop: MultilateralULoop) -> FlowNetwork:  # noqa: C901
    """Flow network of a U-loop: injector, laterals that split and mix at the toes, producer.

    Raises:
        ValueError: If there is no lateral, a lateral does not join the injector and producer toes,
            or ``lateral_allocation`` does not have one positive entry per lateral.
    """
    sections = (loop.vertical_section, loop.lateral_section, loop.producer_section or loop.vertical_section)
    first_lengths = [
        max(loop.junction_segment_length, MIN_SLENDERNESS * section.borehole_radius) for section in sections
    ]
    injector = resample_polyline(loop.injector, loop.max_segment_length)
    injector = refine_ends(injector, first_lengths[0], start=False)
    producer = resample_polyline(loop.producer, loop.max_segment_length)
    producer = refine_ends(producer, max(first_lengths[0], first_lengths[2]), start=False)
    producer = producer[::-1]  # bottom -> top
    laterals = [
        refine_ends(resample_polyline(lateral, loop.max_segment_length), first_lengths[1])
        for lateral in loop.laterals
    ]
    n_laterals = len(laterals)
    if n_laterals == 0:
        raise ValueError("at least one lateral is required")
    for i, lateral in enumerate(laterals):
        if np.linalg.norm(lateral[0] - injector[-1]) > 1e-6:
            raise ValueError(f"lateral {i} does not start at the injector toe")
        if np.linalg.norm(lateral[-1] - producer[0]) > 1e-6:
            raise ValueError(f"lateral {i} does not end at the producer toe")
    allocation = (
        np.ones(n_laterals) if loop.lateral_allocation is None else np.asarray(loop.lateral_allocation, float)
    )
    if allocation.size != n_laterals or np.any(allocation <= 0):
        raise ValueError("lateral_allocation must have one positive entry per lateral")
    allocation = allocation / allocation.sum()

    nodes = list(injector)  # 0 .. len(injector)-1
    upstream_nodes: list[int] = []
    downstream_nodes: list[int] = []
    cell_sections: list[int] = []
    branch_cells: list[tuple[str, list[int], float, int | None]] = []
    # injector
    cells = []
    for i in range(len(injector) - 1):
        upstream_nodes.append(i)
        downstream_nodes.append(i + 1)
        cell_sections.append(0)
        cells.append(len(upstream_nodes) - 1)
    branch_cells.append(("injector", cells, 1.0, None))
    split_node = len(injector) - 1
    end_nodes = []
    for lateral_index, lateral in enumerate(laterals):
        cells = []
        previous_node = split_node
        for point in lateral[1:]:
            nodes.append(point)
            current_node = len(nodes) - 1
            upstream_nodes.append(previous_node)
            downstream_nodes.append(current_node)
            cell_sections.append(1)
            cells.append(len(upstream_nodes) - 1)
            previous_node = current_node
        end_nodes.append(previous_node)
        branch_cells.append((f"lateral-{lateral_index + 1}", cells, float(allocation[lateral_index]), 0))
    nodes.append(producer[0])
    mixing_node = len(nodes) - 1
    cells = []
    previous_node = mixing_node
    producer_depths = loop.producer_section_depths
    for point in producer[1:]:
        nodes.append(point)
        current_node = len(nodes) - 1
        upstream_nodes.append(previous_node)
        downstream_nodes.append(current_node)
        depth = -0.5 * (nodes[previous_node][2] + point[2])
        cell_sections.append(
            2 if producer_depths is None or producer_depths[0] <= depth <= producer_depths[1] else 0
        )
        cells.append(len(upstream_nodes) - 1)
        previous_node = current_node
    branch_cells.append(("producer", cells, 1.0, None))
    outlet = previous_node

    node_xyz = np.asarray(nodes)
    cell_upstream_node = np.asarray(upstream_nodes)
    cell_downstream_node = np.asarray(downstream_nodes)
    cell_section = np.asarray(cell_sections)
    n_cells = cell_upstream_node.size
    inner_radius = np.array([sections[s].inner_radius for s in cell_section])
    borehole_radius = np.array([sections[s].borehole_radius for s in cell_section])
    wall_resistance = np.array(
        [layers_resistance(sections[s].inner_radius, sections[s].layers)[0] for s in cell_section]
    )
    wall_capacity = np.array(
        [layers_capacity(sections[s].inner_radius, sections[s].layers) for s in cell_section]
    )
    branches = []
    cell_branch = np.empty(n_cells, dtype=int)
    for branch_index, (name, cells, fraction, group) in enumerate(branch_cells):
        branches.append(Branch(name, np.asarray(cells, dtype=int), fraction, group))
        cell_branch[cells] = branch_index
    segments = SegmentArrays(node_xyz[cell_upstream_node], node_xyz[cell_downstream_node], borehole_radius)
    _validate_slenderness(segments.length, segments.radius)
    lateral_branch_ids = list(range(1, 1 + n_laterals))
    return FlowNetwork(
        topology=f"u-loop-{n_laterals}-laterals",
        node_xyz=node_xyz,
        inlet_node=0,
        outlet_node=outlet,
        cell_upstream_node=cell_upstream_node,
        cell_downstream_node=cell_downstream_node,
        cell_area=math.pi * inner_radius**2,
        cell_hydraulic_diameter=2 * inner_radius,
        cell_roughness=np.array([sections[s].roughness for s in cell_section]),
        cell_kind=np.full(n_cells, PIPE),
        cell_radius_ratio=np.zeros(n_cells),
        cell_branch=cell_branch,
        cell_film_radius_outer=inner_radius,
        cell_wall_resistance_outer=wall_resistance,
        cell_wall_capacity_outer=wall_capacity,
        cell_rock_element=np.arange(n_cells),
        branches=branches,
        mixing=[(mixing_node, end_nodes, lateral_branch_ids)],
        rock_segments=segments,
        rock_element_cell=np.arange(n_cells),
        balance_laterals=loop.balance_laterals and n_laterals > 1,
    )


def build_network(well: CoaxialWell | MultilateralULoop | FlowNetwork) -> FlowNetwork:
    """Flow network of a well geometry; a :class:`FlowNetwork` is returned unchanged.

    Raises:
        TypeError: If ``well`` is of another type.
    """
    if isinstance(well, CoaxialWell):
        return build_coaxial_network(well)
    if isinstance(well, MultilateralULoop):
        return build_uloop_network(well)
    if isinstance(well, FlowNetwork):
        return well
    raise TypeError(f"unsupported well type {type(well).__name__}")


def along_hole_coordinate(net: FlowNetwork) -> np.ndarray:
    """Plotting coordinate of every node along the hole [m].

    U-loops: distance along the flow path from the inlet. Coaxial wells:
    measured depth along the trajectory, so the down- and up-flowing
    channels share the axis and the counter-current profiles overlay.
    """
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
    if net.topology.startswith("coaxial"):
        down_length = distance[net.cell_downstream_node[net.branches[0].cells[-1]]]
        up_nodes = np.concatenate(
            [
                [net.cell_upstream_node[net.branches[1].cells[0]]],
                net.cell_downstream_node[net.branches[1].cells],
            ]
        )
        distance[up_nodes[1:]] = 2 * down_length - distance[up_nodes[1:]]
    return distance
