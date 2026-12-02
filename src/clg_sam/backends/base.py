"""Abstract interface every SBT computational backend implements.

A backend owns the three expensive operations of the Slender-Body-Theory rock
model (see ``docs/ENGINE_SPEC.md`` for the exact mathematics):

1. :meth:`SBTBackend.build_response_tables` — self and neighbour step
   responses ``F(t)`` of all heat-exchanging elements on a logarithmic time
   grid (O(N^2 G) Green's function evaluations, once per run);
2. :meth:`SBTBackend.history` — the history term of the (merged) block
   history, interpolated from the tables (once per time step, O((N + P) G));
   :meth:`SBTBackend.merge_blocks` merges old blocks (load aggregation);
3. :meth:`SBTBackend.rock_temperature_change` — 3D space-time superposition
   of finite-line-source responses at arbitrary observation points.

Everything crossing the boundary is a C-contiguous ``float64`` / ``int64``
NumPy array; backends must not require custom Python objects.
"""

from __future__ import annotations

import abc
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class KernelOptions:
    """Numerical options of the Green's function quadratures.

    Attributes:
        gauss_points: Gauss-Legendre points per panel for segment integrals.
        point_source_ratio: point-source approximation when centre distance > point_source_ratio * L_j.
        max_panels: maximum number of panels per segment integral.
        surface: ground surface z = 0 via image sources: "isothermal" (fixed temperature),
            "insulated" (zero heat flux) or "none" (infinite medium).
        self_response: "cylinder" (cylinder source + finite-length correction) or "line"
            (infinite line source at the wall + the same correction).
        screening_tolerance: drop neighbour pairs with F_ij(t_max) < screening_tolerance * F_ii(t_max).
        time_points_per_decade: density of the logarithmic step-response table.
        merge_pulses: merge old heat pulses into longer blocks (load aggregation).
        merge_ratio: a merged block may last at most this fraction of its age.
    """

    gauss_points: int = 6
    point_source_ratio: float = 10.0
    max_panels: int = 64
    surface: str = "isothermal"
    self_response: str = "cylinder"
    screening_tolerance: float = 1e-6
    time_points_per_decade: int = 32
    merge_pulses: bool = False
    merge_ratio: float = 0.1

    def __post_init__(self) -> None:
        """Check the surface and self-response options."""
        if self.surface not in ("isothermal", "insulated", "none"):
            raise ValueError(f"surface must be 'isothermal', 'insulated' or 'none', got {self.surface!r}")
        if self.self_response not in ("cylinder", "line"):
            raise ValueError(f"self_response must be 'cylinder' or 'line', got {self.self_response!r}")

    @property
    def image(self) -> bool:
        """Image sources are used (any surface condition other than "none")."""
        return self.surface != "none"

    @property
    def image_sign(self) -> float:
        """-1 isothermal surface, +1 insulated surface."""
        return 1.0 if self.surface == "insulated" else -1.0


def interpolation_weights(
    query_times: NDArray[np.float64] | float, times: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """4-point Lagrange weights in ln(t) on the uniform ln-grid ``times``: (index [K, 4], weight [K, 4])."""
    query_times = np.atleast_1d(np.asarray(query_times, dtype=np.float64))
    log_first = math.log(times[0])
    log_step = math.log(times[1]) - log_first
    grid_position = (np.log(query_times) - log_first) / log_step
    index = np.clip(np.floor(grid_position).astype(np.int64), 1, times.size - 3)
    fraction = grid_position - index
    weights = np.stack(
        [
            -fraction * (fraction - 1) * (fraction - 2) / 6,
            (fraction + 1) * (fraction - 1) * (fraction - 2) / 2,
            -(fraction + 1) * fraction * (fraction - 2) / 2,
            (fraction + 1) * fraction * (fraction - 1) / 6,
        ],
        axis=1,
    )
    return np.stack([index - 1, index, index + 1, index + 2], axis=1), weights


def merge_blocks(
    block_bounds: np.ndarray,
    block_heat_flux: np.ndarray,
    n_blocks: int,
    current_time: float,
    merge_ratio: float,
) -> int:
    """Merge adjacent history blocks in place, oldest first, while a merged block lasts at most
    ``merge_ratio`` times its age; merged blocks get the duration-weighted mean (energy is conserved).

    ``block_bounds[:n_blocks + 1]`` block boundaries, ``block_heat_flux[:n_blocks]`` [blocks x elements].
    Returns the new ``n_blocks``.
    """
    block = 0
    while block + 1 < n_blocks:
        start, middle, end = block_bounds[block], block_bounds[block + 1], block_bounds[block + 2]
        if end - start <= merge_ratio * (current_time - end):
            block_heat_flux[block] = block_heat_flux[block] * (
                (middle - start) / (end - start)
            ) + block_heat_flux[block + 1] * ((end - middle) / (end - start))
            block_heat_flux[block + 1 : n_blocks - 1] = block_heat_flux[block + 2 : n_blocks]
            block_bounds[block + 1 : n_blocks] = block_bounds[block + 2 : n_blocks + 1]
            n_blocks -= 1
        else:
            block += 1
    return n_blocks


@dataclass
class SegmentArrays:
    """Rock-contact elements as contiguous arrays (z axis up, surface at z = 0)."""

    start: np.ndarray  # [N, 3] start points [m]
    end: np.ndarray  # [N, 3] end points [m]
    radius: np.ndarray  # [N] borehole (rock-face) radius [m]

    def __post_init__(self) -> None:
        """Convert the arrays to C-contiguous float64 and check their shapes."""
        self.start = np.ascontiguousarray(self.start, dtype=np.float64)
        self.end = np.ascontiguousarray(self.end, dtype=np.float64)
        self.radius = np.ascontiguousarray(self.radius, dtype=np.float64)
        n_segments = self.radius.shape[0]
        if self.start.shape != (n_segments, 3) or self.end.shape != (n_segments, 3):
            raise ValueError("segment arrays must be [N, 3] with N = len(radius)")

    @property
    def n_segments(self) -> int:
        """Number of elements."""
        return int(self.radius.shape[0])

    @property
    def length(self) -> NDArray[np.float64]:
        """Element lengths [m]."""
        out: NDArray[np.float64] = np.linalg.norm(self.end - self.start, axis=1)
        return out

    @property
    def midpoint(self) -> NDArray[np.float64]:
        """Element midpoints [N, 3] [m]."""
        out: NDArray[np.float64] = 0.5 * (self.start + self.end)
        return out


@dataclass
class ResponseTables:
    """SBT step-response tables in the engine-neutral layout.

    ``self_step_response[i, g]`` and ``pair_step_response[p, g]`` are step responses F(times[g])
    [m K / W]; neighbour pairs are in CSR form by receiving element with
    0-based ``pair_row_offsets``/``pair_columns``. ``times`` is uniform in ln(t).
    """

    times: np.ndarray  # [G]
    self_step_response: np.ndarray  # [N, G]
    pair_row_offsets: np.ndarray  # [N + 1] int64
    pair_columns: np.ndarray  # [P] int64
    pair_step_response: np.ndarray  # [P, G]
    native: Any = field(default=None, repr=False)

    @property
    def n_elements(self) -> int:
        """Number of elements."""
        return int(self.self_step_response.shape[0])

    @property
    def n_pairs(self) -> int:
        """Number of stored neighbour pairs."""
        return int(self.pair_columns.shape[0])

    def pair_rows(self) -> np.ndarray:
        """Receiving element index of each stored pair."""
        return np.repeat(np.arange(self.n_elements), np.diff(self.pair_row_offsets))


class SBTBackend(abc.ABC):
    """Plug-and-play computational engine for the SBT rock model."""

    name: str = "abstract"

    @abc.abstractmethod
    def build_response_tables(
        self,
        segments: SegmentArrays,
        diffusivity: float,
        conductivity: float,
        self_table_log10_fourier_min: float,
        self_table_log10_step: float,
        self_table_response: np.ndarray,
        times: np.ndarray,
        options: KernelOptions,
    ) -> ResponseTables:
        """Self and neighbour step-response tables of ``segments`` on the time grid ``times``.

        ``self_table_log10_fourier_min``, ``self_table_log10_step`` and ``self_table_response``
        describe the tabulated cylinder-source response (see :func:`~clg_sam.rock_sbt.cylinder_table`);
        ``diffusivity`` is the rock thermal diffusivity [m2/s] and ``conductivity`` its thermal
        conductivity [W/(m K)].
        """

    @abc.abstractmethod
    def history(
        self,
        tables: ResponseTables,
        block_bounds: np.ndarray,
        block_heat_flux: np.ndarray,
        current_time: float,
    ) -> np.ndarray:
        """History term [K] at ``current_time`` of the blocks ``[block_bounds[k], block_bounds[k+1])``
        with heat extraction ``block_heat_flux[k]`` ([nb + 1] and [nb, N]):
        sum_k sum_j (q_jk - q_j,k-1) F_ij(current_time - block_bounds[k]).
        """

    def merge_blocks(
        self,
        block_bounds: np.ndarray,
        block_heat_flux: np.ndarray,
        n_blocks: int,
        current_time: float,
        merge_ratio: float,
    ) -> int:
        """Merge old history blocks in place (see :func:`merge_blocks`); returns the new block count."""
        return merge_blocks(block_bounds, block_heat_flux, n_blocks, current_time, merge_ratio)

    @abc.abstractmethod
    def rock_temperature_change(
        self,
        points: np.ndarray,
        segments: SegmentArrays,
        diffusivity: float,
        conductivity: float,
        block_start_times: np.ndarray,
        block_heat_flux: np.ndarray,
        evaluation_time: float,
        options: KernelOptions,
    ) -> np.ndarray:
        """Rock temperature change [K] at ``points`` [M, 3] at time ``evaluation_time``.

        ``block_heat_flux[:, k]`` [N, K] is the heat extraction from ``block_start_times[k]`` until the
        next start (or ``evaluation_time``).
        """

    def info(self) -> dict[str, Any]:
        """Backend name and build details, for logs and benchmarks."""
        return {"name": self.name}

    def warmup(self) -> None:
        """Trigger JIT compilation / lazy initialisation outside timed regions."""
        segments = SegmentArrays(
            start=np.array([[0.0, 0.0, -10.0], [0.0, 0.0, -60.0]]),
            end=np.array([[0.0, 0.0, -60.0], [0.0, 0.0, -110.0]]),
            radius=np.array([0.1, 0.1]),
        )
        from ..rock_sbt import cylinder_table, time_grid

        log10_fourier_min, log10_step, self_response = cylinder_table()
        options = KernelOptions(screening_tolerance=0.0)
        times = time_grid(3600.0, 4 * 3600.0, 4)
        tables = self.build_response_tables(
            segments, 1e-6, 2.5, log10_fourier_min, log10_step, self_response, times, options
        )
        self.history(tables, np.array([0.0, 3600.0]), np.ones((1, 2)), 7200.0)
        self.merge_blocks(np.array([0.0, 3600.0, 7200.0]), np.ones((2, 2)), 2, 7200.0, 0.1)
        self.rock_temperature_change(
            np.zeros((1, 3)) + [1.0, 0.0, -50.0],
            segments,
            1e-6,
            2.5,
            np.array([0.0, 3600.0]),
            np.ones((2, 2)),
            7200.0,
            options,
        )
