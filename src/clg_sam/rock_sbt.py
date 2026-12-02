"""Slender-Body-Theory (SBT) rock model: the semi-analytical reservoir response.

The rock around every heat-exchanging element is an infinite (or, with image
sources, semi-infinite) homogeneous conductor initially at the geotherm
``T0(z) = T_surface + G * depth``. Heat extraction ``q`` [W/m] (positive for
energy production, negative while hot fluid charges the rock) is piecewise
constant in time, so the borehole-wall temperature follows from the
superposition of step responses ``F_ij(t)`` (Beckers et al., 2015, Proc. R.
Soc. A 471:20150494):

    T_b,i(t) = T0_i - sum_k sum_j (q_j^k - q_j^(k-1)) F_ij(t - t_k)

* ``F_ij`` is tabulated once on a logarithmic time grid and interpolated, so
  time steps may have any length (variable time stepping).
* Old pulses can be merged into longer blocks with their time-averaged ``q``
  (load aggregation; ``KernelOptions.merge_pulses``), which bounds the work per
  step for long simulations.
* The current step is treated implicitly: ``T_b = T0 - h - A q`` with the
  history term ``h`` of all completed blocks and the current-pulse matrix
  ``A_ij = F_ij(dt_now)`` (``SBTRockModel.response_matrix``).

See docs/METHODOLOGY.md and docs/ENGINE_SPEC.md.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray
from scipy.special import j1, y1

from .backends import KernelOptions, ResponseTables, SBTBackend, SegmentArrays
from .backends.base import interpolation_weights as interpolation_weights  # re-exported
from .backends.base import merge_blocks as merge_blocks  # re-exported


@lru_cache(maxsize=4)
def cylinder_table(
    log10_fourier_min: float = -6.0, log10_fourier_max: float = 10.0, n_points: int = 801
) -> tuple[float, float, NDArray[np.float64]]:
    """Dimensionless infinite-cylinder-source response on a uniform log10(Fo) grid.

    g_cyl(Fo) = 2/pi^3 * int_0^inf (1 - exp(-u^2 Fo)) / (u^3 (J1(u)^2 + Y1(u)^2)) du

    (Carslaw & Jaeger; borehole-wall temperature rise is q'/k * g_cyl). The
    integral is evaluated with the trapezoidal rule in ln(u) on a fine grid
    plus the analytical large-u tail pi/(2U). Returns ``(log10_fourier_min, log10_step, response)``.
    """
    log10_fourier = np.linspace(log10_fourier_min, log10_fourier_max, n_points)
    fourier = 10.0**log10_fourier
    log_u = np.linspace(math.log(1e-12), math.log(1e5), 12001)
    u = np.exp(log_u)
    log_u_step = log_u[1] - log_u[0]
    base = 1.0 / (u**2 * (j1(u) ** 2 + y1(u) ** 2))  # integrand in ln(u) measure / (1 - e^..)
    weights = np.full(u.shape, log_u_step)
    weights[0] = weights[-1] = 0.5 * log_u_step
    response = np.empty(n_points)
    for i, fourier_i in enumerate(fourier):
        integrand = -np.expm1(-(u**2) * fourier_i) * base
        response[i] = integrand @ weights + math.pi / (2 * u[-1])
    response *= 2.0 / math.pi**3
    log10_step = float(log10_fourier[1] - log10_fourier[0])
    response.setflags(write=False)
    return float(log10_fourier_min), log10_step, response


@lru_cache(maxsize=4)
def line_source_table(
    log10_fourier_min: float = -6.0, log10_fourier_max: float = 10.0, n_points: int = 801
) -> tuple[float, float, NDArray[np.float64]]:
    """Infinite line source seen at the wall, g_ils(Fo) = E1(1 / (4 Fo)) / (4 pi), on the cylinder-table grid.

    Used for ``self_response = "line"`` in place of :func:`cylinder_table` (same layout).
    """
    from scipy.special import exp1

    log10_fourier = np.linspace(log10_fourier_min, log10_fourier_max, n_points)
    response = exp1(1.0 / (4.0 * 10.0**log10_fourier)) / (4 * math.pi)
    response.setflags(write=False)
    return float(log10_fourier_min), float(log10_fourier[1] - log10_fourier[0]), response


@dataclass
class RockProperties:
    """Homogeneous, isotropic rock and undisturbed geotherm."""

    conductivity: float = 2.8  # k [W/m/K]
    density: float = 2700.0  # rho [kg/m^3]
    heat_capacity: float = 900.0  # c [J/kg/K]
    surface_temperature: float = 15.0  # [degC]
    geothermal_gradient: float = 0.035  # [K/m]

    @property
    def diffusivity(self) -> float:
        """Thermal diffusivity k / (rho c) [m^2/s]."""
        return self.conductivity / (self.density * self.heat_capacity)

    def initial_temperature(self, z: np.ndarray) -> np.ndarray:
        """Geotherm at elevation z (z <= 0 below the surface) [degC]."""
        return self.surface_temperature - self.geothermal_gradient * np.asarray(z)


@dataclass
class EngineTimers:
    """Wall-clock time [s] spent in the engine, per operation, and the number of history calls."""

    build: float = 0.0
    history: float = 0.0
    field: float = 0.0
    history_calls: int = 0

    @property
    def total(self) -> float:
        """Total engine time [s]."""
        return self.build + self.history + self.field


def time_grid(min_time: float, max_time: float, points_per_decade: int) -> np.ndarray:
    """Logarithmic table times covering [min_time, max_time] with one spare point on each side."""
    log_step = math.log(10.0) / points_per_decade
    log_first = math.log(0.5 * min_time) - log_step
    n_points = int(math.ceil((math.log(2.0 * max_time) - log_first) / log_step)) + 2
    out: NDArray[np.float64] = np.exp(log_first + log_step * np.arange(max(n_points, 4)))
    return out


class SBTRockModel:
    """Time-superposition rock model attached to a set of rock-contact elements.

    Steps may have any length and need not be known in advance: ``begin_step(time_step)`` sets the
    length of the next step, ``commit(heat_flux)`` stores its converged heat extraction.
    ``step_sizes`` (all steps of a planned run) or ``horizon`` [s] size the step-response table; it is
    rebuilt automatically when a run goes beyond it or uses a shorter step.
    """

    def __init__(
        self,
        segments: SegmentArrays,
        rock: RockProperties,
        backend: SBTBackend,
        step_sizes: ArrayLike | None = None,
        options: KernelOptions | None = None,
        build: bool = True,
        horizon: float | None = None,
        min_step: float | None = None,
    ) -> None:
        """Set up the history storage and, if ``build``, the step-response tables.

        Args:
            segments: Rock-contact elements.
            rock: Rock properties and geotherm.
            backend: Computational engine.
            step_sizes: Planned step lengths [s], if known; they size the response table.
            options: Kernel options; defaults to :class:`KernelOptions`.
            build: Build the response tables now.
            horizon: Simulated time [s] the table must cover, if ``step_sizes`` is not given.
            min_step: Shortest step [s] the table must resolve, if ``step_sizes`` is not given.
        """
        self.segments, self.rock, self.backend = segments, rock, backend
        self.options = options or KernelOptions()
        planned = None if step_sizes is None else np.asarray(step_sizes, dtype=np.float64).ravel()
        self._planned_steps = planned  # planned step lengths [s], if known
        self._min_time_step = float(  # shortest step the table resolves [s]
            min_step if min_step is not None else (planned.min() if planned is not None else 3600.0)
        )
        self._time_horizon = float(  # longest time the table covers [s]
            horizon if horizon is not None else (planned.sum() if planned is not None else 365 * 86400.0)
        )
        capacity = max(planned.size if planned is not None else 0, 64)
        # step boundaries [s]; step_end_times[:n_steps + 1] are used
        self.step_end_times = np.zeros(capacity + 1)
        # converged heat extraction of every step [N, steps]; heat_flux_history[:, :n_steps] are used
        self.heat_flux_history = np.zeros((self.n_elements, capacity))
        self._block_bounds = np.zeros(capacity + 1)  # history blocks (merged when enabled): boundaries
        self._block_heat_flux = np.zeros((capacity, self.n_elements))  # and heat extraction [blocks, N]
        self._n_blocks = 0  # number of history blocks in use
        self.n_steps = 0
        self._next_time_step: float | None = None  # length of the next step, once begin_step set it
        # tabulated self response (log10 Fo of the first point, log10 spacing, response)
        self._self_response_table = (
            line_source_table() if self.options.self_response == "line" else cylinder_table()
        )
        self.timers = EngineTimers()
        self.initial_rock_temperature = self.rock.initial_temperature(self.segments.midpoint[:, 2])
        self.tables: ResponseTables | None = None
        self.times: np.ndarray | None = None
        # current-pulse matrix, cached for the step length _response_matrix_time_step
        self._response_matrix: sp.csr_matrix | None = None
        self._response_matrix_time_step: float | None = None
        self.n_pairs = 0
        if build:
            self._build()

    def _build(self) -> None:
        start = time.perf_counter()
        self.times = time_grid(self._min_time_step, self._time_horizon, self.options.time_points_per_decade)
        log10_fourier_min, log10_step, self_response = self._self_response_table
        self.tables = self.backend.build_response_tables(
            self.segments,
            self.rock.diffusivity,
            self.rock.conductivity,
            log10_fourier_min,
            log10_step,
            self_response,
            self.times,
            self.options,
        )
        self.timers.build += time.perf_counter() - start
        self.n_pairs = self.tables.n_pairs
        self._response_matrix_time_step = None

    @classmethod
    def from_history(
        cls,
        segments: SegmentArrays,
        rock: RockProperties,
        backend: SBTBackend,
        step_sizes: ArrayLike,
        options: KernelOptions | None,
        heat_flux_history: ArrayLike,
        n_pairs: int = 0,
    ) -> SBTRockModel:
        """Rock model of a finished run, restored from its heat-flux history [steps x elements].

        The response tables are not rebuilt (``tables`` is None): the 3D rock field
        (:meth:`temperature_field`) needs only the history, the geometry and the options.
        """
        self = cls(segments, rock, backend, step_sizes, options, build=False)
        heat_flux = np.asarray(heat_flux_history, dtype=np.float64)
        steps = np.asarray(step_sizes, dtype=np.float64)
        self.heat_flux_history[:, : heat_flux.shape[0]] = heat_flux.T
        self.step_end_times[1 : steps.size + 1] = np.cumsum(steps)
        self.n_steps = heat_flux.shape[0]
        self.n_pairs = int(n_pairs)
        return self

    @property
    def n_elements(self) -> int:
        """Number of rock-contact elements."""
        return self.segments.n_segments

    @property
    def step_sizes(self) -> np.ndarray:
        """Lengths of the completed steps [s]."""
        return np.diff(self.step_end_times[: self.n_steps + 1])

    @property
    def time_step(self) -> float:
        """Length of the current (next uncommitted) step [s]."""
        if self._next_time_step is not None:
            return self._next_time_step
        if self._planned_steps is not None and self.n_steps < self._planned_steps.size:
            return float(self._planned_steps[self.n_steps])
        raise RuntimeError("call begin_step(time_step) before the first step")

    def begin_step(self, time_step: float) -> None:
        """Set the length of the next step; extends the response table if the run outgrows it."""
        time_step = float(time_step)
        self._next_time_step = time_step
        end_time = float(self.step_end_times[self.n_steps]) + time_step
        if self.tables is not None and (
            time_step < self._min_time_step * (1 - 1e-12) or end_time > self._time_horizon * (1 + 1e-12)
        ):
            self._min_time_step = min(self._min_time_step, time_step)
            self._time_horizon = max(2.0 * self._time_horizon, end_time)
            self._build()

    def _grow(self) -> None:
        capacity = self.heat_flux_history.shape[1]
        self.heat_flux_history = np.concatenate(
            [self.heat_flux_history, np.zeros((self.n_elements, capacity))], axis=1
        )
        self.step_end_times = np.concatenate([self.step_end_times, np.zeros(capacity)])
        self._block_bounds = np.concatenate([self._block_bounds, np.zeros(capacity)])
        self._block_heat_flux = np.concatenate(
            [self._block_heat_flux, np.zeros((capacity, self.n_elements))], axis=0
        )

    @property
    def response_matrix(self) -> sp.csr_matrix:
        """Current-pulse matrix A_ij = F_ij(time_step) (sparse)."""
        time_step = self.time_step
        if self._response_matrix_time_step != time_step:
            tables = self.tables
            assert tables is not None and self.times is not None, "response tables not built"
            grid_index, grid_weights = interpolation_weights(np.array([time_step]), self.times)
            self_response = tables.self_step_response[:, grid_index[0]] @ grid_weights[0]
            pair_response = tables.pair_step_response[:, grid_index[0]] @ grid_weights[0]
            n_elements = self.n_elements
            self._response_matrix = sp.csr_matrix(
                (
                    np.concatenate([self_response, pair_response]),
                    (
                        np.concatenate([np.arange(n_elements), tables.pair_rows()]),
                        np.concatenate([np.arange(n_elements), tables.pair_columns]),
                    ),
                ),
                shape=(n_elements, n_elements),
            )
            self._response_matrix_time_step = time_step
        return self._response_matrix

    def history_inputs(self) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        """Block history and the end of the current step.

        Returns:
            (block bounds [nb + 1] [s], block heat flux [nb, N] [W/m], end of the current step [s]).
        """
        n_blocks = self._n_blocks
        return (
            self._block_bounds[: n_blocks + 1],
            self._block_heat_flux[:n_blocks],
            float(self._block_bounds[n_blocks] + self.time_step),
        )

    def history_term(self) -> np.ndarray:
        """Wall-temperature drop [K] at the end of the current step caused by all completed blocks."""
        if self._n_blocks == 0:
            return np.zeros(self.n_elements)
        assert self.tables is not None, "response tables not built"
        start = time.perf_counter()
        history = self.backend.history(self.tables, *self.history_inputs())
        self.timers.history += time.perf_counter() - start
        self.timers.history_calls += 1
        return history

    def commit(self, heat_flux: np.ndarray) -> None:
        """Store the converged heat extraction of the current step."""
        time_step = self.time_step
        if (
            self.n_steps >= self.heat_flux_history.shape[1]
            or self._n_blocks >= self._block_heat_flux.shape[0]
        ):
            self._grow()
        heat_flux = np.asarray(heat_flux, dtype=np.float64)
        self.heat_flux_history[:, self.n_steps] = heat_flux
        self.step_end_times[self.n_steps + 1] = self.step_end_times[self.n_steps] + time_step
        n_blocks = self._n_blocks
        self._block_heat_flux[n_blocks] = heat_flux
        self._block_bounds[n_blocks + 1] = self.step_end_times[self.n_steps + 1]
        self._n_blocks = n_blocks + 1
        self.n_steps += 1
        self._next_time_step = None
        if self.options.merge_pulses:
            self._n_blocks = self.backend.merge_blocks(
                self._block_bounds,
                self._block_heat_flux,
                self._n_blocks,
                float(self._block_bounds[self._n_blocks]),
                self.options.merge_ratio,
            )

    def wall_temperature(self, heat_flux: np.ndarray, history: np.ndarray) -> NDArray[np.float64]:
        """Borehole-wall temperature [degC] for the current-step heat extraction and history term."""
        out: NDArray[np.float64] = self.initial_rock_temperature - history - self.response_matrix @ heat_flux
        return out

    def blocks(self, n_steps: int | None = None) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """History of the first ``n_steps`` steps, merged when enabled.

        Returns:
            (block start times [K], heat flux [N, K]).
        """
        n_steps = self.n_steps if n_steps is None else int(n_steps)
        bounds = self.step_end_times[: n_steps + 1].copy()
        heat_flux = np.ascontiguousarray(self.heat_flux_history[:, :n_steps].T)
        n_blocks = n_steps
        if self.options.merge_pulses:
            n_blocks = self.backend.merge_blocks(
                bounds, heat_flux, n_steps, float(bounds[n_steps]), self.options.merge_ratio
            )
        return np.ascontiguousarray(bounds[:n_blocks]), np.ascontiguousarray(heat_flux[:n_blocks].T)

    def temperature_field(self, points: np.ndarray, n_steps: int | None = None) -> np.ndarray:
        """Rock temperature [degC] at points [M, 3] after ``n_steps`` completed steps (default: now)."""
        n_steps = self.n_steps if n_steps is None else int(n_steps)
        if not 0 <= n_steps <= self.n_steps:
            raise ValueError(f"n_steps must be within 0..{self.n_steps}")
        start = time.perf_counter()
        points = np.ascontiguousarray(points, dtype=np.float64)
        temperature_change = np.zeros(points.shape[0])
        if n_steps:
            block_start_times, block_heat_flux = self.blocks(n_steps)
            temperature_change = self.backend.rock_temperature_change(
                points,
                self.segments,
                self.rock.diffusivity,
                self.rock.conductivity,
                block_start_times,
                np.ascontiguousarray(block_heat_flux),
                float(self.step_end_times[n_steps]),
                self.options,
            )
        self.timers.field += time.perf_counter() - start
        return self.rock.initial_temperature(points[:, 2]) + temperature_change
