"""Run one configuration with several SBT backends and quantify their agreement."""

from __future__ import annotations

import dataclasses
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import numpy as np

from ..backends import get_backend
from ..orchestrator import OperatingPeriod, SimulationConfig, SimulationResult, Simulator

ALL_BACKENDS = ("Rust", "NumPy")


def run_backends(
    config: SimulationConfig, backends: Sequence[str] = ALL_BACKENDS, verbose: bool = False
) -> dict[str, SimulationResult]:
    """Run ``config`` once per backend; unavailable backends are skipped with a warning.

    Returns ``{backend name: SimulationResult}`` in the order given. Before
    any timed run, each engine is warmed up and a
    two-step version of the case is run once (CoolProp tables, NumPy/SciPy
    code paths), so the reported timings compare the engines fairly.
    """
    available = []
    for name in backends:
        try:
            get_backend(name).warmup()
            available.append(name)
        except ImportError as exc:
            warnings.warn(f"backend {name} unavailable, skipped: {exc}", stacklevel=2)
    if not available:
        raise RuntimeError("no backend could run the simulation")
    warm = [
        OperatingPeriod(
            period.name,
            2 * config.time_step,
            period.fluid,
            period.mass_flow,
            period.inlet_temperature,
            period.inlet_pressure,
        )
        for period in config.periods
    ]
    Simulator(dataclasses.replace(config, periods=warm, backend=available[0])).run()
    out: dict[str, SimulationResult] = {}
    for name in available:
        cfg = dataclasses.replace(config, backend=name)
        try:
            start_time = time.perf_counter()
            res = Simulator(cfg).run(verbose=verbose)
            res.timings.wall = time.perf_counter() - start_time
        except ImportError as exc:  # pragma: no cover
            warnings.warn(f"backend {name} unavailable, skipped: {exc}", stacklevel=2)
            continue
        out[name] = res
        if verbose:
            print(f"[{name}] finished in {res.timings.wall:.2f} s")
    if not out:
        raise RuntimeError("no backend could run the simulation")
    return out


def agreement(results: Mapping[str, SimulationResult], reference: str = "NumPy") -> dict[str, Any]:
    """Largest differences of every backend against ``reference`` (or the first result)."""
    ref_name = reference if reference in results else next(iter(results))
    ref = results[ref_name]
    out: dict[str, Any] = {"reference": ref_name}
    for name, result in results.items():
        if name == ref_name:
            continue
        out[name] = {
            "outlet_temperature_max_abs_K": float(
                np.max(np.abs(result.outlet_temperature - ref.outlet_temperature))
            ),
            "outlet_pressure_max_abs_Pa": float(np.max(np.abs(result.outlet_pressure - ref.outlet_pressure))),
            "node_temperature_max_abs_K": float(
                np.max(np.abs(result.node_temperature - ref.node_temperature))
            ),
            "rock_wall_temperature_max_abs_K": float(
                np.max(np.abs(result.rock_wall_temperature - ref.rock_wall_temperature))
            ),
            "rock_heat_flux_max_abs_W_m": float(np.max(np.abs(result.rock_heat_flux - ref.rock_heat_flux))),
            "iterations_identical": bool(np.array_equal(result.iterations, ref.iterations)),
        }
    return out


def benchmark_engines(
    results: SimulationResult | dict[str, SimulationResult],
    engines: Sequence[str] | None = None,
    repeats: int = 3,
    field_points: int = 400,
) -> dict[str, dict[str, float]]:
    """Time the isolated SBT kernels of every engine on the geometry and history of a finished case.

    Measures (best of ``repeats``):

    * ``"response tables"`` — building the self/neighbour step-response tables;
    * ``"history (all steps)"`` — the history convolution evaluated once per time step,
      exactly as during the simulation;
    * ``f"3D field ({field_points} pts)"`` — rock temperature at points around the wells at
      the end of the run.

    ``results`` is a result or ``{engine: result}``; the rock history of the first one is
    used for all engines, so they do identical work. Returns ``{engine: {task: seconds}}``.
    """
    first = results if not isinstance(results, dict) else next(iter(results.values()))
    if engines is None:
        engines = list(results) if isinstance(results, dict) else list(ALL_BACKENDS)
    rock_model = first.rock_model
    segs = rock_model.segments
    self_table_log10_fourier_min, self_table_log10_step, self_table_response = rock_model._self_response_table
    # the response-table time grid, built by the first step of the finished case
    times = cast(np.ndarray, rock_model.times)
    last_step = rock_model.n_steps
    end_time = rock_model.step_end_times[last_step]
    rng = np.random.default_rng(0)
    # observation points scattered around the wells (within a few diffusion lengths)
    rock_diffusion_length = max(2.0 * np.sqrt(rock_model.rock.diffusivity * end_time), 1.0)
    block_start_times, block_heat_extraction = rock_model.blocks(last_step)
    block_bounds = np.append(block_start_times, end_time)
    block_heat_transposed = np.ascontiguousarray(block_heat_extraction.T)
    evaluation_time = float(end_time + rock_model.step_sizes[-1])
    element_index = rng.integers(0, segs.n_segments, field_points)
    position_fraction = rng.random(field_points)[:, None]
    element_points = segs.start[element_index] + position_fraction * (
        segs.end[element_index] - segs.start[element_index]
    )
    observation_points = np.ascontiguousarray(
        element_points + rng.normal(0.0, 2.0 * rock_diffusion_length, (field_points, 3))
    )
    field_key = f"3D field ({field_points} pts)"
    out: dict[str, dict[str, float]] = {}
    for name in engines:
        try:
            be = get_backend(name)
        except ImportError as exc:
            warnings.warn(f"backend {name} unavailable, skipped: {exc}", stacklevel=2)
            continue
        be.warmup()

        def best(fn: Callable[[], object]) -> float:
            best_time = float("inf")
            for _ in range(repeats):
                start_time = time.perf_counter()
                fn()
                best_time = min(best_time, time.perf_counter() - start_time)
            return best_time

        rock = rock_model.rock

        def build_tables() -> Any:
            return be.build_response_tables(
                segs,
                rock.diffusivity,
                rock.conductivity,
                self_table_log10_fourier_min,
                self_table_log10_step,
                self_table_response,
                times,
                rock_model.options,
            )

        tabs = build_tables()
        out[name] = {
            "response tables": best(build_tables),
            "history (all steps)": best(
                lambda: [
                    be.history(tabs, block_bounds, block_heat_transposed, evaluation_time)
                    for _ in range(last_step)
                ]
            ),
            field_key: best(
                lambda: be.rock_temperature_change(
                    observation_points,
                    segs,
                    rock.diffusivity,
                    rock.conductivity,
                    block_start_times,
                    block_heat_extraction,
                    float(end_time),
                    rock_model.options,
                )
            ),
        }
    return out
