"""Benchmark and validation driver: ``clg-sam benchmark``.

Also ``python -m clg_sam benchmark``.

Runs a multi-day cyclic thermal-storage scenario with water for two AGS
topologies (hot charging, shut-in soak, then energy extraction, repeated for
``--cycles`` cycles) with the Rust engine (``--engines`` can add the NumPy
reference), then reports

* wall-clock and per-component timings (engine table build, history
  convolution, 3D field evaluation, CoolProp, sparse solves);
* numerical agreement of the engine against the NumPy/SciPy reference
  implementation (response tables, history convolution, 3D field);
* physical diagnostics (energy balance, stored / recovered heat);
* an engine stress test with a long-horizon (multi-year, daily step)
  interference matrix and a 3D rock-temperature field evaluation.

Results go to ``--outdir`` (Markdown report, JSON, figures).
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from .geometry import CoaxialWell, FlowNetwork, MultilateralULoop
    from .orchestrator import OperatingPeriod
    from .rock_sbt import RockProperties


def _configure_threads(n: int) -> None:
    # must happen before the rayon thread pool starts
    os.environ.setdefault("RAYON_NUM_THREADS", str(n))


# ---------------------------------------------------------------------------
# scenario definitions
# ---------------------------------------------------------------------------


def uloop_case() -> tuple[str, CoaxialWell | MultilateralULoop, float]:
    """Benchmark U-loop: title, well and mass flow [kg/s]."""
    from .geometry import (
        CEMENT,
        STEEL,
        MultilateralULoop,
        WallLayer,
        WellSection,
        fan_lateral,
        vertical_trajectory,
    )

    depth, spacing = 2500.0, 2000.0
    injector = vertical_trajectory(depth, x=0.0, max_length=100.0)
    producer = vertical_trajectory(depth, x=spacing, max_length=100.0)
    laterals = [
        fan_lateral(injector[-1], producer[-1], offset, taper=0.25, n_segments=20)
        for offset in (-75.0, 0.0, 75.0)
    ]
    cased = WellSection(0.1080, [WallLayer(0.0110, STEEL, "casing"), WallLayer(0.0250, CEMENT, "cement")])
    openhole = WellSection(0.1080, [])
    well = MultilateralULoop(
        injector,
        producer,
        laterals,
        vertical_section=cased,
        lateral_section=openhole,
        lateral_allocation=[0.4, 0.35, 0.25],
        balance_laterals=True,
        junction_segment_length=100.0,  # uniform segments: timings comparable between versions
    )
    return "Multilateral U-loop (3 curved laterals, 2.5 km TVD)", well, 25.0


def coaxial_case() -> tuple[str, CoaxialWell | MultilateralULoop, float]:
    """Benchmark coaxial well: title, well and mass flow [kg/s]."""
    from .geometry import CoaxialWell, minimum_curvature, resample_polyline

    # vertical to 2 km, build 3 deg / 30 m to horizontal, 1 km lateral (minimum-curvature survey)
    measured_depth = np.concatenate([[0.0, 2000.0], 2000.0 + np.arange(1, 31) * 30.0, [2900.0 + 1000.0]])
    inclination = np.concatenate([[0.0, 0.0], np.arange(1, 31) * 3.0, [90.0]])
    azimuth = np.full(measured_depth.size, 90.0)
    trajectory = resample_polyline(minimum_curvature(measured_depth, inclination, azimuth), 100.0)
    well = CoaxialWell(trajectory, flow="CXA", max_segment_length=100.0)
    return "Coaxial CXA (2 km vertical + build + 1 km horizontal)", well, 15.0


def schedule(
    mass_flow: float, cycles: int, charge_days: float, soak_days: float, extract_days: float
) -> list[OperatingPeriod]:
    """Storage cycles with water: hot charging, shut-in soak, extraction, ``cycles`` times.

    At 150 bar the water stays liquid everywhere, so the single-phase model holds in every step.
    """
    from .orchestrator import OperatingPeriod

    day = 86400.0
    periods = []
    for cycle in range(1, cycles + 1):
        sfx = f"-{cycle}" if cycles > 1 else ""
        periods.append(OperatingPeriod(f"charge{sfx}", charge_days * day, "Water", mass_flow, 160.0, 150e5))
        periods.append(OperatingPeriod(f"soak{sfx}", soak_days * day, "Water", 0.0, 15.0, 150e5))
        periods.append(OperatingPeriod(f"extract{sfx}", extract_days * day, "Water", mass_flow, 35.0, 150e5))
    return periods


def rock() -> RockProperties:
    """Rock properties of the benchmark cases."""
    from .rock_sbt import RockProperties

    return RockProperties(
        conductivity=2.8,
        density=2650.0,
        heat_capacity=920.0,
        surface_temperature=15.0,
        geothermal_gradient=0.035,
    )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _format_duration(seconds: float) -> str:
    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} us"
    if seconds < 1:
        return f"{seconds * 1e3:.1f} ms"
    return f"{seconds:.2f} s"


def _best_of(fn: Callable[[], Any], n: int = 3) -> tuple[float, Any]:
    """Shortest wall time [s] of ``n`` calls of ``fn``, and the last return value."""
    best = float("inf")
    out = None
    for _ in range(n):
        start_time = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - start_time)
    return best, out


def available_engines(names: Iterable[str]) -> dict[str, dict[str, Any]]:
    """Load and warm up the named engines; skip (and report) those that are not installed."""
    from .backends import get_backend

    out = {}
    for name in names:
        try:
            start_time = time.perf_counter()
            backend = get_backend(name)
            load_time = time.perf_counter() - start_time
            start_time = time.perf_counter()
            backend.warmup()
            out[backend.name] = {
                "backend": backend,
                "load_s": load_time,
                "warmup_s": time.perf_counter() - start_time,
                "info": backend.info(),
            }
        except Exception as exc:  # pragma: no cover - environment dependent
            print(f"  ! engine {name} unavailable: {exc}")
    return out


def field_grid(
    case_key: str, network: FlowNetwork, nx: int, ny: int
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    str,
    str,
    list[tuple[ArrayLike, ArrayLike]],
    NDArray[np.bool_],
]:
    """Observation grid resolving the near-well thermal halo.

    U-loop: plan view at the lateral depth around the injector-toe junction,
    where the three laterals share rock volume (cross-well interference).
    Coaxial: vertical cross-section through the middle of the horizontal leg.
    Returns (grid_h, grid_v, points, xlabel, ylabel, overlay_lines, inside_mask): the grids of the
    horizontal and vertical plot axes from ``np.meshgrid``.
    """
    segs = network.rock_segments
    borehole_radius = float(segs.radius.max())
    if case_key == "uloop":
        plane_z = float(np.min(segs.start[:, 2]))
        junction_x = float(segs.start[np.argmin(segs.start[:, 2]), 0])
        x = np.linspace(junction_x - 6.0, junction_x + 90.0, nx)
        y = np.linspace(-12.0, 12.0, ny)
        grid_x, grid_y = np.meshgrid(x, y)
        points = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.full(grid_x.size, plane_z)])
        in_plane = (np.abs(segs.start[:, 2] - plane_z) < 1) & (np.abs(segs.end[:, 2] - plane_z) < 1)
        lines: list[tuple[ArrayLike, ArrayLike]] = [
            ([start[0], end[0]], [start[1], end[1]])
            for start, end in zip(segs.start[in_plane], segs.end[in_plane])
        ]
        # mask points inside a borehole (distance to any lateral axis < borehole radius)
        axis_start, axis_end = segs.start[in_plane][:, :2], segs.end[in_plane][:, :2]
        xy = points[:, None, :2]
        axis = (axis_end - axis_start)[None]
        along = np.clip(np.sum((xy - axis_start[None]) * axis, axis=2) / np.sum(axis * axis, axis=2), 0, 1)
        distance = np.linalg.norm(xy - (axis_start[None] + along[..., None] * axis), axis=2).min(axis=1)
        inside_uloop = (distance < borehole_radius).reshape(grid_x.shape)
        return grid_x, grid_y, points, "x [m] (plan view at lateral depth)", "y [m]", lines, inside_uloop
    # coaxial: section normal to the horizontal leg (direction +x) at its mid-length
    horizontal = np.where(np.abs(segs.start[:, 2] - segs.end[:, 2]) < 1e-6)[0]
    k = horizontal[len(horizontal) // 2] if horizontal.size else segs.n_segments - 1
    center = segs.midpoint[k]
    y = np.linspace(-4.0, 4.0, nx)
    z = np.linspace(center[2] - 4.0, center[2] + 4.0, ny)
    grid_y, grid_z = np.meshgrid(y, z)
    points = np.column_stack([np.full(grid_y.size, center[0]), grid_y.ravel(), grid_z.ravel()])
    inside = np.hypot(grid_y, grid_z - center[2]) < borehole_radius
    angle = np.linspace(0, 2 * np.pi, 100)
    lines = [(borehole_radius * np.cos(angle), center[2] + borehole_radius * np.sin(angle))]
    return grid_y, grid_z, points, f"y [m] (section x = {center[0]:.0f} m)", "z [m]", lines, inside


# ---------------------------------------------------------------------------
# main benchmark
# ---------------------------------------------------------------------------


def run_case(  # noqa: C901
    case_key: str,
    args: argparse.Namespace,
    engines: dict[str, dict[str, Any]],
    outdir: Path,
    report: dict[str, Any],
) -> dict[str, Any]:
    """Run one benchmark case with every engine; add its timings and agreement to ``report``."""
    from .backends import KernelOptions, get_backend
    from .orchestrator import SimulationConfig, Simulator
    from .utils import compare_results, plot_field_slices, plot_profiles, plot_time_series, table_agreement

    title, well, mass_flow = uloop_case() if case_key == "uloop" else coaxial_case()
    periods = schedule(mass_flow, args.cycles, args.charge_days, args.soak_days, args.extract_days)
    print(f"\n=== {title} ===")
    # untimed warm-up (CoolProp tables, NumPy/SciPy code paths) so run order does not bias timings
    from .orchestrator import OperatingPeriod

    warm = [
        OperatingPeriod(
            period.name,
            2 * args.time_step,
            period.fluid,
            period.mass_flow,
            period.inlet_temperature,
            period.inlet_pressure,
        )
        for period in periods
    ]
    Simulator(
        SimulationConfig(
            well=well, rock=rock(), periods=warm, time_step=args.time_step, backend=next(iter(engines))
        )
    ).run()
    results: dict[str, Any] = {}
    for name in engines:
        cfg = SimulationConfig(
            well=well,
            rock=rock(),
            periods=periods,
            time_step=args.time_step,
            backend=name,
            kernel=KernelOptions(screening_tolerance=1e-6),
        )
        sim = Simulator(cfg)
        if not results:
            print(f"  network: {sim.network.summary()}")
            print(
                f"  steps: {cfg.step_sizes().size} x {args.time_step:g} s; "
                f"interacting rock pairs: {sim.rock.n_pairs}"
            )
        start_time = time.perf_counter()
        result = sim.run(verbose=args.verbose)
        result.timings.wall = time.perf_counter() - start_time + sim.setup_time
        n_bad = int(np.sum(~result.converged))
        print(
            f"  [{name:5s}] wall {result.timings.wall:7.2f} s | "
            f"engine build {_format_duration(result.timings.engine_build)}, "
            f"history {_format_duration(result.timings.engine_history)} | "
            f"CoolProp {_format_duration(result.timings.properties)}, "
            f"linear {_format_duration(result.timings.linear_solve)} | "
            f"mean Picard it {result.iterations.mean():.2f}"
            + (f" | {n_bad} steps hit max iterations" if n_bad else "")
        )
        results[name] = result

    names = list(results)
    first = results[names[0]]
    rep: dict[str, Any] = {
        "title": title,
        "network": first.network.summary(),
        "steps": int(first.time.size),
        "time_step_s": args.time_step,
        "pairs": int(first.rock_model.tables.n_pairs),
        "runs": {},
        "agreement": {},
    }
    for name, result in results.items():
        energy_balance = result.energy_balance()
        rep["runs"][name] = {
            "timings": asdict(result.timings),
            "engine_total_s": result.timings.engine_total,
            "history_calls": result.rock_model.timers.history_calls,
            "mean_iterations": float(result.iterations.mean()),
            "unconverged_steps": int(np.sum(~result.converged)),
            "two_phase_steps": result.two_phase()[0],
            "energy": energy_balance,
            "outlet_temperature_final": float(result.outlet_temperature[-1]),
            "outlet_pressure_final_bar": float(result.outlet_pressure[-1] / 1e5),
        }
    if len(names) == 2:
        rep["agreement"]["coupled_" + "_vs_".join(names)] = compare_results(
            results[names[0]], results[names[1]]
        )

    # engine-level agreement against the NumPy reference on the final history
    reference_backend = get_backend("NumPy")
    reference_tables = None
    if args.reference:
        rock_model = first.rock_model
        log10_fourier_min, log10_fourier_step, self_response = rock_model._self_response_table
        start_time = time.perf_counter()
        reference_tables = reference_backend.build_response_tables(
            rock_model.segments,
            rock_model.rock.diffusivity,
            rock_model.rock.conductivity,
            log10_fourier_min,
            log10_fourier_step,
            self_response,
            rock_model.times,
            rock_model.options,
        )
        rep["numpy_reference_build_s"] = time.perf_counter() - start_time
        # the finished run has no next step yet: evaluate the history one time step after its end
        block_starts, block_heat_flux = rock_model.blocks()
        end_time = float(rock_model.step_end_times[rock_model.n_steps])
        history_inputs = (
            np.append(block_starts, end_time),
            np.ascontiguousarray(block_heat_flux.T),
            end_time + args.time_step,
        )
        reference_history = reference_backend.history(reference_tables, *history_inputs)
        for name, result in results.items():
            agreement = table_agreement(result.rock_model.tables, reference_tables)
            history = result.rock_model.backend.history(result.rock_model.tables, *history_inputs)
            agreement["history_max_rel"] = float(
                np.max(np.abs(history - reference_history)) / (np.max(np.abs(reference_history)) or 1.0)
            )
            rep["agreement"][f"{name}_vs_NumPy_engine"] = agreement

    # rock temperature field (3D Green's function superposition)
    if args.field:
        grid_h, grid_v, points, x_label, y_label, lines, inside = field_grid(
            case_key, first.network, args.field_nx, args.field_ny
        )
        period_ends = first.period_end_steps()
        period_names = first.period_names
        picks = [i for i, n in enumerate(period_names) if n.startswith("charge") or n.startswith("extract")][
            :2
        ]
        slices: dict[int, Any] = {}
        rep["field"] = {"points": int(points.shape[0]), "times": {}}
        for name, result in results.items():
            field_time = 0.0
            for period_index in picks:
                start_time = time.perf_counter()
                rock_field = result.rock_temperature(points, step=period_ends[period_index]).reshape(
                    grid_h.shape
                )
                field_time += time.perf_counter() - start_time
                slices.setdefault(period_index, {})[name] = rock_field
            rep["field"]["times"][name] = field_time
            print(
                f"  [{name:5s}] rock field: {points.shape[0]} points x {len(picks)} times in "
                f"{_format_duration(field_time)}"
            )
        if len(names) == 2:
            max_difference = max(
                float(np.max(np.abs(slices[period_index][names[0]] - slices[period_index][names[1]])))
                for period_index in picks
            )
            rep["agreement"]["field_max_abs_K_" + "_vs_".join(names)] = max_difference
        if args.reference:
            rock_model = first.rock_model
            period_index = picks[-1]
            slice_temperature = slices[period_index][names[0]].ravel()
            # check the points with the largest disturbance (plus a few random ones)
            geotherm_temperature = rock_model.rock.initial_temperature(points[:, 2])
            order = np.argsort(-np.abs(slice_temperature - geotherm_temperature))
            sample = np.unique(
                np.concatenate([order[:30], np.random.default_rng(1).choice(points.shape[0], 10)])
            )
            block_starts, block_heat_flux = rock_model.blocks(period_ends[period_index])
            reference_change = reference_backend.rock_temperature_change(
                points[sample],
                rock_model.segments,
                rock_model.rock.diffusivity,
                rock_model.rock.conductivity,
                block_starts,
                block_heat_flux,
                float(rock_model.step_end_times[period_ends[period_index]]),
                rock_model.options,
            )
            reference_temperature = geotherm_temperature[sample] + reference_change
            rep["agreement"]["field_reference_points"] = int(sample.size)
            rep["agreement"]["field_reference_max_temperature_difference_K"] = float(
                np.max(np.abs(reference_change))
            )
            for name in names:
                rep["agreement"][f"field_{name}_vs_NumPy_max_abs_K"] = float(
                    np.max(np.abs(slices[period_index][name].ravel()[sample] - reference_temperature))
                )
        geotherm_grid = first.rock_model.rock.initial_temperature(points[:, 2]).reshape(grid_h.shape)
        panels = []
        for period_index in picks:
            temperature_difference = slices[period_index][names[0]] - geotherm_grid
            if inside is not None:
                temperature_difference = np.where(inside, np.nan, temperature_difference)
            panels.append(
                (
                    f"end of {period_names[period_index]}, "
                    f"t = {first.time[period_ends[period_index] - 1] / 86400:.1f} d",
                    grid_h,
                    grid_v,
                    temperature_difference,
                )
            )
        plot_field_slices(panels, outdir / f"{case_key}_rock_field.png", x_label, y_label, lines)

    plot_time_series(list(results.values()), outdir / f"{case_key}_time_series.png", title=title)
    period_ends = first.period_end_steps()
    plot_profiles(first, period_ends[: min(3, len(period_ends))], outdir / f"{case_key}_profiles.png")
    report["cases"][case_key] = rep
    return results


def engine_stress(  # noqa: C901
    args: argparse.Namespace, engines: dict[str, dict[str, Any]], outdir: Path, report: dict[str, Any]
) -> list[dict[str, Any]]:
    """Long-horizon interference matrix + full history march + 3D field on the U-loop geometry.

    Two variants: ``screened`` keeps the physically relevant pairs
    (F_ij(t_max) >= 1e-6 F_ii) and ``dense`` keeps all N(N-1) pairs.
    """
    from .backends import KernelOptions, get_backend
    from .geometry import build_network
    from .rock_sbt import SBTRockModel, cylinder_table, time_grid
    from .utils import plot_engine_timings, table_agreement

    _, well, _ = uloop_case()
    net = build_network(well)
    segs = net.rock_segments
    rock_properties = rock()
    time_step = 86400.0
    n_days = int(round(args.stress_years * 365.25))
    log10_fourier_min, log10_fourier_step, self_response = cylinder_table()
    times = time_grid(time_step, n_days * time_step, 32)
    # seasonal charge / discharge cycle with element-wise variation (bi-directional heat flux)
    step_times = np.arange(n_days) * time_step
    rng = np.random.default_rng(7)
    amplitude = 80.0 + 20.0 * rng.random(segs.n_segments)
    heat_flux = np.ascontiguousarray(
        amplitude[:, None] * np.sin(2 * np.pi * step_times[None, :] / (365.25 * 86400)) + 20.0
    )
    plane_z = float(np.min(segs.start[:, 2]))
    grid_x, grid_y = np.meshgrid(
        np.linspace(-200, 2200, args.stress_field_nx), np.linspace(-250, 250, args.stress_field_ny)
    )
    points = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.full(grid_x.size, plane_z)])
    print(
        f"\n=== Engine stress test: {segs.n_segments} elements, {n_days} daily lags "
        f"({args.stress_years:g} years) ==="
    )
    report["stress"] = {
        "elements": segs.n_segments,
        "lags": n_days,
        "years": args.stress_years,
        "variants": {},
    }
    rows: list[dict[str, Any]] = []
    variants = [("screened", 1e-6)] + ([("dense", 0.0)] if args.stress_dense else [])
    for variant, cutoff in variants:
        opts = KernelOptions(screening_tolerance=cutoff)
        rep: dict[str, Any] = {"screening_tolerance": cutoff, "engines": {}}
        tables_by_engine, histories, fields = {}, {}, {}
        for name, engine in engines.items():
            backend = engine["backend"]
            build_time, tables = _best_of(
                lambda: backend.build_response_tables(
                    segs,
                    rock_properties.diffusivity,
                    rock_properties.conductivity,
                    log10_fourier_min,
                    log10_fourier_step,
                    self_response,
                    times,
                    opts,
                ),
                n=args.repeat,
            )

            def march() -> tuple[Any, SBTRockModel]:
                model = SBTRockModel(
                    segs, rock_properties, backend, np.full(n_days, time_step), opts, build=False
                )
                model.tables = tables
                history = None
                for m in range(n_days - 1):  # one history evaluation per step, as in a simulation
                    model.commit(heat_flux[:, m])
                    history = model.history_term()
                return history, model

            march_time, (last_history, model) = _best_of(march, n=args.repeat)
            history_inputs = model.history_inputs()
            single_history_time, _ = _best_of(lambda: backend.history(tables, *history_inputs), n=5)
            entry: dict[str, Any] = {
                "build_s": build_time,
                "march_s": march_time,
                "single_history_s": single_history_time,
                "pairs": tables.n_pairs,
                "table_MB": (tables.self_step_response.nbytes + tables.pair_step_response.nbytes) / 1e6,
            }
            macs = (segs.n_segments + tables.n_pairs) * times.size * (n_days - 1)
            entry["march_GMAC_per_s"] = macs / march_time / 1e9
            pulse_starts = np.arange(n_days - 1) * time_step
            if variant == "screened":
                entry["field_s"], fields[name] = _best_of(
                    lambda: backend.rock_temperature_change(
                        points,
                        segs,
                        rock_properties.diffusivity,
                        rock_properties.conductivity,
                        pulse_starts,
                        np.ascontiguousarray(heat_flux[:, : n_days - 1]),
                        (n_days - 1) * time_step,
                        opts,
                    ),
                    n=args.repeat,
                )
            tables_by_engine[name], histories[name] = tables, last_history
            rep["engines"][name] = entry
            print(
                f"  [{name:5s}] {variant:8s} tables {_format_duration(build_time)} "
                f"({tables.n_pairs} pairs, {entry['table_MB']:.0f} MB)"
                f" | march {n_days - 1} steps {_format_duration(march_time)} "
                f"({entry['march_GMAC_per_s']:.2f} GMAC/s)"
                f" | last-step history {_format_duration(single_history_time)}"
                + (
                    f" | field {points.shape[0]} pts {_format_duration(entry['field_s'])}"
                    if "field_s" in entry
                    else ""
                )
            )
        names = list(engines)
        rep["agreement"] = {}
        if len(names) == 2:
            a, b = names
            rep["agreement"]["tables"] = table_agreement(tables_by_engine[a], tables_by_engine[b])
            rep["agreement"]["history_max_rel"] = float(
                np.max(np.abs(histories[a] - histories[b])) / np.max(np.abs(histories[b]))
            )
            if fields:
                rep["agreement"]["field_max_abs_K"] = float(np.max(np.abs(fields[a] - fields[b])))
        if args.reference and fields:
            reference_backend = get_backend("NumPy")
            sample = np.random.default_rng(3).choice(points.shape[0], size=25, replace=False)
            reference_field = reference_backend.rock_temperature_change(
                points[sample],
                segs,
                rock_properties.diffusivity,
                rock_properties.conductivity,
                pulse_starts,
                np.ascontiguousarray(heat_flux[:, : n_days - 1]),
                (n_days - 1) * time_step,
                opts,
            )
            for name in names:
                rep["agreement"][f"field_{name}_vs_NumPy_max_abs_K"] = float(
                    np.max(np.abs(fields[name][sample] - reference_field))
                )
        report["stress"]["variants"][variant] = rep
        for task, key in (("table build", "build_s"), ("history march", "march_s"), ("3D field", "field_s")):
            if all(key in rep["engines"][n] for n in engines):
                rows.append({"task": f"{task} ({variant})", **{n: rep["engines"][n][key] for n in engines}})
        del tables_by_engine, histories
    plot_engine_timings(rows, outdir / "engine_timings.png")
    return rows


def write_markdown(report: dict[str, Any], path: Path) -> None:  # noqa: C901
    """Write the benchmark report as Markdown."""
    md_lines: list[str] = []
    write = md_lines.append
    write("# CLG-SAM: Rust engine benchmark\n")
    machine = report["machine"]
    write(f"- Machine: {machine['platform']}, {machine['cpus']} logical CPUs, Python {machine['python']}")
    for name, engine in report["engines"].items():
        write(
            f"- **{name}** engine: {engine['info']}; load {engine['load_s']:.2f} s, "
            f"first-call warm-up {engine['warmup_s']:.2f} s"
        )
    args = report["args"]
    write(
        f"- Scenario: {args['cycles']} cycle(s) with water: charging at 160 degC ({args['charge_days']} d) "
        "-> shut-in soak "
        f"({args['soak_days']} d) -> extraction at 35 degC ({args['extract_days']} d); "
        f"dt = {args['time_step']:g} s\n"
    )
    for case in report["cases"].values():
        write(f"## {case['title']}\n")
        write(
            f"{case['network']}; {case['steps']} steps; {case['pairs']} interacting element pairs "
            "(screening tolerance 1e-6)\n"
        )
        write(
            "| engine | wall [s] | engine build [s] | engine history [s] | CoolProp [s] | sparse solve [s] | "
            "mean Picard it | energy residual | outlet temperature end [degC] |"
        )
        write("|---|---|---|---|---|---|---|---|---|")
        for name, run in case["runs"].items():
            timings = run["timings"]
            write(
                f"| {name} | {timings['wall']:.2f} | {timings['engine_build']:.4f} | "
                f"{timings['engine_history']:.4f} | "
                f"{timings['properties']:.2f} | {timings['linear_solve']:.2f} | "
                f"{run['mean_iterations']:.2f} | "
                f"{run['energy']['relative_residual']:.1e} | {run['outlet_temperature_final']:.3f} |"
            )
        write("")
        if case.get("field"):
            write(
                "Rock-field evaluation ("
                + str(case["field"]["points"])
                + " points x 2 times): "
                + ", ".join(f"{n} {v:.3f} s" for n, v in case["field"]["times"].items())
                + "\n"
            )
        first_energy = next(iter(case["runs"].values()))["energy"]
        write("Energy exchanged with the rock (positive = extracted from rock):\n")
        prefix = "rock_heat_"
        for k, v in first_energy.items():
            if k.startswith(prefix) and k != "rock_heat_J":
                write(f"- {k[len(prefix) : -2]}: {v / 3.6e9:.2f} MWh")
        write("")
        write("Numerical agreement:\n")
        for k, v in case["agreement"].items():
            write(f"- `{k}`: {v}")
        write("")
    if "stress" in report:
        stress = report["stress"]
        write(
            f"## Engine stress test ({stress['elements']} elements, "
            f"{stress['lags']} daily lags = {stress['years']:g} years)\n"
        )
        write(
            "Seasonal bi-directional heat-flux history on the U-loop geometry; every step evaluates the full "
            "history convolution, as inside a simulation.\n"
        )
        write(
            "| variant | engine | table build [s] | pairs | tables [MB] | history march [s] | GMAC/s | "
            "last-step history [ms] | 3D field [s] |"
        )
        write("|---|---|---|---|---|---|---|---|---|")
        for variant_name, variant in stress["variants"].items():
            for engine_name, entry in variant["engines"].items():
                field_time = f"{entry['field_s']:.3f}" if "field_s" in entry else "-"
                write(
                    f"| {variant_name} | {engine_name} | {entry['build_s']:.3f} | {entry['pairs']} | "
                    f"{entry['table_MB']:.0f} | "
                    f"{entry['march_s']:.3f} | "
                    f"{entry['march_GMAC_per_s']:.2f} | {entry['single_history_s'] * 1e3:.2f} | "
                    f"{field_time} |"
                )
        write("")
        for variant_name, variant in stress["variants"].items():
            if len(variant["engines"]) == 2:
                a, b = list(variant["engines"])
                entry_a, entry_b = variant["engines"][a], variant["engines"][b]
                parts = [
                    f"{k} {entry_b[key] / entry_a[key]:.2f}x"
                    for k, key in (("build", "build_s"), ("march", "march_s"), ("field", "field_s"))
                    if key in entry_a
                ]
                write(f"- {variant_name}: {b} time / {a} time: " + ", ".join(parts))
            for k, val in variant["agreement"].items():
                write(f"  - `{k}`: {val}")
        write("")
    write("Figures: " + ", ".join(sorted(png.name for png in path.parent.glob("*.png"))))
    path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the engine benchmark from the command line; returns the exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--engines", default="Rust", help="comma-separated engines to benchmark (Rust, NumPy)"
    )
    parser.add_argument("--cases", default="uloop,coaxial", help="comma-separated cases (uloop, coaxial)")
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--charge-days", type=float, default=3.0)
    parser.add_argument("--soak-days", type=float, default=0.5)
    parser.add_argument("--extract-days", type=float, default=3.0)
    parser.add_argument("--time-step", type=float, default=1800.0, help="time step [s]")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--no-field", dest="field", action="store_false")
    parser.add_argument("--field-nx", type=int, default=161)
    parser.add_argument("--field-ny", type=int, default=81)
    parser.add_argument(
        "--no-reference",
        dest="reference",
        action="store_false",
        help="skip the NumPy reference accuracy checks",
    )
    parser.add_argument("--no-stress", dest="stress", action="store_false")
    parser.add_argument("--stress-years", type=float, default=5.0)
    parser.add_argument(
        "--no-stress-dense",
        dest="stress_dense",
        action="store_false",
        help="skip the dense (all element pairs) stress variant",
    )
    parser.add_argument("--stress-field-nx", type=int, default=49)
    parser.add_argument("--stress-field-ny", type=int, default=21)
    parser.add_argument("--repeat", type=int, default=2, help="best-of repetitions for stress timings")
    parser.add_argument("--outdir", default="results")
    parser.add_argument("--quick", action="store_true", help="tiny run for smoke testing")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    if unknown := sorted(set(cases) - {"uloop", "coaxial"}):
        parser.error(f"unknown case {', '.join(unknown)}; choose from uloop, coaxial")
    if not cases:
        parser.error("--cases is empty; choose from uloop, coaxial")
    if args.quick:
        args.cycles, args.charge_days, args.soak_days, args.extract_days = 1, 0.5, 0.25, 0.5
        args.time_step, args.field_nx, args.field_ny, args.stress_years = 3600.0, 25, 11, 0.25
        args.stress_field_nx, args.stress_field_ny, args.repeat = 13, 7, 1
    _configure_threads(args.threads)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("CLG-SAM engine benchmark")
    print(f"  threads per engine: {args.threads}")
    engines = available_engines([e.strip() for e in args.engines.split(",") if e.strip()])
    for name, engine in engines.items():
        print(
            f"  {name:5s}: {engine['info']} | load {engine['load_s']:.2f} s, "
            f"warm-up {engine['warmup_s']:.2f} s"
        )
    if not engines:
        print("no engine available")
        return 1
    report = {
        "machine": {
            "platform": platform.platform(),
            "cpus": os.cpu_count(),
            "python": sys.version.split()[0],
        },
        "engines": {
            name: {"info": engine["info"], "load_s": engine["load_s"], "warmup_s": engine["warmup_s"]}
            for name, engine in engines.items()
        },
        "args": vars(args),
        "cases": {},
    }
    start_time = time.perf_counter()
    for case in cases:
        run_case(case, args, engines, outdir, report)
    if args.stress:
        engine_stress(args, engines, outdir, report)
    report["total_benchmark_s"] = time.perf_counter() - start_time

    from .utils import write_json

    write_json(report, outdir / "benchmark.json")
    write_markdown(report, outdir / "benchmark_report.md")
    print("\n" + (outdir / "benchmark_report.md").read_text(encoding="utf-8"))
    print(f"report: {outdir / 'benchmark_report.md'}  (total {report['total_benchmark_s']:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
