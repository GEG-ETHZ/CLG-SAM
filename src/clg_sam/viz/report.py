"""Batch post-processing: the master file ``<case>.h5`` plus selected figures, extras and a Markdown report.

This is a convenience wrapper around the individual ``plot_*`` functions and
:func:`clg_sam.io.write_outputs`; anything it does can also be done one
line at a time (see docs/POSTPROCESSING.md).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..io.case import DEFAULT_RESULTS_TABLE, FIGURES, KEY_FIGURES
from ..io.outputs import _jsonable, write_outputs
from . import plots
from .compare import agreement, benchmark_engines
from .sections import Section, default_sections
from .viewer import write_viewer

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from ..io.case import Case
    from ..orchestrator import SimulationResult
    from .plots import Results
    from .sections import FloatArray

DAY = 86400.0


def full_report(  # noqa: C901
    results: Results,
    outdir: str | Path,
    *,
    figures: Sequence[str] | str = "key",
    formats: Sequence[str] = (),
    sections: Sequence[Section] | str = "auto",
    extra_sections: Sequence[Section] = (),
    times: str | Sequence[float | str] = "auto",
    results_table: float | str | Sequence[float | str] = DEFAULT_RESULTS_TABLE,
    section_resolution: int = 121,
    figure_format: str = "png",
    viewer: bool = False,
    report: bool = True,
    kernel_benchmark: bool = True,
    runtime_repeats: int = 3,
    runtime_field_points: int = 400,
    engine: str | None = None,
    case: Case | None = None,
    write_data: bool = True,
    verbose: bool = True,
) -> Path:
    """Write the master file ``<outdir>/<outdir name>.h5``, the results table, figures and ``report.md``.

    Parameters mirror the ``[output]`` table of the input file:
    ``figures`` ("key" = wellhead, energy, well and along-hole profiles, one rock section; "all";
    or names from :data:`clg_sam.io.case.FIGURES`). Section figures are drawn for every plane; "key"
    draws one automatic plane (a cross-section of the wells) and every ``extra_sections`` plane. All
    planes are stored in the master file.
    ``formats`` (extra csv, json, yaml exports), ``sections`` ("auto", or a list of
    :class:`Section`), ``extra_sections`` (added to the automatic ones),
    ``times``: when the profile and section figures are drawn and the sections stored ("auto",
    "period_ends", "end" or a list of times, see :func:`clg_sam.viz.snapshot_times`),
    ``results_table``: times of the rows of ``results_table.csv`` (an interval, a list of times or
    "none", see :func:`clg_sam.io.export_results_table`),
    ``viewer`` (HTML).
    ``case``: the :class:`~clg_sam.io.Case`, stored in the master file's ``/input``.
    ``write_data=False`` only draws (e.g. for results loaded from a master file).
    Returns the path of ``report.md`` (or of the master file if ``report=False``).
    """
    results_by_engine = plots._as_mapping(results)
    res = plots._one(results_by_engine, engine)
    primary = next(k for k, v in results_by_engine.items() if v is res)
    one_plane = isinstance(figures, str) and figures == "key"
    figures = (
        {"all": FIGURES, "key": KEY_FIGURES, "none": ()}.get(figures, figures)
        if isinstance(figures, str)
        else tuple(figures or ())
    )
    out = Path(outdir)
    fig_dir = out / "figures"
    log = print if verbose else (lambda *_, **__: None)
    start_time = time.perf_counter()
    made: list[tuple[str, Path]] = []
    plt = plots._plt()

    def fig(key: str, title: str, fn: Callable[..., Figure | None], *args: Any, **kw: Any) -> None:
        if key not in figures:
            return
        path = fig_dir / f"{len(made) + 1:02d}_{kw.pop('stem', key)}.{figure_format}"
        figure = fn(*args, path=path, **kw)
        if figure is not None:
            plt.close(figure)
            made.append((title, path))
            log(f"  figure  {path.name}")

    log(f"post-processing '{res.network.topology}' -> {out}")
    fig("schematic", "Schematic: plan and side view", plots.plot_schematic, res)
    fig(
        "schematic",
        "Rock temperature around the wells at the end",
        plots.plot_rock_temperature,
        res,
        stem="schematic_end",
    )
    fig("wellbore_build", "Radial build-up of the wellbore", plots.plot_wellbore_build, res)
    fig("3d", "3D view, fluid temperature at the end", plots.plot_3d, res, stem="3d_fluid")
    fig(
        "3d", "3D view, rock-wall temperature at the end", plots.plot_3d, res, quantity="wall", stem="3d_wall"
    )
    fig("wellhead", "Wellhead conditions (all engines overlaid)", plots.plot_wellhead, results_by_engine)
    fig("energy", "Energy exchanged with the rock per period", plots.plot_energy, res)
    fig("storage_cycles", "Energy stored and recovered per cycle", plots.plot_storage_cycles, res)
    fig("heat_sources", "Where the heat comes from", plots.plot_heat_sources, res, times=times)
    fig("pumping", "Pressure loss, pump power and pumping energy", plots.plot_pumping, res)
    fig(
        "well_profiles",
        "Pressure and temperature of the wells and laterals",
        plots.plot_well_profiles,
        res,
        times=times,
    )
    fig("profiles", "Along-hole profiles", plots.plot_profiles, res, times=times)

    sec_data: list[tuple[Section, list[int], list[FloatArray]]] = []
    if isinstance(sections, str) and sections != "auto":
        raise ValueError(f'sections must be "auto" or a list of Section, not {sections!r}')
    secs: list[Section] = (
        list(default_sections(res, n_cross=section_resolution))
        if isinstance(sections, str)
        else list(sections or [])
    )
    secs += list(extra_sections)
    drawn = {id(s) for s in secs}
    if one_plane and secs:
        key = next((s for s in secs if s.name.startswith("cross")), secs[0])  # shows the halo best
        drawn = {id(key)} | {id(s) for s in extra_sections}
    if not write_data:  # nothing is stored: evaluate only the planes that are drawn
        secs = [s for s in secs if id(s) in drawn and "sections" in figures]
    if secs:
        steps = plots.section_steps(res, times)
        for sec in secs:
            section_start_time = time.perf_counter()
            fields = plots.section_fields(res, sec, steps)
            sec_data.append((sec, steps, fields))
            if id(sec) in drawn:
                fig(
                    "sections",
                    f"Rock temperature: {sec.title}",
                    plots.plot_section,
                    res,
                    sec,
                    times=times,
                    fields=fields,
                    stem=f"section_{sec.name}",
                )
            log(
                f"          ({sec.name}: {sec.points().shape[0]} points x {len(steps)} times, "
                f"{time.perf_counter() - section_start_time:.1f} s)"
            )

    fig(
        "cooled_radius",
        "How far the temperature change reaches into the rock",
        plots.plot_cooled_radius,
        res,
        times=times,
    )

    comparison: dict[str, Any] = {
        "engines": list(results_by_engine),
        "primary": primary,
        "timings_s": {name: _jsonable(result.timings) for name, result in results_by_engine.items()},
    }
    if len(results_by_engine) > 1:
        comparison["simulation"] = agreement(results_by_engine)
        fig("engine_agreement", "Engine agreement", plots.plot_engine_agreement, results_by_engine)
    kernels: dict[str, dict[str, float]] | None = None
    if "runtime" in figures:
        if kernel_benchmark:
            log("  timing  isolated engine kernels ...")
            kernels = benchmark_engines(
                results_by_engine, repeats=runtime_repeats, field_points=runtime_field_points
            )
            comparison["kernels_s"] = kernels
        fig("runtime", "Engine run-time comparison", plots.plot_runtime, results_by_engine, kernels=kernels)
    out.mkdir(parents=True, exist_ok=True)
    if write_data and "json" in formats:
        (out / "comparison.json").write_text(json.dumps(_jsonable(comparison), indent=2), encoding="utf-8")

    from ..io.outputs import master_path

    if write_data:
        files = write_outputs(
            results_by_engine,
            out,
            formats=formats,
            sections=sec_data,
            case=case,
            comparison=comparison,
            results_table=results_table,
        )
        log(f"  results {files[0]}")
        if results_table != "none":
            log(f"  table   {files.pop(1).name}")
        if formats:
            log(f"          (+ {len(files) - 1} more files: {', '.join(formats)})")
    files = [master_path(out)]
    viewer_path = write_viewer(res, out / "viewer.html", figures=made) if viewer else None
    if viewer_path:
        log(f"  viewer  {viewer_path.name}")
    if not report:
        return files[0]
    path = out / "report.md"
    _write_markdown(path, results_by_engine, primary, made, comparison, kernels, viewer_path, files[0])
    log(f"  report  {path}  ({time.perf_counter() - start_time:.1f} s)")
    return path


def _write_markdown(
    path: Path,
    results_by_engine: Mapping[str, SimulationResult],
    primary: str,
    figs: Sequence[tuple[str, Path]],
    comparison: Mapping[str, Any],
    kernels: Mapping[str, Mapping[str, float]] | None,
    viewer_path: Path | None,
    master: Path,
) -> None:
    res = results_by_engine[primary]
    energy_balance = res.energy_balance()
    md_lines = [f"# {res.network.topology}: simulation report", ""]
    md_lines.append(f"- Network: {res.network.summary()}")
    step_lengths_hours = res.step_length / 3600
    md_lines.append(
        f"- Steps: {res.time.size}, "
        + (
            f"{step_lengths_hours[0]:g} h"
            if np.ptp(step_lengths_hours) < 1e-9
            else f"{step_lengths_hours.min():.3g}-{step_lengths_hours.max():.3g} h"
        )
        + f", {res.time[-1] / DAY:.2f} days"
    )
    shown = res.config.periods[:12]
    md_lines.append(
        f"- Periods ({len(res.config.periods)}): "
        + "; ".join(
            f"{period.name} ({period.duration / DAY:g} d, "
            f"{period.fluid if isinstance(period.fluid, str) else 'constant-property fluid'}, "
            f"{period.mass_flow:g} kg/s, {period.inlet_temperature:g} degC, "
            f"{period.inlet_pressure / 1e5:g} bar)"
            for period in shown
        )
        + (" ..." if len(res.config.periods) > len(shown) else "")
    )
    md_lines.append(
        f"- Final wellhead: outlet temperature = {res.outlet_temperature[-1]:.2f} degC, "
        f"outlet pressure = {res.outlet_pressure[-1] / 1e5:.2f} bar, "
        f"heat from rock = {res.rock_heat_flow[-1] / 1e6:.3f} MW"
    )
    md_lines.append(
        f"- Energy-balance residual: {energy_balance['relative_residual']:.1e}; "
        f"unconverged steps: {int(np.sum(~res.converged))}"
    )
    md_lines.append(
        f"- Figures drawn with the **{primary}** engine; "
        f"all results ({', '.join(results_by_engine)}) in `{master.name}`"
    )
    md_lines += [
        "",
        "## Engines",
        "",
        "| engine | wall [s] | tables [s] | history [s] | CoolProp [s] | sparse solve [s] |",
        "|---|---|---|---|---|---|",
    ]
    for engine_name, result in results_by_engine.items():
        timings = result.timings
        md_lines.append(
            f"| {engine_name} | {timings.wall:.2f} | {timings.engine_build:.3f} | "
            f"{timings.engine_history:.3f} | {timings.properties:.2f} | {timings.linear_solve:.2f} |"
        )
    if kernels:
        tasks = list(next(iter(kernels.values())))
        md_lines += [
            "",
            "Isolated engine kernels on this case (best of repeats):",
            "",
            "| engine | " + " | ".join(f"{task} [s]" for task in tasks) + " |",
            "|---" * (len(tasks) + 1) + "|",
        ]
        for engine_name, kernel_times in kernels.items():
            md_lines.append(
                f"| {engine_name} | " + " | ".join(f"{kernel_times[task]:.4f}" for task in tasks) + " |"
            )
    if "simulation" in comparison:
        ref = comparison["simulation"]["reference"]
        md_lines += ["", f"Largest differences against {ref}:", ""]
        for engine_name, differences in comparison["simulation"].items():
            if engine_name != "reference":
                md_lines.append(
                    f"- {engine_name}: outlet temperature "
                    f"{differences['outlet_temperature_max_abs_K']:.1e} K, "
                    f"fluid temperature {differences['node_temperature_max_abs_K']:.1e} K, "
                    f"rock-wall temperature {differences['rock_wall_temperature_max_abs_K']:.1e} K, "
                    f"heat flux {differences['rock_heat_flux_max_abs_W_m']:.1e} W/m, "
                    f"identical iterations: {differences['iterations_identical']}"
                )
    if viewer_path:
        md_lines += [
            "",
            f"Interactive viewer with all figures in one file: [{viewer_path.name}]({viewer_path.name}) "
            "(open it in a web browser; the 3D view loads plotly.js from the internet).",
        ]
    md_lines += ["", "## Figures"]
    for title, figure_path in figs:
        md_lines += ["", f"### {title}", "", f"![{title}]({figure_path.relative_to(path.parent).as_posix()})"]
    md_lines.append("")
    path.write_text("\n".join(md_lines), encoding="utf-8")
