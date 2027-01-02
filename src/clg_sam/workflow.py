"""Run a case end to end: input file -> simulation(s) -> data files, figures and report.

    from clg_sam import run_case
    case_result = run_case("my_case.yaml")
    case_result.results["Rust"].outlet_temperature   # per-engine SimulationResult
    case_result.master                     # output/my_case/my_case.h5 (all results)
    case_result.report                     # path of report.md (if [output] report = true)

The same is available on the command line: ``clg-sam run my_case.yaml``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .io.case import Case, SectionSpec, load_case
from .orchestrator import SimulationResult, Simulator

if TYPE_CHECKING:
    from .viz.sections import Section


@dataclass
class CaseResult:
    """Outcome of :func:`run_case`: the case, its results per engine and the output paths."""

    case: Case
    results: dict[str, SimulationResult]  # {engine: SimulationResult}
    output_dir: Path
    master: Path
    report: Path | None
    elapsed_s: float

    @property
    def primary(self) -> SimulationResult:
        """Result of the case's primary engine."""
        return self.results[self.case.primary_engine]


def _custom_sections(case: Case, result: SimulationResult) -> list[Section]:
    """Build the custom sections of ``[output]`` from ``result``."""
    from .viz import sections

    out: list[Section] = []
    resolution = case.output.section_resolution
    for spec in case.output.custom_sections:
        params = spec.params
        if spec.kind == "plan":
            out.append(
                sections.plan_section(
                    result,
                    float(params["z_m"]),
                    (tuple(params["x_range_m"]), tuple(params["y_range_m"])),
                    (2 * resolution, resolution),
                    spec.name,
                    params.get("title"),
                )
            )
        elif spec.kind == "vertical":
            start_xy = list(params["from_xy_m"]) + [0.0]
            end_xy = list(params["to_xy_m"]) + [0.0]
            out.append(
                sections.vertical_section(
                    result,
                    start_xy,
                    end_xy,
                    tuple(params["z_range_m"]),
                    half_width=params.get("half_width_m"),
                    n=(2 * resolution, 2 * resolution),
                    name=spec.name,
                    title=params.get("title"),
                )
            )
        elif spec.kind == "cross":
            element = int(params["element"])
            n_elements = result.network.rock_segments.n_segments
            if not 0 <= element < n_elements:
                raise ValueError(
                    f"custom section '{spec.name}': element {element} out of range (0..{n_elements - 1})"
                )
            out.append(
                sections.cross_section(
                    result, element, float(params["half_width_m"]), resolution, spec.name, params.get("title")
                )
            )
    return out


def run_case(
    source: Case | str | Path | dict[str, Any],
    *,
    verbose: bool = True,
    output_dir: str | Path | None = None,
) -> CaseResult:
    """Load (if needed), run and post-process a case; returns a :class:`CaseResult`."""
    from .viz import full_report, run_backends

    case = source if isinstance(source, Case) else load_case(source)
    log = print if verbose else (lambda *_, **__: None)
    start_time = time.perf_counter()
    log(case.summary())
    if len(case.engines) > 1:
        log(f"\nrunning with {len(case.engines)} engines ...")
        results = run_backends(case.config, backends=case.engines)
    else:
        log(f"\nrunning with {case.engines[0]} ...")
        result = Simulator(case.config).run()
        results = {case.engines[0]: result}
    for name, result in results.items():
        bad = int((~result.converged).sum())
        log(
            f"  {name:5s}: {result.timings.wall:6.2f} s, "
            f"outlet temperature (end) = {result.outlet_temperature[-1]:.2f} degC"
            + (f", {bad} step(s) did not converge" if bad else "")
        )
        two_phase_steps, branches = result.two_phase()
        if two_phase_steps:
            log(
                f"  WARNING: liquid and vapour together in {two_phase_steps} of {result.time.size} steps "
                f"({', '.join(branches)}): the model is single-phase, friction and heat transfer there are "
                "not reliable; raise the inlet pressure to avoid it"
            )
    out = Path(output_dir) if output_dir else case.output.directory
    primary = results[case.primary_engine] if case.primary_engine in results else next(iter(results.values()))
    output_spec = case.output
    report = full_report(
        results,
        out,
        figures=output_spec.figures,
        formats=output_spec.formats,
        sections="auto" if output_spec.auto_sections else [],
        extra_sections=_custom_sections(case, primary),
        times=output_spec.times,
        results_table=output_spec.results_table,
        section_resolution=output_spec.section_resolution,
        figure_format=output_spec.figure_format,
        viewer=output_spec.viewer,
        report=output_spec.report,
        kernel_benchmark=output_spec.runtime_benchmark and len(results) > 0,
        runtime_repeats=output_spec.runtime_repeats,
        runtime_field_points=output_spec.runtime_field_points,
        engine=case.primary_engine if case.primary_engine in results else None,
        case=case,
        verbose=verbose,
    )
    from .io.outputs import master_path

    master = master_path(out)
    elapsed = time.perf_counter() - start_time
    log(f"\ndone in {elapsed:.1f} s -> {master}")
    return CaseResult(case, results, out, master, report if output_spec.report else None, elapsed)


__all__ = ["CaseResult", "SectionSpec", "run_case"]
