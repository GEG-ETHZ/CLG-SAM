"""Post-processing and visualisation: one function per figure (matplotlib only).

Every ``plot_*`` function takes a result or the ``{engine: result}`` mapping
from :func:`run_backends`, an optional ``path`` to save to, and returns the
matplotlib Figure. Catalogue with examples: docs/POSTPROCESSING.md.

    from clg_sam.viz import run_backends, plot_wellhead, plot_runtime, benchmark_engines
    results = run_backends(cfg)                         # Rust and the NumPy reference
    plot_wellhead(results, "wellhead.png")              # all engines overlaid
    plot_runtime(results, "runtime.png", kernels=benchmark_engines(results))

:func:`full_report` produces all figures, data files and a Markdown report in one call.
"""

from .compare import ALL_BACKENDS, agreement, benchmark_engines, run_backends
from .plots import (
    plot_3d,
    plot_cooled_radius,
    plot_energy,
    plot_engine_agreement,
    plot_heat_sources,
    plot_profiles,
    plot_pumping,
    plot_reference_comparison,
    plot_rock_temperature,
    plot_runtime,
    plot_schematic,
    plot_section,
    plot_storage_cycles,
    plot_well_profiles,
    plot_wellbore_build,
    plot_wellhead,
    section_fields,
    section_steps,
    snapshot_times,
)
from .report import full_report
from .sections import (
    Section,
    cross_section,
    default_sections,
    diffusion_length,
    evaluate_section,
    plan_section,
    vertical_section,
)
from .viewer import scene, write_viewer

__all__ = [
    "ALL_BACKENDS",
    "Section",
    "agreement",
    "benchmark_engines",
    "cross_section",
    "default_sections",
    "diffusion_length",
    "evaluate_section",
    "full_report",
    "plan_section",
    "plot_3d",
    "plot_cooled_radius",
    "plot_energy",
    "plot_engine_agreement",
    "plot_heat_sources",
    "plot_profiles",
    "plot_pumping",
    "plot_reference_comparison",
    "plot_rock_temperature",
    "plot_runtime",
    "plot_schematic",
    "plot_section",
    "plot_storage_cycles",
    "plot_well_profiles",
    "plot_wellbore_build",
    "plot_wellhead",
    "run_backends",
    "scene",
    "section_fields",
    "section_steps",
    "snapshot_times",
    "vertical_section",
    "write_viewer",
]
