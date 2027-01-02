"""Pre-processing (input files) and result files.

* :func:`load_case` reads and validates an input file (YAML / JSON / TOML).
* :func:`write_template` writes an annotated input template to start from.
* :func:`write_outputs` writes the master result file ``<case>.h5`` (+ optional CSV/JSON/YAML).
* :func:`export_results_table` writes the key results at chosen times as one CSV table.
* :func:`load_results` rebuilds ``{engine: SimulationResult}`` from a master file, to plot without re-running.
* :func:`read_results` reads a master file back into dictionaries of arrays.
"""

from pathlib import Path

from .case import ENGINES, FIGURES, FORMATS, Case, InputError, OutputSpec, SectionSpec, load_case, read_input
from .outputs import (
    export_csv,
    export_hdf5,
    export_paraview,
    export_results_table,
    export_section,
    export_summary,
    master_path,
    read_results,
    summary,
    write_outputs,
)
from .saved import config_from_dict, config_to_dict, load_results

TEMPLATES = {"u-loop": "u_loop.yaml", "coaxial": "coaxial.yaml"}


def template_path(kind: str = "u-loop") -> Path:
    """Path of the packaged annotated template for ``kind`` = "u-loop" or "coaxial"."""
    try:
        return Path(__file__).parent / "templates" / TEMPLATES[kind]
    except KeyError:
        raise ValueError(f"unknown template {kind!r}; choose from {list(TEMPLATES)}") from None


def write_template(path: str | Path, kind: str = "u-loop", overwrite: bool = False) -> Path:
    """Copy the annotated YAML input template to ``path`` (``.yaml`` or ``.yml``)."""
    path = Path(path)
    if path.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError(f"the annotated templates are YAML: name the file {path.with_suffix('.yaml').name}")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists (use overwrite=True / --force)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template_path(kind).read_text(encoding="utf-8"), encoding="utf-8")
    return path


__all__ = [
    "Case",
    "ENGINES",
    "FIGURES",
    "FORMATS",
    "InputError",
    "OutputSpec",
    "SectionSpec",
    "config_from_dict",
    "config_to_dict",
    "export_csv",
    "export_hdf5",
    "export_paraview",
    "export_results_table",
    "export_section",
    "export_summary",
    "load_case",
    "load_results",
    "master_path",
    "read_input",
    "read_results",
    "summary",
    "template_path",
    "write_outputs",
    "write_template",
]
