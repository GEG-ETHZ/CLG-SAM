"""Optional interactive viewer: one standalone HTML file.

The page has a **View** menu with

* an interactive 3D view of the loop (time slider; fluid temperature, rock-wall
  temperature or heat flux) and the wellhead time series: needs internet for
  plotly.js (loaded from a CDN);
* every figure passed in ``figures``: embedded in the file, so they also work
  offline and the HTML can be e-mailed or archived on its own.

Nothing in CLG-SAM depends on it; the same data are in the CSV/JSON/HDF5
outputs::

    viz.write_viewer(results, "viewer.html", figures="output/my_case/figures")
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
from numpy.typing import ArrayLike

from ..io.outputs import _jsonable

if TYPE_CHECKING:
    from ..orchestrator import SimulationResult
    from .plots import Results

# a folder of figures, or image paths, or (title, path) pairs
FigureSource: TypeAlias = str | Path | Iterable[str | Path | tuple[str, str | Path]]

DAY = 86400.0


def scene(result: SimulationResult, max_frames: int = 240) -> dict[str, Any]:
    """Compact JSON-able bundle for interactive viewers."""
    net = result.network
    segs = net.rock_segments
    n = result.time.size
    idx = np.unique(np.linspace(0, n - 1, min(n, max_frames)).round().astype(int))
    branches = []
    for b in net.branches:
        nodes = np.concatenate([[net.cell_upstream_node[b.cells[0]]], net.cell_downstream_node[b.cells]])
        branches.append({"name": b.name, "nodes": nodes.tolist()})

    def rounded(values: ArrayLike, decimals: int = 3) -> Any:
        return np.round(np.asarray(values, dtype=float), decimals).tolist()

    return {
        "title": f"CLG-SAM: {net.topology} ({result.backend})",
        "topology": net.topology,
        "node_xyz": rounded(net.node_xyz, 2),
        "branches": branches,
        "elements": {"start": rounded(segs.start, 2), "end": rounded(segs.end, 2)},
        "period_names": result.period_names,
        "time_days_all": rounded(result.time / DAY, 4),
        "outlet_temperature_all": rounded(result.outlet_temperature),
        "inlet_temperature_all": rounded(result.inlet_temperature),
        "outlet_pressure_bar_all": rounded(result.outlet_pressure / 1e5),
        "rock_heat_flow_MW_all": rounded(result.rock_heat_flow / 1e6, 4),
        "frames": idx.tolist(),
        "node_temperature": rounded(result.node_temperature[idx], 2),
        "rock_wall_temperature": rounded(result.rock_wall_temperature[idx], 2),
        "rock_heat_flux": rounded(result.rock_heat_flux[idx], 1),
        "period": result.period[idx].tolist(),
    }


def _figure_list(figures: FigureSource | None) -> list[tuple[str, Path]]:
    """Normalise ``figures``: a folder, a list of paths, or a list of (title, path)."""
    if figures is None:
        return []
    if isinstance(figures, (str, Path)):
        folder = Path(figures)
        items = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".png", ".svg", ".jpg", ".jpeg"))
        return [(_title_from_name(p), p) for p in items]
    out: list[tuple[str, Path]] = []
    for f in figures:
        if isinstance(f, (tuple, list)):
            out.append((str(f[0]), Path(f[1])))
        else:
            out.append((_title_from_name(Path(f)), Path(f)))
    return out


def _title_from_name(p: Path) -> str:
    stem = p.stem
    if stem[:2].isdigit() and stem[2:3] == "_":
        stem = stem[3:]
    return stem.replace("_", " ")


def write_viewer(
    results: Results,
    path: str | Path,
    figures: FigureSource | None = None,
    max_frames: int = 240,
    engine: str | None = None,
) -> Path:
    """Write the standalone viewer HTML.

    ``results``: a result or ``{engine: result}`` (the 3D view uses ``engine``,
    default Rust). ``figures``: a folder of figures, a list of image paths, or
    a list of ``(title, path)``; PNG/SVG/JPG are embedded (PDF cannot be shown
    in a browser page and is skipped).
    """
    from .plots import _one

    result = _one(results, engine)
    template = (Path(__file__).parent / "viewer_template.html").read_text(encoding="utf-8")
    data = json.dumps(_jsonable(scene(result, max_frames)), separators=(",", ":"))
    mime = {".png": "image/png", ".svg": "image/svg+xml", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
    figs = []
    for title, p in _figure_list(figures):
        if p.suffix.lower() in mime and p.is_file():
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            figs.append(
                {"title": title, "file": p.name, "src": f"data:{mime[p.suffix.lower()]};base64,{b64}"}
            )
    html = template.replace("/*__SCENE__*/null", data).replace("/*__FIGS__*/[]", json.dumps(figs))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
