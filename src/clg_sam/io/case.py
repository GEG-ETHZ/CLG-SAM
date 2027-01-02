"""Input files: read, validate and turn an AGS case description into a simulation.

A *case* is one input file describing the
well, the rock, the operating schedule, the numerical options and the
requested outputs. Start from an annotated template::

    clg-sam init my_case.yaml --type u-loop     # or --type coaxial
    clg-sam check my_case.yaml                  # validate without running
    clg-sam run my_case.yaml

or from Python::

    from clg_sam.io import load_case
    case = load_case("my_case.yaml")
    case.config        # SimulationConfig
    case.output        # OutputSpec

Official formats: YAML for files written by people (commented templates),
JSON (or a Python dict) for machine-to-machine exchange such as TANGO. TOML
with the same keys is also accepted. YAML is read the YAML 1.2 way (``1e-6``
is a number, only ``true``/``false`` are booleans), see :func:`read_input`.

All quantities carry their unit in the key name (``depth_m``,
``inlet_pressure_bar``, ``duration_days`` ...). Validation collects every
problem in the file and reports them together, with suggestions for
misspelled keys.
"""

from __future__ import annotations

import csv
import difflib
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from ..backends import KernelOptions
from ..fluid_dynamics import FRICTION_MODELS, SolverOptions
from ..geometry import (
    CoaxialWell,
    MultilateralULoop,
    WallLayer,
    WellSection,
    fan_lateral,
    minimum_curvature,
    resample_polyline,
    vertical_trajectory,
)
from ..orchestrator import OperatingPeriod, SimulationConfig, fluid_key
from ..properties import ConstantProperties
from ..rock_sbt import RockProperties

ENGINES = ("Rust", "NumPy")
FORMATS = ("csv", "json", "yaml", "paraview")
FIGURES = (
    "schematic",
    "wellbore_build",
    "3d",
    "wellhead",
    "energy",
    "storage_cycles",
    "heat_sources",
    "pumping",
    "well_profiles",
    "profiles",
    "sections",
    "cooled_radius",
    "engine_agreement",
    "runtime",
)
KEY_FIGURES = ("wellhead", "energy", "well_profiles", "profiles", "sections")  # figures = "key"

# snapshot times of the profile and section figures (output.times)
TIME_UNITS = {
    "hour": 3600.0,
    "day": 86400.0,
    "week": 7 * 86400.0,
    "month": 365.25 * 86400.0 / 12,
    "year": 365.25 * 86400.0,
}
DEFAULT_TIMES = ("1 day", "1 month", "6 months", "1 year", "10 years")  # times = "auto"
TIME_KEYWORDS = ("auto", "period_ends", "end")
DEFAULT_RESULTS_TABLE = "1 month"  # interval between the rows of results_table.csv


def parse_time(value: float | str) -> float:
    """Seconds from a number of days (``21``) or a text with a unit (``"6 months"``, ``"1 year"``).

    Units: hour, day, week, month (a twelfth of a year) and year (365.25 days), singular or plural.
    Raises ``ValueError`` for anything else or a time that is not positive.
    """
    if isinstance(value, bool):
        raise ValueError(f"not a time: {value!r}")
    if isinstance(value, (int, float)):
        seconds = float(value) * TIME_UNITS["day"]
    else:
        parts = str(value).strip().lower().split()
        try:
            number = float(parts[0]) if parts else math.nan
        except ValueError:
            number = math.nan
        unit = parts[1] if len(parts) == 2 else ("day" if len(parts) == 1 else "")
        unit = unit[:-1] if unit.endswith("s") else unit
        if unit not in TIME_UNITS or len(parts) > 2 or math.isnan(number):
            raise ValueError(
                f'not a time: {value!r}; write a number of days or e.g. "6 months" '
                f"(units: {', '.join(TIME_UNITS)})"
            )
        seconds = number * TIME_UNITS[unit]
    if not (math.isfinite(seconds) and seconds > 0):
        raise ValueError(f"a time must be positive, got {value!r}")
    return seconds


def read_times_csv(path: str | Path) -> list[str]:
    """Times from a CSV file: the first column of each row (columns split by "," or ";").

    Empty rows and rows starting with ``#`` are skipped, and so is a first row that is not a time
    (a header such as ``time``); any other row that is not a time raises ``ValueError``.
    """
    lines = [
        line
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    delimiter = ";" if any(";" in line for line in lines) and not any("," in line for line in lines) else ","
    times: list[str] = []
    for row_number, row in enumerate(csv.reader(lines, delimiter=delimiter), start=1):
        cell = row[0].strip() if row else ""
        if not cell:
            continue
        try:
            parse_time(cell)
        except ValueError as exc:
            if row_number == 1:  # a header such as "time"
                continue
            raise ValueError(f"row {row_number}: {exc}") from None
        times.append(cell)
    return times


PROPERTY_BACKENDS = ("BICUBIC&HEOS", "HEOS", "TTSE&HEOS")


class InputError(ValueError):
    """Raised with a list of every problem found in an input file."""

    def __init__(self, source: str, problems: list[str]):
        """Store ``problems`` and build the message for ``source`` (a file name or ``<dict>``)."""
        self.problems = problems
        lines = "\n".join(f"  - {p}" for p in problems)
        super().__init__(f"{len(problems)} problem(s) in {source}:\n{lines}")


# ---------------------------------------------------------------------------
# small validation helper
# ---------------------------------------------------------------------------


class _Table:
    """Typed, path-aware access to one table of the input; records problems instead of raising."""

    def __init__(self, data: Any, path: str, problems: list[str]):
        self.path = path
        self.problems = problems
        if data is None:
            data = {}
        if not isinstance(data, dict):
            problems.append(f"[{path}] must be a table, got {type(data).__name__}")
            data = {}
        self.data = data
        self.used: set[str] = set()

    def _where(self, key: str) -> str:
        return f"{self.path}.{key}" if self.path else key

    def has(self, key: str) -> bool:
        return key in self.data

    def get(  # noqa: C901
        self,
        key: str,
        default: Any = None,
        *,
        kind: type = float,
        required: bool = False,
        min: float | None = None,  # noqa: A002 (keyword of the input-file API)
        max: float | None = None,  # noqa: A002
        positive: bool = False,
        choices: tuple[Any, ...] | None = None,
    ) -> Any:
        self.used.add(key)
        if key not in self.data:
            if required:
                self.problems.append(f"missing required key '{self._where(key)}'")
            return default
        v = self.data[key]
        try:
            if kind is float:
                if isinstance(v, bool):
                    raise TypeError
                v = float(v)
                if not math.isfinite(v):
                    raise TypeError
            elif kind is int:
                if isinstance(v, bool) or float(v) != int(v):
                    raise TypeError
                v = int(v)
            elif kind is bool:
                if not isinstance(v, bool):
                    raise TypeError
            elif kind is str:
                if not isinstance(v, str):
                    raise TypeError
            elif kind is list:
                if not isinstance(v, list):
                    raise TypeError
        except (TypeError, ValueError):
            self.problems.append(f"'{self._where(key)}' must be {kind.__name__}, got {self.data[key]!r}")
            return default
        if kind in (float, int):
            if positive and not v > 0:
                self.problems.append(f"'{self._where(key)}' must be > 0, got {v}")
            if min is not None and v < min:
                self.problems.append(f"'{self._where(key)}' must be >= {min}, got {v}")
            if max is not None and v > max:
                self.problems.append(f"'{self._where(key)}' must be <= {max}, got {v}")
        if choices is not None:
            match = {str(c).lower(): c for c in choices}
            if str(v).lower() not in match:
                self.problems.append(f"'{self._where(key)}' must be one of {list(choices)}, got {v!r}")
            else:
                v = match[str(v).lower()]
        return v

    def table(self, key: str) -> _Table:
        self.used.add(key)
        return _Table(self.data.get(key), self._where(key), self.problems)

    def tables(self, key: str) -> list[_Table]:
        self.used.add(key)
        items = self.data.get(key, [])
        if not isinstance(items, list):
            self.problems.append(f"'{self._where(key)}' must be a list of tables")
            return []
        return [_Table(t, f"{self._where(key)}[{i}]", self.problems) for i, t in enumerate(items)]

    def finish(self, allowed_extra: tuple[str, ...] = ()) -> None:
        for key in self.data:
            if key not in self.used and key not in allowed_extra:
                close = difflib.get_close_matches(key, list(self.used) + list(allowed_extra), n=1)
                hint = f" (did you mean '{close[0]}'?)" if close else ""
                self.problems.append(f"unknown key '{self._where(key)}'{hint}")


# ---------------------------------------------------------------------------
# case objects
# ---------------------------------------------------------------------------


@dataclass
class SectionSpec:
    """A user-defined section plane (see the template for the meaning of the fields)."""

    kind: str  # "plan" | "vertical" | "cross"
    name: str
    params: dict[str, Any]


@dataclass
class OutputSpec:
    """The ``[output]`` table: where results go, which files and figures are written."""

    directory: Path
    formats: tuple[str, ...] = ()  # extra plain-text exports; the master .h5 file is always written
    figures: tuple[str, ...] | str = ()  # names from FIGURES, or "key" (KEY_FIGURES, one rock section)
    figure_format: str = "png"
    viewer: bool = False
    report: bool = False
    auto_sections: bool = True
    times: Any = "auto"  # "auto" | "period_ends" | "end" | list of times (days or e.g. "6 months")
    results_table: Any = DEFAULT_RESULTS_TABLE  # "none" | interval (days or "1 month") | list of times
    section_resolution: int = 121
    custom_sections: list[SectionSpec] = field(default_factory=list)
    runtime_benchmark: bool = True
    runtime_repeats: int = 3
    runtime_field_points: int = 400


@dataclass
class Case:
    """A validated case: the simulation configuration, the engines to run and the output settings."""

    name: str
    description: str
    source: Path | None
    config: SimulationConfig
    engines: tuple[str, ...]
    primary_engine: str
    output: OutputSpec
    raw: dict[str, Any]

    def summary(self) -> str:
        """Readable multi-line summary of the case."""
        config = self.config
        lines = [
            f"case '{self.name}'" + (f": {self.description}" if self.description else ""),
            f"  well:    {type(config.well).__name__}",
            f"  rock:    conductivity = {config.rock.conductivity} W/m/K, "
            f"diffusivity = {config.rock.diffusivity:.3g} m2/s, "
            f"surface temperature = {config.rock.surface_temperature} degC, "
            f"gradient = {config.rock.geothermal_gradient * 1e3:g} K/km",
            f"  time:    {sum(config.steps_per_period())} steps of {config.time_step / 3600:g} h"
            + (
                f", growing x{config.time_step_growth:g} per step up to "
                f"{(config.max_time_step or float('inf')) / 3600:g} h"
                if config.time_step_growth != 1.0
                else ""
            )
            + f" ({sum(period.duration for period in config.periods) / 86400:g} days)",
        ]
        if len(config.periods) > 12:
            lines.append(f"    {len(config.periods)} periods; the first five:")
        for period in config.periods[:5] if len(config.periods) > 12 else config.periods:
            fluid_label = period.fluid if isinstance(period.fluid, str) else "constant-property fluid"
            lines.append(
                f"    - {period.name}: {period.duration / 86400:g} d, {fluid_label}, "
                f"{period.mass_flow:g} kg/s, {period.inlet_temperature:g} degC, "
                f"{period.inlet_pressure / 1e5:g} bar"
            )
        lines.append(f"  engines: {', '.join(self.engines)} (figures from {self.primary_engine})")
        lines.append(f"  output:  {self.output.directory}  formats: {', '.join(self.output.formats)}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------


def read_input(path: str | Path) -> dict[str, Any]:
    """Parse a YAML, JSON or TOML file into a dict (no validation).

    YAML uses YAML 1.2 rules for numbers and booleans (PyYAML follows YAML 1.1,
    where ``1e-6`` is a string and ``yes``/``no``/``on``/``off`` are booleans).
    """
    path = Path(path)
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8-sig")
    if suffix == ".toml":
        if sys.version_info >= (3, 11):
            import tomllib
        else:  # Python 3.10
            import tomli as tomllib
        try:
            data: dict[str, Any] = tomllib.loads(text)  # typed: mypy may not see tomli
            return data
        except tomllib.TOMLDecodeError as exc:
            raise InputError(str(path), [f"TOML syntax error: {exc}"]) from None
    if suffix == ".json":
        try:
            return cast(dict[str, Any], json.loads(text))
        except json.JSONDecodeError as exc:
            raise InputError(str(path), [f"JSON syntax error: {exc}"]) from None
    if suffix in (".yaml", ".yml"):
        import yaml

        try:
            return yaml.load(text, Loader=_yaml_loader()) or {}
        except yaml.YAMLError as exc:
            raise InputError(str(path), [f"YAML syntax error: {exc}"]) from None
    raise InputError(str(path), [f"unsupported input format '{suffix}' (use .yaml, .json or .toml)"])


def _yaml_loader() -> type[Any]:
    """PyYAML SafeLoader with YAML 1.2 floats (``1e-6``) and booleans (``true``/``false`` only)."""
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    drop = {"tag:yaml.org,2002:bool", "tag:yaml.org,2002:float"}
    Loader.yaml_implicit_resolvers = {
        k: [r for r in v if r[0] not in drop] for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }
    Loader.add_implicit_resolver(
        "tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
    )
    Loader.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(
            r"^[-+]?(?:[0-9]+\.[0-9]*(?:[eE][-+]?[0-9]+)?|\.[0-9]+(?:[eE][-+]?[0-9]+)?|[0-9]+[eE][-+]?[0-9]+)$"
            r"|^[-+]?\.(?:inf|Inf|INF)$|^\.(?:nan|NaN|NAN)$"
        ),
        list("-+0123456789."),
    )
    return Loader


def load_case(
    source: str | Path | dict[str, Any],
    base_dir: str | Path | None = None,
    file: str | Path | None = None,
) -> Case:
    """Load and validate a case from an input file, or from a dict with the same keys.

    To configure a case from Python, read the file into a dict, change values
    (same keys and units as in the file), and load the dict::

        data = read_input("uloop_water.yaml")
        data["periods"][0]["mass_flow_kg_s"] = 25.0
        case = load_case(data, file="uloop_water.yaml")

    ``file`` names the input file a dict came from: relative paths and the
    default output folder (``output/<file name>``) are then taken from it.
    ``base_dir`` overrides the folder used for relative paths.
    """
    if isinstance(source, dict):
        path = Path(file) if file is not None else None
        default_base = path.resolve().parent if path is not None else Path(".")
        data, src, base = source, str(path or "<dict>"), Path(base_dir or default_base)
    else:
        path = Path(source)
        data, src, base = read_input(path), str(path), Path(base_dir or path.resolve().parent)
    problems: list[str] = []
    case = _build_case(_Table(data, "", problems), base, path, data)
    if problems:
        raise InputError(src, problems)
    assert case is not None  # _build_case returns None only with problems
    return case


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------


def _trajectory(  # noqa: C901
    table: _Table,
    base: Path,
    max_segment_length: float,
    toe: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> NDArray[np.float64] | None:
    """Well path from one of: vertical | points | survey | csv (| fan for laterals)."""
    kinds = ("vertical", "points", "survey", "csv") + (("fan",) if toe is not None else ())
    kind = table.get("kind", kind=str, required=True, choices=kinds)
    points = None
    if kind == "vertical":
        depth = table.get("depth_m", kind=float, required=True, positive=True)
        x = table.get("x_m", 0.0)
        y = table.get("y_m", 0.0)
        top = table.get("top_m", 0.0)
        if depth:
            points = vertical_trajectory(depth, x=x, y=y, top=top, max_length=max_segment_length)
    elif kind == "points":
        raw = table.get("points_m", kind=list, required=True)
        try:
            points = np.asarray(raw, dtype=float)
            if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
                raise ValueError
        except (TypeError, ValueError):
            table.problems.append(f"'{table.path}.points_m' must be a list of at least two [x, y, z] points")
            points = None
    elif kind == "survey":
        measured_depth = table.get("measured_depth_m", kind=list, required=True)
        inclination = table.get("inclination_deg", kind=list, required=True)
        azimuth = table.get("azimuth_deg", kind=list, required=True)
        start = table.get("start_m", [0.0, 0.0, 0.0], kind=list)
        if measured_depth and inclination and azimuth:
            if not (len(measured_depth) == len(inclination) == len(azimuth)):
                table.problems.append(
                    f"'{table.path}': measured_depth_m, inclination_deg and azimuth_deg "
                    "must have the same length"
                )
            else:
                points = minimum_curvature(measured_depth, inclination, azimuth, start)
    elif kind == "csv":
        from ..utils import read_trajectory

        fname = table.get("file", kind=str, required=True)
        if fname:
            file_path = (base / fname) if not Path(fname).is_absolute() else Path(fname)
            if not file_path.is_file():
                table.problems.append(f"'{table.path}.file': trajectory file not found: {file_path}")
            else:
                try:
                    points = read_trajectory(file_path, table.get("start_m", [0.0, 0.0, 0.0], kind=list))
                except ValueError as exc:
                    table.problems.append(f"'{table.path}.file': {exc}")
    elif kind == "fan":
        offset = table.get("offset_m", kind=float, required=True)
        taper = table.get("taper", 0.2, min=0.0, max=0.5)
        n_segments = table.get("n_segments", 20, kind=int, min=1)
        if offset is not None and toe is not None:
            points = fan_lateral(toe[0], toe[1], offset, taper=taper, n_segments=n_segments)
    table.finish()
    if points is not None and kind != "vertical":
        points = resample_polyline(points, max_segment_length)
    return points


def _operation_rows(path: Path, problems: list[str]) -> list[_Table]:
    """Periods from an operation file: a CSV with one row per period.

    Columns (header row): ``duration_hours`` or ``duration_days``, ``fluid``, ``mass_flow_kg_s``,
    ``inlet_temperature_C``, ``inlet_pressure_bar`` and optionally ``name``. Lines starting with
    ``#`` are comments. Each row is validated like a ``periods`` entry.
    """
    import csv

    if not path.is_file():
        problems.append(f"'operation_file': file not found: {path}")
        return []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        lines = [ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
    rows = list(csv.DictReader(lines))
    if not rows:
        problems.append(f"'operation_file': no periods in {path}")
    return [
        _Table(
            {k.strip(): v.strip() for k, v in row.items() if k and v is not None and v.strip() != ""},
            f"operation_file row {i + 1}",
            problems,
        )
        for i, row in enumerate(rows)
    ]


def _layers(items: list[_Table]) -> list[WallLayer]:
    out = []
    for table in items:
        thickness = table.get("thickness_m", kind=float, required=True, positive=True)
        conductivity = table.get("conductivity_W_mK", kind=float, required=True, positive=True)
        name = table.get("name", "", kind=str)
        density = table.get("density_kg_m3", None, positive=True)
        heat_capacity = table.get("heat_capacity_J_kgK", None, positive=True)
        if (density is None) != (heat_capacity is None):
            table.problems.append(
                f"'{table.path}': give both density_kg_m3 and heat_capacity_J_kgK (heat storage of the "
                "layer) or neither"
            )
        table.finish()
        if thickness and conductivity:
            out.append(WallLayer(thickness, conductivity, name, density, heat_capacity))
    return out


def _section(table: _Table) -> WellSection:
    inner_radius = table.get("inner_radius_m", 0.108, positive=True)
    roughness = table.get("roughness_m", 4.5e-5, min=0.0)
    layers = _layers(table.tables("layers"))
    table.finish()
    return WellSection(inner_radius, layers, roughness)


def _well(table: _Table, base: Path) -> CoaxialWell | MultilateralULoop | None:  # noqa: C901
    """Well from the ``[well]`` table; ``None`` if it has problems."""
    well_type = table.get("type", kind=str, required=True, choices=("u-loop", "coaxial"))
    max_segment_length = table.get("max_segment_length_m", 100.0, positive=True)
    if well_type == "coaxial":
        trajectory = _trajectory(table.table("trajectory"), base, max_segment_length)
        flow = table.get("flow", "CXA", kind=str, choices=("CXA", "CXC"))
        annulus_outer_radius = table.get("annulus_outer_radius_m", 0.108, positive=True)
        tube_inner_radius = table.get("tube_inner_radius_m", 0.050, positive=True)
        roughness = table.get("roughness_m", 4.5e-5, min=0.0)
        tube_layers = _layers(table.tables("tube_layers"))
        outer_layers = _layers(table.tables("outer_layers"))
        table.finish()
        if trajectory is None:
            return None
        tube_outer_radius = tube_inner_radius + sum(layer.thickness for layer in tube_layers)
        if not tube_outer_radius < annulus_outer_radius:
            table.problems.append(
                f"well: tube outer radius {tube_outer_radius:.4f} m (inner radius + tube_layers) must be "
                f"smaller than annulus_outer_radius_m = {annulus_outer_radius}"
            )
            return None
        return CoaxialWell(
            trajectory,
            annulus_outer_radius=annulus_outer_radius,
            outer_layers=outer_layers,
            tube_inner_radius=tube_inner_radius,
            tube_layers=tube_layers,
            flow=flow,
            roughness=roughness,
            max_segment_length=max_segment_length,
        )
    if well_type == "u-loop":
        injector = _trajectory(table.table("injector"), base, max_segment_length)
        producer = _trajectory(table.table("producer"), base, max_segment_length)
        laterals = []
        toe = (injector[-1], producer[-1]) if injector is not None and producer is not None else None
        lateral_tables = table.tables("laterals")
        if not lateral_tables:
            table.problems.append("well: at least one [[well.laterals]] entry is required for a u-loop")
        flow_shares = []
        for lateral_table in lateral_tables:
            flow_shares.append(lateral_table.get("flow_share", 1.0, positive=True))
            lateral = _trajectory(
                lateral_table,
                base,
                max_segment_length,
                toe=toe if toe is not None else (np.zeros(3), np.zeros(3)),
            )
            if lateral is not None and toe is not None:
                if np.linalg.norm(lateral[0] - toe[0]) > 1e-6 or np.linalg.norm(lateral[-1] - toe[1]) > 1e-6:
                    table.problems.append(
                        f"{lateral_table.path}: lateral must start at the injector toe "
                        f"{toe[0].round(2).tolist()} and end at the producer toe {toe[1].round(2).tolist()}"
                    )
                laterals.append(lateral)
        vertical_section = _section(table.table("vertical_section"))
        lateral_section = _section(table.table("lateral_section"))
        producer_section = producer_section_depths = None
        if table.data.get("producer_section") is not None:
            producer_table = table.table("producer_section")
            producer_section_depths = producer_table.get("depth_range_m", None, kind=list)
            if producer_section_depths is not None:
                try:
                    producer_section_depths = [float(v) for v in producer_section_depths]
                    if (
                        len(producer_section_depths) != 2
                        or not 0 <= producer_section_depths[0] < producer_section_depths[1]
                    ):
                        raise ValueError
                except (TypeError, ValueError):
                    table.problems.append(
                        f"'{producer_table.path}.depth_range_m' must be [top, bottom] in metres below the "
                        "surface, with 0 <= top < bottom"
                    )
                    producer_section_depths = None
            producer_section = _section(producer_table)
        balance = table.get("balance_laterals", True, kind=bool)
        junction_segment_length = table.get("junction_segment_length_m", 2.0, positive=True)
        table.finish()
        if injector is None or producer is None or len(laterals) != len(lateral_tables) or not laterals:
            return None
        return MultilateralULoop(
            injector,
            producer,
            laterals,
            vertical_section=vertical_section,
            lateral_section=lateral_section,
            producer_section=producer_section,
            producer_section_depths=producer_section_depths,
            lateral_allocation=flow_shares,
            balance_laterals=balance,
            max_segment_length=max_segment_length,
            junction_segment_length=junction_segment_length,
        )
    table.finish()
    return None


def _fluid(table: _Table, key: str) -> str | ConstantProperties:
    """Working fluid at ``key``: a CoolProp name or a constant-property table."""
    value = table.data.get(key)
    table.used.add(key)
    if isinstance(value, str):
        if value.strip().lower() in ("water", "h2o"):
            return "Water"
        if value.strip().lower() in ("co2", "sco2", "carbondioxide"):
            return "CO2"
        return value  # any other pure CoolProp fluid name
    if isinstance(value, dict):
        properties_table = _Table(value, f"{table.path}.{key}", table.problems)
        fluid = ConstantProperties(
            density=properties_table.get("density_kg_m3", kind=float, required=True, positive=True) or 1.0,
            heat_capacity=properties_table.get(
                "heat_capacity_J_kgK", kind=float, required=True, positive=True
            )
            or 1.0,
            viscosity=properties_table.get("viscosity_Pa_s", kind=float, required=True, positive=True) or 1.0,
            conductivity=properties_table.get("conductivity_W_mK", kind=float, required=True, positive=True)
            or 1.0,
        )
        properties_table.finish()
        return fluid
    table.problems.append(
        f'\'{table.path}.{key}\' must be a fluid name ("Water", "CO2", ...) or a constant-property table'
    )
    return "Water"


def _output_times(out: _Table, base: Path) -> str | list[float | str]:
    """``output.times``: a keyword, a list of times, or a CSV file of times (relative to the input file)."""
    times = out.get("times", "auto", kind=object)
    if isinstance(times, str) and times.strip().lower() in TIME_KEYWORDS:
        return times.strip().lower()
    if _is_time(times):
        times = [times]
    return _time_list(out, "times", times, base, f"one of {list(TIME_KEYWORDS)}") or "auto"


def _output_results_table(out: _Table, base: Path) -> float | str | list[float | str]:
    """``output.results_table``: "none", an interval, a list of times, or a CSV file of times."""
    times = out.get("results_table", DEFAULT_RESULTS_TABLE, kind=object)
    if isinstance(times, str) and times.strip().lower() == "none":
        return "none"
    if _is_time(times):  # one time is the interval between the rows
        try:
            parse_time(times)
        except ValueError as exc:
            out.problems.append(f"'{out._where('results_table')}': {exc}")
            return DEFAULT_RESULTS_TABLE
        return cast("float | str", times)
    choices = '"none", an interval such as "1 month"'
    return _time_list(out, "results_table", times, base, choices) or DEFAULT_RESULTS_TABLE


def _is_time(value: Any) -> bool:
    """Whether ``value`` is one number or text, not the name of a CSV file."""
    if isinstance(value, str):
        return not value.strip().lower().endswith(".csv")
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _time_list(out: _Table, key: str, times: Any, base: Path, choices: str) -> list[float | str] | None:
    """Checked list of times at ``key``, given as a list or a CSV file; ``None`` if it has problems."""
    where = out._where(key)
    if isinstance(times, str):
        csv_path = Path(times.strip())
        csv_path = csv_path if csv_path.is_absolute() else base / csv_path
        try:
            times = read_times_csv(csv_path)
        except OSError:
            out.problems.append(f"'{where}': cannot read the file {csv_path}")
            return None
        except ValueError as exc:
            out.problems.append(f"'{where}' ({csv_path.name}): {exc}")
            return None
        if not times:
            out.problems.append(f"'{where}': {csv_path.name} holds no times")
            return None
    if not isinstance(times, list) or not times:
        out.problems.append(f"'{where}' must be {choices}, a list of times or a .csv file")
        return None
    for value in times:
        try:
            parse_time(value)
        except ValueError as exc:
            out.problems.append(f"'{where}': {exc}")
            return None
    return list(times)


def _build_case(root: _Table, base: Path, path: Path | None, raw: dict[str, Any]) -> Case | None:  # noqa: C901
    sim = root.table("simulation")
    name = sim.get("name", path.stem if path else "case", kind=str)
    desc = sim.get("description", "", kind=str)
    time_step_hours = sim.get("time_step_hours", 1.0, positive=True)
    time_step_growth = sim.get("time_step_growth", 1.0, kind=float, min=1.0)
    max_time_step_hours = sim.get("max_time_step_hours", None, kind=float, positive=True)
    engines = sim.get("engines", ["Rust"], kind=list) or ["Rust"]
    eng = []
    for e in engines:
        m = {x.lower(): x for x in ENGINES}
        if str(e).lower() not in m:
            sim.problems.append(f"'simulation.engines': unknown engine {e!r}; choose from {list(ENGINES)}")
        else:
            eng.append(m[str(e).lower()])
    primary = sim.get("primary_engine", eng[0] if eng else "Rust", kind=str, choices=ENGINES)
    if eng and primary not in eng:
        sim.problems.append(f"'simulation.primary_engine' = {primary!r} is not in simulation.engines {eng}")
    sim.finish()

    rock_table = root.table("rock")
    rock = RockProperties(
        conductivity=rock_table.get("conductivity_W_mK", 2.8, positive=True),
        density=rock_table.get("density_kg_m3", 2700.0, positive=True),
        heat_capacity=rock_table.get("heat_capacity_J_kgK", 900.0, positive=True),
        surface_temperature=rock_table.get("surface_temperature_C", 15.0),
        geothermal_gradient=rock_table.get("geothermal_gradient_K_km", 35.0, min=0.0) / 1000.0,
    )
    rock_table.finish()

    well = _well(root.table("well"), base)

    periods = []
    op_file = root.get("operation_file", None, kind=str)
    period_tables = root.tables("periods")
    if op_file is not None:
        if period_tables:
            root.problems.append("give either 'periods' or 'operation_file', not both")
        period_tables = _operation_rows(
            Path(op_file) if Path(op_file).is_absolute() else base / op_file, root.problems
        )
    elif not period_tables:
        root.problems.append("at least one 'periods' entry (or an 'operation_file') is required")
    for i, period_table in enumerate(period_tables):
        hours = period_table.get("duration_hours", None, kind=float, positive=True)
        days = period_table.get(
            "duration_days",
            None if hours is not None else 1.0,
            kind=float,
            required=hours is None,
            positive=True,
        )
        periods.append(
            OperatingPeriod(
                name=period_table.get("name", f"period-{i + 1}", kind=str),
                duration=hours * 3600.0 if hours is not None else (days or 1.0) * 86400.0,
                fluid=_fluid(period_table, "fluid"),
                mass_flow=period_table.get("mass_flow_kg_s", kind=float, required=True, min=0.0) or 0.0,
                inlet_temperature=period_table.get("inlet_temperature_C", kind=float, required=True) or 0.0,
                inlet_pressure=(
                    period_table.get("inlet_pressure_bar", kind=float, required=True, positive=True) or 1.0
                )
                * 1e5,
            )
        )
        period_table.finish()
    fluids = sorted({fluid_key(period.fluid) for period in periods})
    if len(fluids) > 1:
        root.problems.append(
            f"all periods must use the same fluid, got {fluids}: one working fluid per run "
            "(to compare fluids, run the case once per fluid)"
        )
    durations = [period.duration for period in periods]
    for i, duration in enumerate(durations):
        if duration < time_step_hours * 3600 * 0.5:
            root.problems.append(
                f"periods[{i}]: duration shorter than half a time step "
                f"({duration / 3600:g} h < {time_step_hours / 2:g} h)"
            )

    fluid_table = root.table("fluid_properties")
    prop_backend = fluid_table.get("backend", "BICUBIC&HEOS", kind=str, choices=PROPERTY_BACKENDS)
    fluid_table.finish()

    solver_table = root.table("solver")
    solver = SolverOptions(
        friction_model=solver_table.get(
            "friction_model", "churchill", kind=str, choices=tuple(FRICTION_MODELS)
        ),
        heat_transfer_model=solver_table.get(
            "heat_transfer_model", "gnielinski", kind=str, choices=("gnielinski", "dittus-boelter", "jackson")
        ),
        exchange_weight=solver_table.get("exchange_weight", 0.5, min=0.5, max=1.0),
        max_iterations=solver_table.get("max_iterations", 40, kind=int, min=1),
        temperature_tolerance=solver_table.get("tolerance_temperature_K", 1e-4, positive=True),
        pressure_tolerance=solver_table.get("tolerance_pressure_rel", 1e-7, positive=True),
        lateral_imbalance_tolerance=solver_table.get("tolerance_lateral_imbalance_rel", 1e-4, positive=True),
        relaxation=solver_table.get("relaxation", 1.0, positive=True, max=1.0),
        lateral_relaxation=solver_table.get("lateral_relaxation", 0.7, positive=True, max=1.0),
        include_storage=solver_table.get("fluid_heat_storage", True, kind=bool),
    )
    solver_table.finish()

    rock_model_table = root.table("rock_model")
    kernel = KernelOptions(
        gauss_points=rock_model_table.get("gauss_points", 6, kind=int, min=1, max=32),
        point_source_ratio=rock_model_table.get("point_source_ratio", 10.0, positive=True),
        max_panels=rock_model_table.get("max_panels", 64, kind=int, min=1),
        surface=rock_model_table.get(
            "ground_surface",
            "isothermal" if rock_model_table.get("isothermal_surface", True, kind=bool) else "none",
            kind=str,
            choices=("isothermal", "insulated", "none"),
        ),
        self_response=rock_model_table.get(
            "self_response", "cylinder", kind=str, choices=("cylinder", "line")
        ),
        screening_tolerance=rock_model_table.get("interaction_cutoff", 1e-6, min=0.0),
        time_points_per_decade=rock_model_table.get("time_points_per_decade", 32, kind=int, min=8, max=256),
        merge_pulses=rock_model_table.get("merge_pulses", False, kind=bool),
        merge_ratio=rock_model_table.get("merge_ratio", 0.1, positive=True, max=1.0),
    )
    rock_model_table.finish()

    out = root.table("output")
    # default: output/<input file name> next to the input file ({file}); {name} = simulation.name
    stem = path.stem if path is not None else name
    directory = out.get("directory", "output/{file}", kind=str)
    output_dir = Path(directory.replace("{file}", stem).replace("{name}", name))
    if not output_dir.is_absolute():
        output_dir = base / output_dir
    formats = out.get("formats", [], kind=list) or []
    for f in formats:
        if str(f).lower() == "hdf5":
            out.problems.append(
                "'output.formats': 'hdf5' is not needed: the .h5 master file is always written; "
                f"formats lists extra exports only, choose from {list(FORMATS)}"
            )
        elif str(f).lower() not in FORMATS:
            out.problems.append(f"'output.formats': unknown format {f!r}; choose from {list(FORMATS)}")
    formats = tuple(str(f).lower() for f in formats if str(f).lower() in FORMATS)
    figs = out.data.get("figures", "none")
    out.used.add("figures")
    if figs == "all":
        figs = FIGURES
    elif figs in ("none", [], False):
        figs = ()
    elif isinstance(figs, list):
        bad = [f for f in figs if f not in FIGURES]
        for f in bad:
            close = difflib.get_close_matches(str(f), FIGURES, n=1)
            out.problems.append(
                f"'output.figures': unknown figure {f!r}"
                + (f" (did you mean '{close[0]}'?)" if close else f"; choose from {list(FIGURES)}")
            )
        figs = tuple(f for f in figs if f in FIGURES)
    elif figs != "key":  # "key" stays a name: it draws one rock section, a list of names all of them
        out.problems.append('\'output.figures\' must be "key", "all", "none" or a list of figure names')
        figs = FIGURES
    times = _output_times(out, base)
    results_table = _output_results_table(out, base)
    sec = out.table("sections")
    if sec.has("times"):
        sec.used.add("times")
        sec.problems.append("'output.sections.times' has moved: write 'output.times' instead")
    custom = []
    for i, c in enumerate(sec.tables("custom")):
        kind = c.get("kind", kind=str, required=True, choices=("plan", "vertical", "cross"))
        nm = c.get("name", f"custom_{i + 1}", kind=str)
        params = {k: v for k, v in c.data.items() if k not in ("kind", "name")}
        need = {
            "plan": ("z_m", "x_range_m", "y_range_m"),
            "vertical": ("from_xy_m", "to_xy_m", "z_range_m"),
            "cross": ("element", "half_width_m"),
        }.get(kind, ())
        for k in need:
            if k not in params:
                c.problems.append(f"'{c.path}': kind '{kind}' needs key '{k}'")
        for k in params:
            c.used.add(k)
        c.finish()
        if kind:
            custom.append(SectionSpec(kind, nm, params))
    rt = out.table("runtime")
    spec = OutputSpec(
        directory=output_dir,
        formats=formats,
        figures=figs,
        figure_format=out.get("figure_format", "png", kind=str, choices=("png", "pdf", "svg")),
        viewer=out.get("html_viewer", False, kind=bool),
        report=out.get("report", False, kind=bool),
        auto_sections=sec.get("auto", True, kind=bool),
        times=times,
        results_table=results_table,
        section_resolution=sec.get("resolution", 121, kind=int, min=11, max=1001),
        custom_sections=custom,
        runtime_benchmark=rt.get("kernel_benchmark", True, kind=bool),
        runtime_repeats=rt.get("repeats", 3, kind=int, min=1),
        runtime_field_points=rt.get("field_points", 400, kind=int, min=1),
    )
    rt.finish()
    sec.finish()
    out.finish()
    root.finish()
    if well is None or not periods or root.problems:
        return None
    cfg = SimulationConfig(
        well=well,
        rock=rock,
        periods=periods,
        time_step=time_step_hours * 3600.0,
        backend=primary,
        kernel=kernel,
        solver=solver,
        property_backend=prop_backend,
        time_step_growth=time_step_growth or 1.0,
        max_time_step=max_time_step_hours * 3600.0 if max_time_step_hours else None,
    )
    return Case(name, desc, path, cfg, tuple(eng) or ("Rust",), primary, spec, raw)
