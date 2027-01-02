"""Plot from saved results: rebuild ``{engine: SimulationResult}`` from a master ``.h5`` file.

    from clg_sam import viz
    from clg_sam.io import load_results

    results = load_results("output/my_case/my_case.h5")    # no simulation, a few seconds
    viz.plot_wellhead(results, "wellhead.png")              # every plot function works as after a run

The master file stores the exact configuration of each run (``/<engine>`` attribute
``config``), so the well network is rebuilt bit for bit, and the full heat-flux
history, which is all the semi-analytical rock model needs to evaluate the rock
temperature anywhere at any saved time (new sections, 3D views).
"""

from __future__ import annotations

import dataclasses
import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..backends import KernelOptions
from ..fluid_dynamics import SolverOptions
from ..geometry import CoaxialWell, MultilateralULoop, WallLayer, WellSection
from ..properties import ConstantProperties, FluidProperties
from ..rock_sbt import RockProperties

if TYPE_CHECKING:
    from ..orchestrator import SimulationConfig, SimulationResult

_TYPES = {
    c.__name__: c
    for c in (
        CoaxialWell,
        MultilateralULoop,
        WallLayer,
        WellSection,
        RockProperties,
        KernelOptions,
        SolverOptions,
    )
}
_ARRAYS = {"trajectory", "injector", "producer"}


def _enc(o: Any) -> Any:
    """JSON-compatible form of a stored config value (dataclass, array, list or scalar)."""
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        name = type(o).__name__
        if name not in _TYPES:
            raise TypeError(f"cannot store a {name} in the output file")
        d: dict[str, Any] = {"__type__": name}
        for f in dataclasses.fields(o):
            v = getattr(o, f.name)
            d[f.name] = [np.asarray(x).tolist() for x in v] if f.name == "laterals" else _enc(v)
        return d
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (list, tuple)):
        return [_enc(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def _dec(o: Any) -> Any:
    """Inverse of :func:`_enc`: rebuild the dataclasses and arrays."""
    if isinstance(o, dict) and "__type__" in o:
        cls = _TYPES[o["__type__"]]
        kw: dict[str, Any] = {}
        for k, v in o.items():
            if k == "__type__":
                continue
            if k in _ARRAYS:
                kw[k] = np.asarray(v, dtype=float)
            elif k == "laterals":
                kw[k] = [np.asarray(x, dtype=float) for x in v]
            else:
                kw[k] = _dec(v)
        if cls is MultilateralULoop:  # files from before this option have uniform segments
            kw.setdefault("junction_segment_length", kw["max_segment_length"])
        return cls(**kw)
    if isinstance(o, list):
        return [_dec(v) for v in o]
    return o


def _fluid_enc(fluid: str | FluidProperties | ConstantProperties) -> str | dict[str, Any]:
    """Stored form of a working fluid: its CoolProp name, or its constant properties."""
    if isinstance(fluid, str):
        return fluid
    if isinstance(fluid, ConstantProperties):
        return {
            "__type__": "ConstantProperties",
            "density": fluid.density_value,
            "heat_capacity": fluid.heat_capacity,
            "viscosity": fluid.viscosity,
            "conductivity": fluid.conductivity,
            "name": fluid.fluid,
        }
    return fluid.fluid  # a CoolProp FluidProperties object: store the fluid name


def config_to_dict(cfg: SimulationConfig) -> dict[str, Any]:
    """JSON-compatible, exact description of a :class:`SimulationConfig` (no pickling)."""
    return {
        "well": _enc(cfg.well),
        "rock": _enc(cfg.rock),
        "periods": [
            {
                "name": period.name,
                "duration": period.duration,
                "fluid": _fluid_enc(period.fluid),
                "mass_flow": period.mass_flow,
                "inlet_temperature": period.inlet_temperature,
                "inlet_pressure": period.inlet_pressure,
            }
            for period in cfg.periods
        ],
        "time_step": cfg.time_step,
        "backend": cfg.backend_name,
        "kernel": _enc(cfg.kernel),
        "solver": _enc(cfg.solver),
        "property_backend": cfg.property_backend,
        "time_step_growth": cfg.time_step_growth,
        "max_time_step": cfg.max_time_step,
    }


def config_from_dict(d: dict[str, Any]) -> SimulationConfig:
    """Inverse of :func:`config_to_dict`."""
    from ..orchestrator import OperatingPeriod, SimulationConfig

    periods = []
    for period in d["periods"]:
        fluid = period["fluid"]
        if isinstance(fluid, dict):
            fluid = ConstantProperties(
                fluid["density"],
                fluid["heat_capacity"],
                fluid["viscosity"],
                fluid["conductivity"],
                fluid.get("name", "constant"),
            )
        periods.append(
            OperatingPeriod(
                period["name"],
                period["duration"],
                fluid,
                period["mass_flow"],
                period["inlet_temperature"],
                period["inlet_pressure"],
            )
        )
    return SimulationConfig(
        well=_dec(d["well"]),
        rock=_dec(d["rock"]),
        periods=periods,
        time_step=d["time_step"],
        backend=d["backend"],
        kernel=_dec(d["kernel"]),
        solver=_dec(d["solver"]),
        property_backend=d["property_backend"],
        time_step_growth=d.get("time_step_growth", 1.0),
        max_time_step=d.get("max_time_step"),
    )


def load_results(path: str | Path, engines: Sequence[str] | None = None) -> dict[str, SimulationResult]:
    """Rebuild ``{engine: SimulationResult}`` from a master file written by a run.

    ``engines``: a subset to load (default: all in the file). The results behave like
    fresh ones for plotting and analysis; the rock field is evaluated with the engine
    that produced each result (NumPy if that engine is not installed here).
    """
    import h5py

    from .. import __version__
    from ..backends import get_backend
    from ..geometry import build_network
    from ..orchestrator import SimulationResult, Timings
    from ..rock_sbt import SBTRockModel

    path = Path(path)
    out: dict[str, SimulationResult] = {}
    with h5py.File(path, "r") as h5file:
        version = h5file.attrs.get("clg_sam_version", "?")
        if version != __version__:
            warnings.warn(
                f"{path.name} was written by CLG-SAM {version}, this is {__version__}",
                stacklevel=2,
            )
        names = json.loads(h5file.attrs["engines"])
        for name in engines or names:
            if name not in names:
                raise KeyError(f"engine {name!r} not in {path.name} ({', '.join(names)})")
            engine_group = h5file[name]
            if "config" not in engine_group.attrs:
                raise ValueError(
                    f"{path.name} has no stored configuration (not a complete CLG-SAM result file); "
                    f"run the case again to plot from the file"
                )
            cfg = config_from_dict(json.loads(engine_group.attrs["config"]))
            timings_summary = json.loads(engine_group["summary"].attrs["timings_s"])
            net = build_network(cfg.well)
            try:
                backend = get_backend(cfg.backend_name)
            except ImportError:
                warnings.warn(
                    f"{path.name}: the {cfg.backend_name} engine is not available here; "
                    "the NumPy engine rebuilds the rock model instead (same results, slower)",
                    stacklevel=2,
                )
                backend = get_backend("NumPy")
            wellhead, fields = engine_group["wellhead"], engine_group["fields"]
            rock_heat_flux = fields["rock_heat_flux_W_m"][()]
            step_lengths = np.diff(engine_group["time/time_s"][()], prepend=0.0)
            time_group = engine_group["time"]
            period = time_group["period"][()]
            period_names = time_group.attrs["period_names"]
            rock = SBTRockModel.from_history(
                net.rock_segments,
                cfg.rock,
                backend,
                step_lengths,
                cfg.kernel,
                rock_heat_flux,
                engine_group["summary"].attrs.get("interacting_rock_pairs", 0),
            )
            out[name] = SimulationResult(
                config=cfg,
                network=net,
                rock_model=rock,
                time=engine_group["time/time_s"][()],
                period=period,
                mass_flow=wellhead["mass_flow_kg_s"][()],
                inlet_temperature=wellhead["inlet_temperature_C"][()],
                inlet_pressure=wellhead["inlet_pressure_bar"][()] * 1e5,
                outlet_temperature=wellhead["outlet_temperature_C"][()],
                outlet_pressure=wellhead["outlet_pressure_bar"][()] * 1e5,
                rock_heat_flow=wellhead["rock_heat_flow_W"][()],
                fluid_heat_flow=wellhead["fluid_heat_flow_W"][()],
                fluid_storage_heat_flow=wellhead["fluid_storage_heat_flow_W"][()],
                iterations=engine_group["solver/iterations"][()],
                converged=engine_group["solver/converged"][()],
                node_temperature=fields["fluid_temperature_C"][()],
                node_pressure=fields["fluid_pressure_bar"][()] * 1e5,
                node_enthalpy=(
                    fields["fluid_enthalpy_kJ_kg"][()] * 1e3
                    if "fluid_enthalpy_kJ_kg" in fields  # not in files of version 0.1.0
                    else np.full(fields["fluid_temperature_C"].shape, np.nan)
                ),
                rock_heat_flux=rock_heat_flux,
                rock_wall_temperature=fields["rock_wall_temperature_C"][()],
                branch_fractions=wellhead["flow_fraction"][()],
                timings=Timings(
                    **{
                        k: v
                        for k, v in timings_summary.items()
                        if k in {x.name for x in dataclasses.fields(Timings)}
                    }
                ),
                period_names=json.loads(period_names),
                **{
                    k: wellhead[f"{k}_h"][()] * 3600.0
                    for k in ("travel_time", "travel_time_min", "travel_time_max")
                    if f"{k}_h" in wellhead
                },
            )
    return out
