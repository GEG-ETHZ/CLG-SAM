"""Cross-validation against the NREL reference SBT implementation (SBT.py, v1).

The reference script (Beckers et al., github.com/NREL/SBT) is executed with
its own example geometries, constant fluid properties and a uniform hourly
time grid, and the production temperature is compared with CLG-SAM
run with matching closures (Dittus-Boelter, open hole, infinite medium).

Remaining modelling differences, which bound the expected agreement:
* SBT v1 solves for element-centre temperatures with its own upwind scheme;
  CLG-SAM uses nodal enthalpies with centred exchange temperatures.
* SBT v1 switches between cylinder / line / point-source kernels by decision
  tree; CLG-SAM uses one uniform kernel set (cylinder + finite-length
  correction for the self term, quadrature FLS for neighbours).
* CLG-SAM includes frictional heating (constant-property enthalpy
  h = cp T + p / rho), SBT v1 does not.

Usage::

    uv run python validation/compare_with_nrel_sbt.py [path/to/SBT.py] [--days 30]
        [--backend Rust] [--plot fig.png]
    uv run python validation/compare_with_nrel_sbt.py --case my_case.yaml [--plot fig.png]

The second form runs NREL SBT v1 on your own CLG-SAM case (``nrel_reference``):
geometry, rock, flow and injection temperature are translated, the fluid gets
constant properties averaged over the CLG-SAM solution, and the wells are
open holes with their flow radius (SBT v1 has no casing or cement layers). From
Python::

    from compare_with_nrel_sbt import nrel_reference      # this file
    reference = nrel_reference(result)                # {"time_s", "outlet_temperature_C", "wall_s"}
    viz.plot_reference_comparison(result, reference, "nrel.png")

The reference code is not distributed with CLG-SAM. Download ``SBT.py``
from https://github.com/NREL/SBT and either place it at
``SupplementaryMaterial/github-NatLabRockies-SBT/SBT.py`` (the default) or
pass its path as the first argument.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clg_sam import (  # noqa: E402
    CoaxialWell,
    ConstantProperties,
    KernelOptions,
    MultilateralULoop,
    OperatingPeriod,
    RockProperties,
    SimulationConfig,
    SimulationResult,
    Simulator,
    SolverOptions,
    WallLayer,
    WellSection,
)

DEFAULT_SBT = ROOT / "SupplementaryMaterial" / "github-NatLabRockies-SBT" / "SBT.py"


def run_reference(
    sbt_path: Path,
    configuration: int,
    days: float,
    time_step: float,
    overrides: str = "",
    profiles: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute SBT.py v1 for configuration 1 (coaxial) or 2 (U-loop).

    ``overrides``: Python statements executed after SBT.py's input section (in memory only).
    ``profiles``: optional ``{"injection_temperature": table, "flow_rate": table}`` (two columns: time [s],
    value) used instead of SBT.py's Excel files for variable operation (SBT v1).
    """
    os.environ.setdefault("MPLBACKEND", "Agg")
    src = sbt_path.read_text(encoding="utf-8")
    src = src.split("#%% -----------------\n# 4.")[0]  # drop post-processing / plotting
    if overrides:
        marker = "#%% ----------------\n# 2. Pre-Processing"
        if marker not in src:
            raise RuntimeError("unexpected SBT.py layout: input section not found")
        src = src.replace(marker, overrides + "\n" + marker, 1)
    n_steps = int(round(days * 86400 / time_step))
    src = re.sub(
        r"^times = .*$", f"times = np.arange(0, {n_steps + 1}) * {time_step}", src, count=1, flags=re.M
    )
    src = re.sub(
        r"^clg_configuration = \d+", f"clg_configuration = {configuration}", src, count=1, flags=re.M
    )
    src = re.sub(r"^sbt_version = \d+", "sbt_version = 1", src, count=1, flags=re.M)
    src = src.replace("plt.show()", "plt.close('all')")
    profiles = profiles or {}
    if "injection_temperature" in profiles:
        src = src.replace("pd.read_excel(injectiontemperaturefilename)", "_injection_temperature_profile")
    if "flow_rate" in profiles:
        src = src.replace("pd.read_excel(flowratefilename)", "_flow_rate_profile")
    # NumPy-2 compatibility of the NumPy-1-era reference script (in-memory only)
    src = src.replace("np.trapz(", "_trapz(")
    src = src.replace("BB = np.zeros((N, 1))", "BB = np.zeros(N)")
    try:
        import pandas  # noqa: F401  (SBT.py imports it for optional Excel inputs only)
    except ImportError:
        import types

        sys.modules["pandas"] = types.ModuleType("pandas")
    ns: dict[str, Any] = {
        "__name__": "sbt_reference",
        "_trapz": getattr(np, "trapezoid", None) or getattr(np, "trapz"),
        "_injection_temperature_profile": profiles.get("injection_temperature"),
        "_flow_rate_profile": profiles.get("flow_rate"),
    }
    cwd = os.getcwd()
    os.chdir(sbt_path.parent)
    devnull = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 (closed in finally, with stdout restored)
    old = sys.stdout
    try:
        sys.stdout = devnull
        start_time = time.perf_counter()
        exec(compile(src, str(sbt_path), "exec"), ns)
        ns["_wall"] = time.perf_counter() - start_time
    finally:
        sys.stdout = old
        devnull.close()
        os.chdir(cwd)
    return ns


def clg_sam_from_reference(
    ns: dict[str, Any], configuration: int, days: float, time_step: float, backend: str
) -> tuple[SimulationResult, float]:
    """Run CLG-SAM on the case of an SBT.py run ``ns``; return the result and the wall time [s]."""
    fluid = ConstantProperties(
        density=ns["rho_f"], heat_capacity=ns["cp_f"], viscosity=ns["mu_f"], conductivity=ns["k_f"]
    )
    rock = RockProperties(
        conductivity=ns["k_m"],
        density=ns["rho_m"],
        heat_capacity=ns["c_m"],
        surface_temperature=ns["Tsurf"],
        geothermal_gradient=ns["GeoGradient"],
    )
    if configuration == 1:
        trajectory = np.column_stack([ns["x"].ravel(), ns["y"].ravel(), ns["z"].ravel()])
        well: CoaxialWell | MultilateralULoop = CoaxialWell(
            trajectory,
            annulus_outer_radius=ns["radius"],
            outer_layers=[],
            tube_inner_radius=ns["radiuscenterpipe"],
            tube_layers=[WallLayer(ns["thicknesscenterpipe"], ns["k_center_pipe"])],
            flow="CXA" if ns["coaxialflowtype"] == 1 else "CXC",
            max_segment_length=1e9,
        )
    else:
        injector = np.column_stack([ns["xinj"].ravel(), ns["yinj"].ravel(), ns["zinj"].ravel()])
        producer = np.column_stack([ns["xprod"].ravel(), ns["yprod"].ravel(), ns["zprod"].ravel()])[::-1]
        laterals = [
            np.column_stack([ns["xlat"][:, i], ns["ylat"][:, i], ns["zlat"][:, i]])
            for i in range(ns["numberoflaterals"])
        ]
        well = MultilateralULoop(
            injector,
            producer,
            laterals,
            vertical_section=WellSection(ns["radiusvertical"], []),
            lateral_section=WellSection(ns["radiuslateral"], []),
            lateral_allocation=list(ns["lateralflowallocation"]),
            balance_laterals=False,
            max_segment_length=1e9,
            junction_segment_length=1e9,  # the elements of SBT.py: one per pair of points
        )
    cfg = SimulationConfig(
        well=well,
        rock=rock,
        periods=[OperatingPeriod("production", days * 86400, fluid, float(ns["m"]), float(ns["Tin"]), 100e5)],
        time_step=time_step,
        backend=backend,
        kernel=KernelOptions(surface="none"),
        solver=SolverOptions(heat_transfer_model="dittus-boelter"),
    )
    start_time = time.perf_counter()
    res = Simulator(cfg).run()
    return res, time.perf_counter() - start_time


def _column(a: npt.ArrayLike) -> str:
    return f"np.array({np.asarray(a, dtype=float).round(6).tolist()!r}).reshape(-1, 1)"


def _resample(path: np.ndarray, n_points: int) -> np.ndarray:
    """``n_points`` points equally spaced along a polyline (end points kept)."""
    arc_length = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    sample_arc_length = np.linspace(0.0, arc_length[-1], n_points)
    return np.column_stack([np.interp(sample_arc_length, arc_length, path[:, i]) for i in range(3)])


def nrel_reference(  # noqa: C901
    result: SimulationResult,
    sbt_path: str | Path = DEFAULT_SBT,
    times: Sequence[float] | npt.NDArray[Any] | None = None,
    accuracy: int = 5,
    version: int = 1,
    overrides: str = "",
) -> dict[str, Any]:
    """Run NREL SBT (``version`` 1 or 2) on the case of a CLG-SAM ``result``.

    Translated: well geometry, rock, mass flow, injection temperature and pressure, lateral flow
    split (CLG-SAM's final split), wall roughness. Both versions use open holes with the
    flow radius (no casing or cement), Dittus-Boelter and an infinite medium.

    * v1: constant fluid properties (here the mean over the CLG-SAM solution at the last
      step); temperature only.
    * v2: fluid properties varying with temperature and pressure (NREL's CoolProp tables for
      water and CO2; constant-property fluids stay constant) and the pressure profile.

    v2 needs one constant operating point (all periods with the same flow, injection temperature and
    fluid). v1 also takes changing operation: the periods' flow and injection temperature (shut-in
    included) become SBT.py's time series. ``times``: SBT time grid [s] starting at 0 (default for
    constant operation: NREL's recommendation, 100 short steps then 75 log-spaced ones; for changing
    operation: the CLG-SAM time steps). ``overrides``: further SBT.py settings, e.g.
    ``"maxnumberofiterations = 50"``. Returns ``{"time_s", "outlet_temperature_C", "wall_s"}``; v2
    also ``outlet_pressure_bar`` and, for a U-loop, the fluid state at every node: ``node_xyz``
    [nodes, 3], ``node_temperature_C`` and ``node_pressure_bar`` [times, nodes], and ``path`` (node
    indices from the injector inlet through the first lateral to the producer outlet).
    """
    from clg_sam.geometry import layers_resistance
    from clg_sam.properties import make_properties

    sbt_path = Path(sbt_path)
    if not sbt_path.is_file():
        raise FileNotFoundError(
            f"NREL SBT.py not found at {sbt_path} (download it from https://github.com/NREL/SBT)"
        )
    cfg = result.config
    periods = cfg.periods
    if len({str(period.fluid) for period in periods}) != 1:
        raise ValueError("nrel_reference needs one fluid in every period")
    varying = len({(period.mass_flow, period.inlet_temperature) for period in periods}) != 1
    if varying and version != 1:
        raise ValueError(
            "NREL SBT v2 needs one constant operating point (same flow and injection temperature in "
            "every period); v1 takes changing operation"
        )
    if not varying and periods[0].mass_flow <= 0:
        raise ValueError("nrel_reference needs a mass flow > 0")
    fluid = periods[0].fluid
    if isinstance(fluid, ConstantProperties):
        density, heat_capacity, conductivity, viscosity = (
            fluid.density_value,
            fluid.heat_capacity,
            fluid.conductivity,
            fluid.viscosity,
        )
    else:
        state = make_properties(fluid, cfg.property_backend).state(
            result.node_pressure[-1], result.node_temperature[-1]
        )
        density, heat_capacity, conductivity, viscosity = (
            float(np.mean(v))
            for v in (state.density, state.heat_capacity, state.conductivity, state.viscosity)
        )
    end_time = float(result.time[-1])
    if times is None and varying:
        times = np.concatenate([[0.0], np.asarray(result.time, float)])
    elif times is None:
        times = (
            np.concatenate([np.linspace(0, 9900, 100), np.logspace(4, np.log10(end_time), 75)])
            if end_time > 2e4
            else np.linspace(0, end_time, 101)
        )
    profiles = None
    if varying:  # step-wise constant series: each change happens within 1 s at the period boundary
        import pandas as pd

        period_ends = np.cumsum([period.duration for period in periods])
        time_points, inlet_temperature_points, mass_flow_points = (
            [0.0],
            [periods[0].inlet_temperature],
            [periods[0].mass_flow],
        )
        for i, period in enumerate(periods):
            if i:
                time_points.append(float(period_ends[i - 1]) + 1.0)
                inlet_temperature_points.append(period.inlet_temperature)
                mass_flow_points.append(period.mass_flow)
            time_points.append(float(period_ends[i]) if i < len(periods) - 1 else float(times[-1]))
            inlet_temperature_points.append(period.inlet_temperature)
            mass_flow_points.append(period.mass_flow)
        profiles = {
            "injection_temperature": pd.DataFrame({"t": time_points, "T": inlet_temperature_points}),
            "flow_rate": pd.DataFrame({"t": time_points, "m": mass_flow_points}),
        }
    rock = cfg.rock
    if version not in (1, 2):
        raise ValueError("version must be 1 or 2")
    # Any: the well type is told apart with hasattr below (coaxial vs U-loop), not isinstance
    well: Any = cfg.well
    producer_section = getattr(well, "producer_section", None)
    if producer_section is not None and (producer_section.inner_radius, producer_section.roughness) != (
        well.vertical_section.inner_radius,
        well.vertical_section.roughness,
    ):
        raise ValueError(
            "NREL SBT has one radius and roughness for both vertical wells; "
            "producer_section differs from vertical_section"
        )
    lines = [
        f"sbt_version = {version}",
        f"variableflowrate = {int(varying)}",
        f"variableinjectiontemperature = {int(varying)}",
        "fullyimplicit = 1",
        f"accuracy = {accuracy}",
        "FMM = 0",
        f"m = {periods[0].mass_flow!r}",
        f"Tin = {periods[0].inlet_temperature!r}",
        f"cp_f = {heat_capacity!r}",
        f"rho_f = {density!r}",
        f"k_f = {conductivity!r}",
        f"mu_f = {viscosity!r}",
        f"Tsurf = {rock.surface_temperature!r}",
        f"GeoGradient = {rock.geothermal_gradient!r}",
        f"k_m = {rock.conductivity!r}",
        f"c_m = {rock.heat_capacity!r}",
        f"rho_m = {rock.density!r}",
        f"times = np.array({np.asarray(times, dtype=float).tolist()!r})",
    ]
    if version == 2:
        if isinstance(fluid, ConstantProperties):
            lines += ["variablefluidproperties = 0", "fluid = 1"]
        elif str(fluid) in ("Water", "CO2"):
            lines += ["variablefluidproperties = 1", f"fluid = {1 if str(fluid) == 'Water' else 2}"]
        else:
            raise ValueError(f"NREL SBT v2 has property tables for water and CO2 only, not {fluid!r}")
        if hasattr(well, "trajectory"):
            roughness, diameter = well.roughness, 2 * (well.annulus_outer_radius - well.tube_outer_radius)
        else:
            roughness, diameter = well.vertical_section.roughness, 2 * well.vertical_section.inner_radius
        # SBT.py multiplies piperoughness by the diameter and divides it again in Colebrook:
        # it acts as a relative roughness
        lines += [f"Pin = {periods[0].inlet_pressure / 1e5!r}", f"piperoughness = {roughness / diameter!r}"]
    if hasattr(well, "trajectory"):  # coaxial
        configuration = 1
        tube_layers_resistance, tube_outer_radius = layers_resistance(
            well.tube_inner_radius, well.tube_layers
        )
        tube_conductivity = (
            np.log(tube_outer_radius / well.tube_inner_radius) / (2 * np.pi * tube_layers_resistance)
            if tube_layers_resistance > 0
            else 1e3
        )
        trajectory = np.asarray(well.trajectory)
        lines += [
            "clg_configuration = 1",
            f"x = {_column(trajectory[:, 0])}",
            f"y = {_column(trajectory[:, 1])}",
            f"z = {_column(trajectory[:, 2])}",
            f"radius = {well.annulus_outer_radius!r}",
            f"radiuscenterpipe = {well.tube_inner_radius!r}",
            f"thicknesscenterpipe = {tube_outer_radius - well.tube_inner_radius!r}",
            f"k_center_pipe = {tube_conductivity!r}",
            f"coaxialflowtype = {1 if well.flow.upper() == 'CXA' else 2}",
        ]
    else:  # U-loop
        configuration = 2
        injector, producer = (
            np.asarray(well.injector),
            np.asarray(well.producer)[::-1],
        )  # producer in flow direction
        n_points = max(len(lateral) for lateral in well.laterals)
        laterals = [_resample(np.asarray(lateral), n_points) for lateral in well.laterals]
        net = result.network
        flowing = np.nonzero(np.asarray(result.mass_flow) > 0)[0]  # the split of the last step with flow
        last_flow_step = int(flowing[-1]) if flowing.size else -1
        lateral_shares = np.array(
            [
                result.branch_fractions[last_flow_step, i]
                for i, branch in enumerate(net.branches)
                if branch.name.startswith("lateral")
            ]
        )

        def lateral_matrix(i: int) -> str:
            return f"np.array({np.column_stack([lateral[:, i] for lateral in laterals]).round(6).tolist()!r})"

        lines += [
            "clg_configuration = 2",
            f"xinj = {_column(injector[:, 0])}",
            f"yinj = {_column(injector[:, 1])}",
            f"zinj = {_column(injector[:, 2])}",
            f"xprod = {_column(producer[:, 0])}",
            f"yprod = {_column(producer[:, 1])}",
            f"zprod = {_column(producer[:, 2])}",
            f"xlat = {lateral_matrix(0)}",
            f"ylat = {lateral_matrix(1)}",
            f"zlat = {lateral_matrix(2)}",
            f"numberoflaterals = {len(laterals)}",
            f"lateralflowallocation = {(lateral_shares / lateral_shares.sum()).tolist()!r}",
            "lateralflowmultiplier = 1",
            f"radiusvertical = {well.vertical_section.inner_radius!r}",
            f"radiuslateral = {well.lateral_section.inner_radius!r}",
            "x = np.concatenate((xinj, xprod))",
            "y = np.concatenate((yinj, yprod))",
            "z = np.concatenate((zinj, zprod))",
            "for i in range(numberoflaterals):",
            "    x = np.concatenate((x, xlat[:, i].reshape(-1, 1)))",
            "    y = np.concatenate((y, ylat[:, i].reshape(-1, 1)))",
            "    z = np.concatenate((z, zlat[:, i].reshape(-1, 1)))",
        ]
    ns = run_reference(
        sbt_path, configuration, 1.0, 3600.0, overrides="\n".join(lines + [overrides]), profiles=profiles
    )
    out = {
        "time_s": np.asarray(ns["times"][1:]),
        "outlet_temperature_C": np.asarray(ns["Toutput"][1:]),
        "wall_s": ns["_wall"],
    }
    if version == 2:
        out["outlet_pressure_bar"] = np.asarray(ns["Poutput"][1:])
        if (
            configuration == 2
        ):  # SBT.py stores the injector, the producer, then the interior nodes of each lateral
            xyz = np.delete(
                np.column_stack([np.ravel(ns[axis]) for axis in ("x", "y", "z")]),
                ns["lateralfirstandlastnodes"],
                axis=0,
            )
            n_injector_nodes, n_producer_nodes, n_lateral_nodes = (
                len(ns["xinj"]),
                len(ns["xprod"]),
                ns["xlat"].shape[0] - 2,
            )
            producer_nodes = np.arange(n_injector_nodes, n_injector_nodes + n_producer_nodes)
            if (
                xyz[producer_nodes[0], 2] > xyz[producer_nodes[-1], 2]
            ):  # listed from the top: reverse to flow order
                producer_nodes = producer_nodes[::-1]
            out.update(
                node_xyz=xyz,
                node_temperature_C=np.asarray(ns["Tfluidnodesstore"])[:, 1:].T,
                node_pressure_bar=np.asarray(ns["Pfluidnodesstore"])[:, 1:].T / 1e5,
                path=np.concatenate(
                    [
                        np.arange(n_injector_nodes),
                        n_injector_nodes + n_producer_nodes + np.arange(n_lateral_nodes),
                        producer_nodes,
                    ]
                ),
            )
    return out


def compare_case(
    case_file: str | Path, sbt_path: str | Path = DEFAULT_SBT, plot: str | Path | None = None
) -> int:
    """Run a CLG-SAM input file and NREL SBT v1 on the same case; print and plot both."""
    from clg_sam import load_case, viz

    case = load_case(case_file)
    res = Simulator(case.config).run()
    refs = {f"NREL SBT v{v}": nrel_reference(res, sbt_path, version=v) for v in (1, 2)}
    print(
        f"{case.name}: outlet temperature at the end  CLG-SAM {res.outlet_temperature[-1]:.2f} degC "
        f"({res.timings.wall:.1f} s), "
        + ", ".join(
            f"{label} {reference['outlet_temperature_C'][-1]:.2f} degC ({reference['wall_s']:.1f} s)"
            for label, reference in refs.items()
        )
    )
    if plot:
        viz.plot_reference_comparison(res, refs, plot)
        print(f"figure written to {plot}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: compare NREL SBT v1 and CLG-SAM; return the exit code."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sbt", nargs="?", default=str(DEFAULT_SBT), help="path to NREL SBT.py")
    ap.add_argument("--days", type=float, default=30.0)
    ap.add_argument("--time-step", type=float, default=3600.0)
    ap.add_argument("--backend", default="Rust")
    ap.add_argument("--plot", default=None, help="write a comparison figure to this path")
    ap.add_argument("--case", default=None, help="compare on this CLG-SAM input file instead")
    args = ap.parse_args(argv)
    sbt_path = Path(args.sbt)
    if not sbt_path.is_file():
        print(
            f"NREL reference SBT.py not found at:\n    {sbt_path}\n\n"
            "The reference model is not distributed with CLG-SAM. To run this validation:\n"
            "  1. download SBT.py from https://github.com/NREL/SBT\n"
            "     (e.g. git clone https://github.com/NREL/SBT.git)\n"
            "  2. pass its path as the first argument:\n"
            "       uv run python validation/compare_with_nrel_sbt.py path/to/SBT.py\n"
            f"     or place it at the default location:\n       {DEFAULT_SBT}",
            file=sys.stderr,
        )
        return 2
    if args.case:
        return compare_case(args.case, sbt_path, args.plot)
    rows = []
    curves = []
    for configuration, label in ((1, "coaxial CXA"), (2, "U-loop, 3 laterals")):
        ns = run_reference(sbt_path, configuration, args.days, args.time_step)
        reference_time = ns["times"][1:]
        reference_temperature = ns["Toutput"][1:]
        res, wall_time = clg_sam_from_reference(ns, configuration, args.days, args.time_step, args.backend)
        clg_sam_outlet_temperature = res.outlet_temperature
        temperature_difference = clg_sam_outlet_temperature - reference_temperature
        late = reference_time > 86400.0
        rows.append(
            (
                label,
                ns["_wall"],
                wall_time,
                np.max(np.abs(temperature_difference)),
                np.max(np.abs(temperature_difference[late])),
                reference_temperature[-1],
                clg_sam_outlet_temperature[-1],
            )
        )
        curves.append((label, res, {"time_s": reference_time, "outlet_temperature_C": reference_temperature}))
    print(f"\nNREL SBT v1 vs CLG-SAM ({args.backend}), {args.days:g} days, time step = {args.time_step:g} s")
    print(
        f"{'case':22s} {'t_ref[s]':>9s} {'t_model[s]':>10s} {'max|dT|':>9s} {'max|dT| t>1d':>13s} "
        f"{'T_end ref':>10s} {'T_end model':>11s}"
    )
    for row in rows:
        print(
            f"{row[0]:22s} {row[1]:9.2f} {row[2]:10.2f} {row[3]:9.3f} {row[4]:13.3f} "
            f"{row[5]:10.3f} {row[6]:11.3f}"
        )
    if args.plot:
        from clg_sam import viz

        out = Path(args.plot)
        for label, res, reference in curves:
            stem = "coaxial" if label.startswith("coaxial") else "uloop"
            figure_path = out.with_name(f"{out.stem}_{stem}{out.suffix or '.png'}")
            viz.plot_reference_comparison(res, reference, figure_path, label="NREL SBT v1")
            print(f"figure written to {figure_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
