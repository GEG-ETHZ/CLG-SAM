"""Run (or reload) the example AGS cases and draw their figures:  just examples
(or: uv run python examples/run_examples.py)

Every case is one YAML file in this folder; results go to examples/output/<case>/:
  <case>.h5 (all results), figures/, paraview/, viewer.html, plus examples/output/comparisons/.
A case is simulated only when its input changed since the last run; otherwise the saved
results are loaded (identical, in milliseconds).
"""

import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from clg_sam import SimulationResult, load_case, load_results, viz
from clg_sam.io import export_paraview, export_results_table, read_input, write_outputs

HERE = Path(__file__).parent
CASES = [
    "uloop_circulation_10yr",  # U-loop, 4 laterals: 10 years of circulation
    "uloop_seasonal_storage",  # U-loop: 3 x (3 mo hot injection, 3 mo soak, 3 mo production, 3 mo wait)
    "coaxial_cxa_circulation_10yr",  # coaxial, inject down the annulus, produce up the tube
    "coaxial_cxc_circulation_10yr",  # coaxial, inject down the tube, produce up the annulus
    "coaxial_seasonal_storage",  # coaxial CXA with the seasonal storage schedule
]
RERUN = False  # True: simulate every case again

# NREL SBT (v1, v2) for the comparison of constant-operation cases (skipped if SBT.py is missing)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
from compare_with_nrel_sbt import nrel_reference  # noqa: E402


def same_input(h5: Path, data: dict[str, Any]) -> bool:
    """Return True when the input stored in ``h5`` equals ``data``."""
    with h5py.File(h5) as h:
        return bool(json.loads(h["input"].attrs["case_json"]) == json.loads(json.dumps(data)))


def run_or_load(name: str) -> tuple[dict[str, SimulationResult], Path]:
    """Simulate case ``name`` if its input changed, otherwise load its saved results."""
    file = HERE / f"{name}.yaml"
    data = read_input(file)
    case = load_case(data, file=file)
    out = case.output.directory
    h5 = out / f"{out.name}.h5"
    if RERUN or not h5.exists() or not same_input(h5, data):
        print(f"{name}: simulating ...")
        results = viz.run_backends(case.config, backends=case.engines)
        write_outputs(results, out, case=case, results_table=case.output.results_table)
    else:
        print(f"{name}: loading {h5.name}")
        results = load_results(h5)
        if case.output.results_table != "none":
            table = out / "results_table.csv"
            export_results_table(results[case.primary_engine], table, case.output.results_table)
    return results, out


def middle_element(r: SimulationResult) -> int:
    """Rock element in the middle of the heat-exchanging section (first lateral / middle of the well)."""
    net = r.network
    lateral = [b for b in net.branches if b.name.startswith("lateral")]
    cells = lateral[0].cells if lateral else net.rock_element_cell
    return int(net.cell_rock_element[cells[len(cells) // 2]]) if lateral else int(len(cells) // 2)


runs: dict[str, SimulationResult] = {}
for name in CASES:
    results, out = run_or_load(name)
    r = results["Rust"]
    runs[name] = r
    fig = out / "figures"
    viz.plot_schematic(results, fig / "scheme.png")  # U-loop: system + cross-sections; coaxial: pipe-in-pipe
    viz.plot_wellhead(results, fig / "wellhead.png")
    viz.plot_energy(results, fig / "energy.png")
    viz.plot_well_profiles(results, fig / "well_profiles.png")  # P and T of the wells (and laterals)
    viz.plot_profiles(results, fig / "profiles.png")  # along the flow path, incl. rock wall
    cross = viz.cross_section(r, element=middle_element(r), half_width=60.0)
    viz.plot_section(
        results,
        cross,
        fig / "rock_cross_section.png",
        times=["1 month", "1 year", float(r.time[-1]) / 86400],  # days, or a time with a unit
    )
    try:  # NREL SBT needs one constant operating period
        refs = {f"NREL SBT v{v}": nrel_reference(r, version=v) for v in (1, 2)}
        viz.plot_reference_comparison(results, refs, fig / "nrel_comparison.png")
    except ValueError:
        pass
    except FileNotFoundError as exc:
        print(f"  NREL comparison skipped: {exc}")
    export_paraview(r, out)  # output/<case>/paraview/
    viz.write_viewer(results, out / "viewer.html", figures=fig)
    assert r.travel_time is not None  # None only for old result files; nanmean(None) failed there too
    mean_travel_time_hours = np.nanmean(r.travel_time) / 3600
    per_period = ", ".join(
        f"{key.removeprefix('rock_heat_').removesuffix('_J')}: {energy / 3.6e9:.0f}"
        for key, energy in r.energy_balance().items()
        if key.startswith("rock_heat_") and key != "rock_heat_J"
    )
    print(
        f"  outlet temperature at the end {r.outlet_temperature[-1]:.2f} degC, "
        f"mean travel time {mean_travel_time_hours:.1f} h, "
        f"energy per period [MWh]: {{{per_period}}}"
    )

# comparisons between cases (output/comparisons/)
cmp = HERE / "output" / "comparisons"
viz.plot_wellhead(
    {
        "CXA (inject annulus)": runs["coaxial_cxa_circulation_10yr"],
        "CXC (inject tube)": runs["coaxial_cxc_circulation_10yr"],
    },
    cmp / "coaxial_cxa_vs_cxc.png",
)
viz.plot_wellhead(
    {"U-loop": runs["uloop_seasonal_storage"], "coaxial CXA": runs["coaxial_seasonal_storage"]},
    cmp / "seasonal_storage_uloop_vs_coaxial.png",
)
print(f"figures in output/<case>/figures and {cmp}")
