"""Post-processing: every figure function, the data writers and the batch report.

Each test runs for both topologies (U-loop and coaxial).
"""

import csv
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from numpy.typing import NDArray

from clg_sam import (
    CoaxialWell,
    ConstantProperties,
    MultilateralULoop,
    OperatingPeriod,
    RockProperties,
    SimulationConfig,
    WellSection,
    fan_lateral,
    minimum_curvature,
    resample_polyline,
    vertical_trajectory,
    viz,
)
from clg_sam.io import load_results, read_results, write_outputs
from clg_sam.orchestrator import SimulationResult

WATER = ConstantProperties()
Results = dict[str, SimulationResult]  # one result per engine, keyed by engine name


def _periods() -> list[OperatingPeriod]:
    return [
        OperatingPeriod("charge", 12 * 3600, WATER, 15.0, 90.0, 100e5),
        OperatingPeriod("soak", 6 * 3600, WATER, 0.0, 15.0, 100e5),
        OperatingPeriod("extract", 12 * 3600, WATER, 15.0, 20.0, 100e5),
    ]


def _uloop() -> MultilateralULoop:
    injector = vertical_trajectory(1200.0, max_length=150.0)
    producer = vertical_trajectory(1200.0, x=600.0, max_length=150.0)
    laterals = [fan_lateral(injector[-1], producer[-1], offset, n_segments=6) for offset in (-30.0, 30.0)]
    return MultilateralULoop(injector, producer, laterals, lateral_section=WellSection(0.1, []))


def _coax() -> CoaxialWell:
    measured_depth = [0.0, 800.0, 1100.0, 1500.0]
    trajectory = resample_polyline(
        minimum_curvature(measured_depth, [0.0, 0.0, 90.0, 90.0], [90.0] * 4), 100.0
    )
    return CoaxialWell(trajectory)


@pytest.fixture(scope="module", params=["uloop", "coaxial"])
def results(request: pytest.FixtureRequest) -> Results:
    well = _uloop() if request.param == "uloop" else _coax()
    cfg = SimulationConfig(well=well, rock=RockProperties(), periods=_periods(), time_step=3600.0)
    return viz.run_backends(cfg, backends=("NumPy", "Rust"))


def test_backends_agree(results: Results) -> None:
    numpy_result, rust_result = results["NumPy"], results["Rust"]
    assert np.max(np.abs(numpy_result.outlet_temperature - rust_result.outlet_temperature)) < 1e-9
    assert np.max(np.abs(numpy_result.rock_wall_temperature - rust_result.rock_wall_temperature)) < 1e-9


def test_wall_temperature_consistent_with_heat_flux(results: Results) -> None:
    """q = (T_wall - T_cell) / R.

    So while fluid flows, the wall is hotter than the fluid where q > 0.
    """
    r = results["NumPy"]
    net = r.network
    cells = net.rock_element_cell
    fluid_temperature = 0.5 * (
        r.node_temperature[:, net.cell_upstream_node[cells]]
        + r.node_temperature[:, net.cell_downstream_node[cells]]
    )
    strong_flux = (r.mass_flow > 0)[:, None] & (np.abs(r.rock_heat_flux) > 50.0)
    assert strong_flux.sum() > 100
    assert np.all(
        np.sign(r.rock_wall_temperature - fluid_temperature)[strong_flux]
        == np.sign(r.rock_heat_flux)[strong_flux]
    )


@pytest.mark.parametrize(
    "fn, kwargs",
    [
        (viz.plot_schematic, {}),
        (viz.plot_wellbore_build, {}),
        (viz.plot_3d, {}),
        (viz.plot_3d, {"quantity": "wall"}),
        (viz.plot_wellhead, {}),
        (viz.plot_energy, {}),
        (viz.plot_profiles, {}),
        (viz.plot_well_profiles, {"times": ["6 hours", 1]}),
        (viz.plot_rock_temperature, {}),
        (viz.plot_engine_agreement, {}),
        (viz.plot_runtime, {}),
    ],
)
def test_every_plot_function_returns_a_figure_and_saves(
    results: Results, tmp_path: Path, fn: Callable[..., Any], kwargs: dict[str, Any]
) -> None:
    """Each figure function returns a Figure, and writes a PNG when given a path."""
    path = tmp_path / f"{fn.__name__}.png"
    fig = fn(results, path, **kwargs)
    assert isinstance(fig, Figure) and path.stat().st_size > 1000
    plt.close(fig)
    fig = fn(results, **kwargs)  # without a path: nothing written, figure returned
    assert isinstance(fig, Figure)
    plt.close(fig)


def test_single_result_and_engine_selection(results: Results) -> None:
    fig = viz.plot_profiles(results["NumPy"])
    plt.close(fig)
    fig = viz.plot_rock_temperature(results, engine="NumPy")
    plt.close(fig)
    with pytest.raises(KeyError):
        viz.plot_energy(results, engine="not_an_engine")


def test_runtime_with_kernel_benchmark(results: Results, tmp_path: Path) -> None:
    kernels = viz.benchmark_engines(results, repeats=1, field_points=30)
    assert set(kernels) == {"NumPy", "Rust"}
    assert all(v > 0 for v in kernels["Rust"].values())
    fig = viz.plot_runtime(results, tmp_path / "rt.png", kernels=kernels)
    plt.close(fig)


def test_snapshot_times(results: Results) -> None:
    """Default and requested times are taken at the nearest step and keep their names."""
    r = results["Rust"]  # 30 one-hour steps
    assert viz.snapshot_times(r) == [(24, "1 day"), (30, "1.25 days")]  # "auto": 1 day and the end
    assert viz.snapshot_times(r, ["6 hours", 0.5, "2 years"]) == [(6, "6 hours"), (12, "12 hours")]
    assert viz.snapshot_times(r, "end") == [(30, "1.25 days")]
    assert viz.snapshot_times(r, [1.01, "1 day"]) == [(24, "1 day")]  # the closer request names the step
    with pytest.raises(ValueError, match="step must be between"):
        viz.plot_rock_temperature(r, step=0)
    assert [step for step, _ in viz.snapshot_times(r, "period_ends")] == r.period_end_steps()
    fig = viz.plot_profiles(r, times=["6 hours"])
    labels = [text.get_text() for text in fig.legends[0].get_texts()]
    assert labels[0].startswith("6 hours") and any(label.startswith("(solid line) fluid") for label in labels)
    assert "(dotted line) rock wall" in labels
    plt.close(fig)


def test_sections(results: Results) -> None:
    r = results["Rust"]
    secs = viz.default_sections(r, n_cross=41)
    assert len(secs) >= 3
    sec = viz.cross_section(r, r.network.rock_segments.n_segments // 2, 3.0, 41)
    steps = viz.section_steps(r, [0.25, 1.25])
    assert steps == [6, 30]
    section_temperature = viz.section_fields(r, sec, steps)[0]
    assert np.isnan(section_temperature[20, 20])  # borehole centre is masked
    geotherm_temperature = r.config.rock.initial_temperature(sec.points()[:, 2]).reshape(
        section_temperature.shape
    )
    assert np.nanmax(section_temperature - geotherm_temperature) > 0.5  # charging heated the rock
    fig = viz.plot_section(r, sec, steps=steps)
    plt.close(fig)


@pytest.mark.parametrize("fmt", ["csv", "json", "yaml"])
def test_output_formats(results: Results, tmp_path: Path, fmt: str) -> None:
    files = write_outputs(results, tmp_path, formats=(fmt,))
    assert files and all(f.exists() for f in files)
    r = results["Rust"]
    if fmt == "csv":
        with open(tmp_path / "data" / "Rust" / "wellhead.csv", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == r.time.size and float(rows[-1]["outlet_temperature_C"]) == pytest.approx(
            r.outlet_temperature[-1], abs=1e-6
        )
        fluid_temperature_table = np.loadtxt(
            tmp_path / "data" / "Rust" / "fluid_temperature.csv", delimiter=",", skiprows=1
        )
        assert fluid_temperature_table.shape == (r.time.size, 2 + r.network.n_nodes)
    if fmt == "json":
        summary = json.loads((tmp_path / "data" / "Rust" / "summary.json").read_text(encoding="utf-8"))
        assert summary["backend"] == "Rust" and summary["steps"] == r.time.size


def test_master_file(results: Results, tmp_path: Path) -> None:
    out = tmp_path / "my_case"
    r = results["Rust"]
    sec = viz.cross_section(r, element=3, half_width=2.0, n=11)
    steps = viz.section_steps(r, "end")
    files = write_outputs(
        results,
        out,
        sections=[(sec, steps, viz.section_fields(r, sec, steps))],
        comparison={"simulation": viz.agreement(results)},
    )
    assert files == [out / "my_case.h5"]  # only the master file unless extras are asked for
    d = read_results(files[0])
    assert d["attrs"]["engines"] == list(results)
    np.testing.assert_array_equal(d["Rust"]["wellhead"]["outlet_temperature_C"], r.outlet_temperature)
    assert d["NumPy"]["fields"]["fluid_temperature_C"].shape == r.node_temperature.shape
    assert d["Rust"]["summary"]["attrs"]["energy_balance"]["relative_residual"] < 1e-5
    assert d["Rust"]["time"]["attrs"]["period_names"] == r.period_names
    assert (
        d["sections"][sec.name]["temperature_C"].shape
        == (1,) + d["sections"][sec.name]["temperature_difference_K"].shape[1:]
    )
    assert "outlet_temperature_max_abs_K" in d["comparison"]["attrs"]["simulation"]["Rust"]
    import h5py

    with h5py.File(files[0]) as h:
        assert h["Rust/wellhead/outlet_temperature_C"].attrs["units"] == "degC"  # self-describing


def test_load_results_reproduces_the_run(results: Results, tmp_path: Path) -> None:
    f = write_outputs(results, tmp_path / "case")[0]
    loaded = load_results(f)
    assert list(loaded) == list(results)
    points = np.array([[1.0, 0.5, -1000.0], [5.0, -2.0, -1500.0], [2.0, 1.0, -200.0]])
    for name, r in results.items():
        loaded_result = loaded[name]
        np.testing.assert_array_equal(loaded_result.network.node_xyz, r.network.node_xyz)
        np.testing.assert_array_equal(loaded_result.node_temperature, r.node_temperature)
        np.testing.assert_array_equal(loaded_result.outlet_pressure, r.outlet_pressure)
        assert loaded_result.energy_balance() == r.energy_balance()
        for step in (3, None):  # rock field anywhere, at any saved time: identical to the live model
            np.testing.assert_array_equal(
                loaded_result.rock_temperature(points, step), r.rock_temperature(points, step)
            )
    plt.close(viz.plot_profiles(loaded))


def test_well_profiles_and_reference_comparison(results: Results, tmp_path: Path) -> None:
    r = results["Rust"]
    fig = viz.plot_well_profiles(results, tmp_path / "wp.png")
    n_rows = 2 if any(branch.name.startswith("lateral") for branch in r.network.branches) else 1
    assert len(fig.axes) == 2 * n_rows and (tmp_path / "wp.png").exists()
    plt.close(fig)
    reference = {"time_s": r.time[::3], "outlet_temperature_C": r.outlet_temperature[::3] + 0.5}
    fig = viz.plot_reference_comparison(results, reference, tmp_path / "ref.png", label="reference")
    np.testing.assert_allclose(
        np.asarray(fig.axes[1].lines[0].get_ydata()), -0.5, atol=1e-9
    )  # model - reference
    plt.close(fig)


def _vtk_array(path: Path, name: str) -> NDArray[Any]:
    """Decode one appended raw array of a VTK XML file written by export_paraview."""
    import re

    raw = path.read_bytes()
    head, data = raw.split(b'<AppendedData encoding="raw">\n_', 1)
    match = re.search(
        rf'<DataArray type="(\w+)" Name="{name}" NumberOfComponents="(\d)" format="appended" '
        rf'offset="(\d+)"/>',
        head.decode(),
    )
    assert match is not None, f"array {name!r} not found"
    tag = match.groups()
    offset = int(tag[2])
    n_bytes = int(np.frombuffer(data[offset : offset + 8], dtype=np.uint64)[0])
    return np.frombuffer(
        data[offset + 8 : offset + 8 + n_bytes], dtype={"Float64": np.float64, "Int64": np.int64}[tag[0]]
    )


def test_paraview_export(results: Results, tmp_path: Path) -> None:
    r = results["Rust"]
    files = write_outputs(results, tmp_path / "case", formats=("paraview",))
    pv = tmp_path / "case" / "paraview"
    assert pv / "wells.pvd" in files
    pvd = (pv / "wells.pvd").read_text(encoding="utf-8")
    assert pvd.count("<DataSet") == r.time.size and 'file="wells_0000.vtp"' in pvd
    last = sorted(pv.glob("wells_*.vtp"))[-1]
    np.testing.assert_array_equal(_vtk_array(last, "fluid_temperature_C"), r.node_temperature[-1])
    np.testing.assert_array_equal(
        _vtk_array(last, "connectivity").reshape(-1, 2)[:, 0], r.network.cell_upstream_node
    )
    secs = sorted(pv.glob("section_*.pvd"))
    assert secs, "automatic sections are exported"
    grid = sorted(pv.glob(secs[0].stem + "_*.vts"))[-1]
    grid_temperature = _vtk_array(grid, "temperature_C")
    assert (
        np.isnan(grid_temperature).any() and np.isfinite(grid_temperature).sum() > 0.9 * grid_temperature.size
    )  # NaN only inside boreholes


def test_full_report(results: Results, tmp_path: Path) -> None:
    report = viz.full_report(
        results,
        tmp_path / "case",
        figures=["wellhead", "sections", "runtime"],
        formats=("csv",),
        runtime_repeats=1,
        runtime_field_points=20,
        viewer=True,
        verbose=False,
    )
    figs = sorted(path.name for path in (tmp_path / "case" / "figures").glob("*.png"))
    assert any("wellhead" in f for f in figs) and any("runtime" in f for f in figs)
    assert not any("schematic" in f for f in figs)  # only the requested figures
    assert "Isolated engine kernels" in report.read_text(encoding="utf-8")
    html = (tmp_path / "case" / "viewer.html").read_text(encoding="utf-8")
    assert '"node_xyz"' in html and "data:image/png;base64," in html  # figures embedded for the View menu
    assert html.count('"title"') >= 2
