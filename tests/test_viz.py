"""Post-processing: every figure function, the data writers and the batch report.

Each test runs for both topologies (U-loop and coaxial).
"""

import csv
import dataclasses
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
    run_simulation,
    vertical_trajectory,
    viz,
)
from clg_sam.fluid_dynamics import WellboreFluidSolver
from clg_sam.io import load_results, read_results, write_outputs
from clg_sam.orchestrator import SimulationResult
from clg_sam.properties import make_properties
from clg_sam.viz import plots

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
        (viz.plot_heat_sources, {"times": "period_ends"}),
        (viz.plot_pumping, {"pump_efficiency": 0.7}),
        (viz.plot_cooled_radius, {}),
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


def test_well_parts_add_up_to_the_rock_heat(results: Results) -> None:
    """The parts cover every rock element once, and their energies sum to the rock heat."""
    r = results["Rust"]
    parts = plots._well_parts(r.network)
    names = [name for name, _, _ in parts]
    coaxial = r.network.topology.startswith("coaxial")
    assert names == (
        ["near-vertical part", "near-horizontal part"]
        if coaxial
        else ["injector", "lateral-1", "lateral-2", "producer"]
    )
    elements = np.concatenate([part for _, part, _ in parts])
    assert sorted(elements) == list(range(r.network.rock_segments.n_segments))
    groups = plots._part_energy(r, parts)
    assert len(groups) == 2  # the run charges and extracts: shown apart
    total = sum(energy.sum() for _, energy, _ in groups)
    assert total == pytest.approx(r.energy_balance()["rock_heat_J"] / 3.6e9, rel=1e-9)
    for _, energy, meaningful in groups:  # no shares between parts of opposite sign
        assert not (meaningful and energy.min() < 0 < energy.max())


def test_pressure_loss_is_friction_minus_drive(results: Results) -> None:
    """Loss + thermosiphon drive equals the solver's own friction and acceleration loss."""
    r = results["Rust"]
    net = r.network
    steps = [3, 11, 20, 29]  # charge, charge, extract, extract (the soak is steps 12-17)
    drive = plots._thermosiphon_drive(r, steps)
    solver = WellboreFluidSolver(net, r.config.solver)
    for step, step_drive in zip(steps, drive):
        for branch, fraction in zip(net.branches, r.branch_fractions[step]):
            branch.fraction = float(fraction)
        solver.cell_flow_fraction = net.cell_fraction()
        state = WATER.state(r.node_pressure[step], r.node_temperature[step])
        hydraulics = solver.cell_hydraulics(state, float(r.mass_flow[step]))
        no_gravity = dataclasses.replace(hydraulics, gravity_pressure_drop=np.zeros(net.n_cells))
        friction = -solver.march_pressure(no_gravity, 0.0)[net.outlet_node]
        loss = r.inlet_pressure[step] - r.outlet_pressure[step]
        assert friction > 0
        assert loss + step_drive == pytest.approx(friction, rel=1e-3, abs=5.0)


def test_thermosiphon_drive_of_boiling_fluid() -> None:
    """Liquid and vapour together: the density comes from the enthalpy, as in the simulation."""
    day = 86400.0
    well = CoaxialWell(np.array([[0.0, 0, 0], [0, 0, -2000], [1500, 0, -2000]]), flow="CXA")
    period = OperatingPeriod("circulation", 2 * day, "CO2", 10.0, 30.0, 72e5)
    r = run_simulation(SimulationConfig(well, RockProperties(), [period], day, backend="NumPy"))
    assert r.two_phase()[0] == 2
    solver = WellboreFluidSolver(r.network, r.config.solver)
    state = make_properties("CO2").state_from_enthalpy(r.node_pressure[-1], r.node_enthalpy[-1])
    hydraulics = solver.cell_hydraulics(state, 10.0)
    no_gravity = dataclasses.replace(hydraulics, gravity_pressure_drop=np.zeros(r.network.n_cells))
    friction = -solver.march_pressure(no_gravity, 0.0)[r.network.outlet_node]
    loss = r.inlet_pressure[-1] - r.outlet_pressure[-1]
    assert loss + plots._thermosiphon_drive(r, [1])[0] == pytest.approx(friction, rel=1e-3)


def test_pump_power(results: Results) -> None:
    r = results["Rust"]
    power = plots._pump_power(r, 0.5)
    loss = np.maximum(r.inlet_pressure - r.outlet_pressure, 0.0)
    density = WATER.density(r.inlet_pressure, r.inlet_temperature)
    np.testing.assert_allclose(power, r.mass_flow / density * loss / 0.5)
    assert np.all(power[r.mass_flow == 0] == 0)
    with pytest.raises(ValueError, match="pump_efficiency"):
        viz.plot_pumping(r, pump_efficiency=0.0)


def test_middle_node_is_at_half_the_length() -> None:
    # elements that get shorter towards the toe: the middle one is not half-way down
    depth = np.array([0.0, 100, 200, 300, 400, 450, 475, 490, 496, 500])
    assert plots._middle_node(np.column_stack([0 * depth, depth])) == 3
    assert plots._middle_node(np.zeros((5, 2))) == 0  # a vertical well seen from above


def test_reach_takes_the_outermost_crossing() -> None:
    radius = np.array([0.1, 1.0, 10.0, 100.0])
    assert np.isnan(plots._reach(radius, np.array([0.5, 0.2, 0.0, 0.0]), 1.0))
    assert plots._reach(radius, np.array([-9.0, -2.0, 0.0, 0.0]), 1.0) == pytest.approx(10**0.5)
    # cooled at the wall, still heated farther out: the heated zone is the outermost
    assert plots._reach(radius, np.array([-5.0, 0.0, 2.0, 0.0]), 1.0) == pytest.approx(10**1.5)


def test_cooled_radius(results: Results) -> None:
    r = results["Rust"]
    segs = r.network.rock_segments
    for _, element, direction in plots._radial_lines(r):  # horizontal laterals at one depth: straight down
        np.testing.assert_allclose(direction, [0.0, 0.0, -1.0], atol=1e-9)
        assert abs(segs.end[element, 2] - segs.start[element, 2]) < 1e-6 * segs.length[element]
    steps = plots._radius_steps(r)
    assert len(steps) <= 40 and set(r.period_end_steps()) <= set(steps)


def test_cooled_radius_starts_at_the_wall_temperature() -> None:
    """After a year the line sources of the rock field and the wall model agree at the borehole wall."""
    year = 365.25 * 86400.0
    cfg = SimulationConfig(
        well=_coax(),
        rock=RockProperties(),
        periods=[OperatingPeriod("circulation", year, WATER, 10.0, 20.0, 100e5)],
        time_step_growth=1.3,
        max_time_step=14 * 86400.0,
    )
    r = run_simulation(cfg)
    fig = viz.plot_cooled_radius(r, times="end")
    (_, element, _), *_ = plots._radial_lines(r)
    wall_change = (
        r.rock_wall_temperature[-1, element]
        - r.config.rock.initial_temperature(r.network.rock_segments.midpoint[[element], 2])[0]
    )
    change = np.asarray(fig.axes[1].lines[0].get_ydata(), dtype=float)
    assert wall_change < -10.0
    assert change[0] == pytest.approx(wall_change, abs=0.3)
    assert np.all(np.diff(change) > -1e-9) and abs(change[-1]) < 0.01  # fades out with the radius
    plt.close(fig)


def test_storage_cycles(results: Results, tmp_path: Path) -> None:
    """One cycle gives no figure; repeated ones are split where charging starts again."""
    path = tmp_path / "cycles.png"
    assert viz.plot_storage_cycles(results, path) is None and not path.exists()
    r = results["Rust"]
    # periods: extract, charge, charge, wait, extract, charge (energy per step of 1 s)
    energy_mwh = np.array([5.0, -10.0, -10.0, -0.05, 12.0, -8.0])
    cycles = dataclasses.replace(
        r,
        time=np.arange(1.0, 7.0),
        period=np.arange(6),
        period_names=["a", "b", "c", "d", "e", "f"],
        rock_heat_flow=energy_mwh * 3.6e9,
    )
    stored, recovered = zip(*plots._storage_cycles(cycles))
    assert stored == pytest.approx((20.05, 8.0)) and recovered == pytest.approx((12.0, 0.0))
    fig = viz.plot_storage_cycles(cycles, path)
    assert fig is not None and path.exists()
    ratio = np.asarray(fig.axes[1].lines[0].get_ydata(), dtype=float)
    assert ratio[0] == pytest.approx(12.0 / 20.05) and np.isnan(ratio[1])  # nothing extracted yet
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


def test_section_color_scale_ignores_overshoot(results: Results) -> None:
    """One impossible value, as next to a junction, does not set the colour scale of a section."""
    r = results["Rust"]
    sec = viz.cross_section(r, 3, 3.0, 11)
    (field,) = viz.section_fields(r, sec, [30])
    field[0, 0] = -500.0
    fig = viz.plot_section(r, sec, steps=[30], fields=[field])
    wall_change = r.rock_wall_temperature - r.config.rock.initial_temperature(
        r.network.rock_segments.midpoint[:, 2]
    )
    largest = np.abs(wall_change).max()
    top_band = fig.axes[0].collections[0].norm.vmax
    assert top_band is not None and largest <= top_band <= max(1.0, 2.5 * largest)
    plt.close(fig)


def test_junction_zoom_stays_smaller_than_the_laterals(
    results: Results, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a long run too, when the other planes grow with the diffusion length."""
    monkeypatch.setattr("clg_sam.viz.sections.diffusion_length", lambda _: 40.0)  # about 10 years
    planes = {section.name: section for section in viz.default_sections(results["Rust"], n_cross=11)}
    if "plan_junction" not in planes:
        pytest.skip("only U-loops have a junction")
    zoom = planes["plan_junction"]
    assert np.ptp(zoom.u_coordinates) == pytest.approx(300.0)  # half of the 600 m long laterals
    assert np.ptp(zoom.v_coordinates) == pytest.approx(300.0)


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
        fluid_enthalpy_table = np.loadtxt(
            tmp_path / "data" / "Rust" / "fluid_enthalpy.csv", delimiter=",", skiprows=1
        )
        np.testing.assert_allclose(fluid_enthalpy_table[:, 2:], r.node_enthalpy / 1e3, rtol=1e-5)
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
    # only the master file and the results table unless extras are asked for
    assert files == [out / "my_case.h5", out / "results_table.csv"]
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


@pytest.mark.parametrize("figures", ["key", "all", ["sections"]])
def test_section_planes_drawn(
    results: Results, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, figures: str | list[str]
) -> None:
    """ "key" draws one cross-section, "all" and a list every plane; each field is evaluated once."""
    r = results["Rust"]
    evaluated: list[str] = []
    section_fields = plots.section_fields

    def counted(result: Any, section: viz.Section, steps: Any) -> Any:
        evaluated.append(section.name)
        return section_fields(result, section, steps)

    monkeypatch.setattr(plots, "section_fields", counted)
    viz.full_report(
        r,
        tmp_path,
        figures=figures,
        times="end",
        section_resolution=11,
        kernel_benchmark=False,
        write_data=False,
        report=False,
        verbose=False,
    )
    names = [path.stem.split("_", 1)[1] for path in sorted((tmp_path / "figures").glob("*.png"))]
    drawn = [name.removeprefix("section_") for name in names if name.startswith("section_")]
    planes = [section.name for section in viz.default_sections(r, n_cross=11)]
    assert drawn == evaluated
    if figures == "key":
        assert len(drawn) == 1 and drawn[0].startswith("cross")
    else:
        assert drawn == planes
    new = {"heat_sources", "pumping", "cooled_radius"}
    assert new <= set(names) if figures == "all" else not new & set(names)
    assert "storage_cycles" not in names  # one cycle only
