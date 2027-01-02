"""Input files: templates, validation messages, all formats, and an end-to-end run from a file."""

import csv
import importlib.metadata
import json
import os
import shutil
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from clg_sam import (
    CoaxialWell,
    MultilateralULoop,
    OperatingPeriod,
    RockProperties,
    SimulationConfig,
    Simulator,
)
from clg_sam.cli import main as cli
from clg_sam.geometry import build_network
from clg_sam.io import (
    InputError,
    export_results_table,
    load_case,
    load_results,
    read_input,
    read_results,
    template_path,
    write_outputs,
    write_template,
)
from clg_sam.io.case import parse_time
from clg_sam.io.outputs import _interpolation_weights, _table_points, _table_rows
from clg_sam.properties import make_properties
from clg_sam.workflow import run_case


@pytest.mark.parametrize("kind, cls", [("u-loop", MultilateralULoop), ("coaxial", CoaxialWell)])
def test_templates_are_valid(kind: str, cls: type, tmp_path: Path) -> None:
    path = write_template(tmp_path / f"{kind}.yaml", kind)
    case = load_case(path)
    assert isinstance(case.config.well, cls)
    assert case.engines == ("Rust",) and case.primary_engine == "Rust"
    assert [period.name for period in case.config.periods] == ["charge", "soak", "extract"]
    assert {period.fluid for period in case.config.periods} == {"Water"}
    assert case.config.periods[1].mass_flow == 0.0
    assert case.output.directory == tmp_path / "output" / kind  # named after the input file


def test_mixed_fluids_are_reported(tmp_path: Path) -> None:
    d = read_input(template_path("u-loop"))
    d["periods"][2]["fluid"] = "CO2"
    with pytest.raises(InputError, match="same fluid"):
        load_case(d, base_dir=tmp_path)


def test_producer_section_key_and_saved_config(tmp_path: Path) -> None:
    from clg_sam.io.saved import config_from_dict, config_to_dict

    d = read_input(template_path("u-loop"))
    d["well"]["producer_section"] = {
        "inner_radius_m": 0.1,
        "layers": [
            {"name": "tubing", "thickness_m": 0.008, "conductivity_W_mK": 45.0},
            {"name": "insulation", "thickness_m": 0.02, "conductivity_W_mK": 0.02},
        ],
    }
    well = cast(MultilateralULoop, load_case(d, base_dir=tmp_path).config.well)
    assert well.producer_section is not None
    assert well.producer_section.inner_radius == 0.1
    assert [layer.name for layer in well.producer_section.layers] == ["tubing", "insulation"]
    default = cast(
        MultilateralULoop, load_case(read_input(template_path("u-loop")), base_dir=tmp_path).config.well
    )
    assert default.producer_section is None
    saved = cast(
        MultilateralULoop, config_from_dict(config_to_dict(load_case(d, base_dir=tmp_path).config)).well
    )
    assert saved.producer_section == well.producer_section
    d["well"]["producer_section"]["depth_range_m"] = [0.0, 1500.0]
    well = cast(MultilateralULoop, load_case(d, base_dir=tmp_path).config.well)
    assert well.producer_section_depths is not None
    assert list(well.producer_section_depths) == [0.0, 1500.0]
    saved = cast(
        MultilateralULoop, config_from_dict(config_to_dict(load_case(d, base_dir=tmp_path).config)).well
    )
    assert saved.producer_section_depths is not None
    assert list(saved.producer_section_depths) == [0.0, 1500.0]
    d["well"]["producer_section"]["depth_range_m"] = [1500.0, 100.0]
    with pytest.raises(InputError, match="depth_range_m"):
        load_case(d, base_dir=tmp_path)


def test_junction_segment_length_key_and_older_result_files(tmp_path: Path) -> None:
    from clg_sam.io.saved import config_from_dict, config_to_dict

    d = read_input(template_path("u-loop"))
    d["well"]["junction_segment_length_m"] = 5.0
    config = load_case(d, base_dir=tmp_path).config
    assert cast(MultilateralULoop, config.well).junction_segment_length == 5.0
    stored = config_to_dict(config)
    assert cast(MultilateralULoop, config_from_dict(stored).well).junction_segment_length == 5.0
    # files written before the option existed have uniform elements
    del stored["well"]["junction_segment_length"]
    well = cast(MultilateralULoop, config_from_dict(stored).well)
    assert well.junction_segment_length == well.max_segment_length


def _small(kind: str = "u-loop") -> dict[str, Any]:
    d = read_input(template_path(kind))
    d["simulation"]["engines"] = ["NumPy"]
    d["simulation"]["primary_engine"] = "NumPy"
    d["simulation"]["time_step_hours"] = 2.0
    for period, days in zip(d["periods"], (0.5, 0.25, 0.5)):
        period["duration_days"] = days
    d["output"]["formats"] = ["csv", "json"]
    d["output"]["figures"] = ["wellhead", "energy"]
    return d


def test_same_schema_as_json_and_yaml(tmp_path: Path) -> None:
    import yaml

    d = _small()
    (tmp_path / "c.json").write_text(json.dumps(d), encoding="utf-8")
    a = load_case(tmp_path / "c.json")
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(d), encoding="utf-8")
    b = load_case(tmp_path / "c.yaml")
    assert a.config.time_step == b.config.time_step == 7200.0
    assert len(a.config.periods) == len(b.config.periods) == 3


def test_yaml_is_read_with_yaml_1_2_rules_and_toml_still_works(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("x: 1e-6\ny: no\nz: 5\nw: [1.5e+3, .5]\nb: true\n", encoding="utf-8")
    assert read_input(tmp_path / "a.yaml") == {"x": 1e-6, "y": "no", "z": 5, "w": [1500.0, 0.5], "b": True}
    (tmp_path / "a.toml").write_text(
        '[simulation]\ntime_step_hours = 2.0\n[[periods]]\nname = "a"\n', encoding="utf-8"
    )
    assert read_input(tmp_path / "a.toml") == {
        "simulation": {"time_step_hours": 2.0},
        "periods": [{"name": "a"}],
    }
    (tmp_path / "bad.yaml").write_text("a: [1, 2\n", encoding="utf-8")
    with pytest.raises(InputError, match="YAML syntax error"):
        read_input(tmp_path / "bad.yaml")


def test_all_problems_reported_with_suggestions() -> None:
    d = _small()
    d["rock"]["conductivty_W_mK"] = d["rock"].pop("conductivity_W_mK")
    d["periods"][0]["mass_flow_kg_s"] = -1.0
    d["simulation"]["engines"] = ["Fortran"]
    d["output"]["formats"] = ["netcdf"]
    d["output"]["figures"] = ["runtimes"]
    d["well"]["laterals"][0]["kind"] = "spiral"
    with pytest.raises(InputError) as e:
        load_case(d)
    msg = str(e.value)
    for frag in (
        "did you mean 'conductivity_W_mK'",
        "mass_flow_kg_s' must be >= 0",
        "unknown engine 'Fortran'",
        "unknown format 'netcdf'",
        "did you mean 'runtime'",
        "must be one of",
    ):
        assert frag in msg, frag
    assert len(e.value.problems) >= 6


def test_trajectory_kinds_and_csv(tmp_path: Path) -> None:
    (tmp_path / "inj.csv").write_text("x_m,y_m,z_m\n0,0,0\n0,0,-800\n0,0,-1500\n", encoding="utf-8")
    d = _small()
    d["well"]["injector"] = {"kind": "csv", "file": "inj.csv"}
    d["well"]["producer"] = {"kind": "points", "points_m": [[1500, 0, 0], [1500, 0, -1500]]}
    d["well"]["laterals"] = [
        {"kind": "points", "points_m": [[0, 0, -1500], [750, 20, -1500], [1500, 0, -1500]]}
    ]
    case = load_case(d, base_dir=tmp_path)
    assert cast(MultilateralULoop, case.config.well).injector[-1][2] == -1500.0
    d["well"]["laterals"][0]["points_m"][0] = [0, 0, -1400]
    with pytest.raises(InputError, match="must start at the injector toe"):
        load_case(d, base_dir=tmp_path)


def test_constant_property_fluid_and_custom_section(tmp_path: Path) -> None:
    d = _small("coaxial")
    for period in d["periods"]:
        period["fluid"] = {
            "density_kg_m3": 1000.0,
            "heat_capacity_J_kgK": 4200.0,
            "viscosity_Pa_s": 6e-4,
            "conductivity_W_mK": 0.65,
        }
    d["output"]["figures"] = ["sections"]
    d["output"]["times"] = "end"
    d["output"]["sections"] = {
        "auto": False,
        "resolution": 21,
        "custom": [{"kind": "cross", "name": "mid", "element": 5, "half_width_m": 3.0}],
    }
    d["output"]["directory"] = str(tmp_path / "out")
    res = run_case(load_case(d, base_dir=tmp_path), verbose=False)
    figs = [path.name for path in (tmp_path / "out" / "figures").glob("*.png")]
    assert figs == ["01_section_mid.png"]
    assert (tmp_path / "out" / "data" / "sections" / "mid.csv").exists()
    assert res.master == tmp_path / "out" / "out.h5"
    assert read_results(res.master)["sections"]["mid"]["temperature_C"].shape == (1, 21, 21)
    assert res.primary.energy_balance()["relative_residual"] < 1e-5


def test_output_times(tmp_path: Path) -> None:
    """output.times takes keywords, days, times with units and a CSV file, and reports mistakes."""
    d = _small("coaxial")
    d["output"]["times"] = [5, "6 months", "1 Year", "2 weeks"]
    assert load_case(d, base_dir=tmp_path).output.times == [5, "6 months", "1 Year", "2 weeks"]
    (tmp_path / "times.csv").write_text("time\n1 day\n\n# note\n3 months, x\n", encoding="utf-8")
    d["output"]["times"] = "times.csv"
    assert load_case(d, base_dir=tmp_path).output.times == ["1 day", "3 months"]
    (tmp_path / "semicolons.csv").write_text("2;a\n4;b\n", encoding="utf-8")
    d["output"]["times"] = "semicolons.csv"
    assert load_case(d, base_dir=tmp_path).output.times == ["2", "4"]
    (tmp_path / "typo.csv").write_text("time\n1 day\n1 dya\n", encoding="utf-8")
    assert parse_time("6 months") == pytest.approx(0.5 * 365.25 * 86400)
    assert parse_time(2) == parse_time("2 days") == 2 * 86400
    for bad, message in (
        (["6 monts"], "not a time: '6 monts'"),
        ([0], "must be positive"),
        ("missing.csv", "cannot read the file"),
        (True, "must be one of"),
        ("typo.csv", "row 3: not a time: '1 dya'"),
    ):
        d["output"]["times"] = bad
        with pytest.raises(InputError, match=message):
            load_case(d, base_dir=tmp_path)
    del d["output"]["times"]
    d["output"]["sections"] = {"times": "end"}
    with pytest.raises(InputError, match="'output.sections.times' has moved"):
        load_case(d, base_dir=tmp_path)


def test_results_table_input(tmp_path: Path) -> None:
    """output.results_table takes an interval, a list, a CSV file or "none", and reports mistakes."""
    d = _small("coaxial")
    del d["output"]["results_table"]
    assert load_case(d, base_dir=tmp_path).output.results_table == "1 month"
    (tmp_path / "times.csv").write_text("time\n1 day\n3 months\n", encoding="utf-8")
    for value, expected in (
        ("1 year", "1 year"),
        (30, 30),
        ("None", "none"),
        ([5, "6 months"], [5, "6 months"]),
        ("times.csv", ["1 day", "3 months"]),
    ):
        d["output"]["results_table"] = value
        assert load_case(d, base_dir=tmp_path).output.results_table == expected
    for bad, message in (
        ("1 mont", "'output.results_table': not a time: '1 mont'"),
        (0, "must be positive"),
        (["6 monts"], "not a time: '6 monts'"),
        ([], "an interval such as"),
        (True, "an interval such as"),
        ("missing.csv", "'output.results_table': cannot read the file"),
    ):
        d["output"]["results_table"] = bad
        with pytest.raises(InputError, match=message):
            load_case(d, base_dir=tmp_path)


def test_results_table_rows() -> None:
    """Nearest steps, no duplicates, the end always last, and no cost for absurdly short intervals."""
    day = 86400.0
    time = np.array([1.0, 2.0, 4.0, 8.0, 10.0]) * day
    assert _table_rows(time, 1).tolist() == [0, 1, 2, 3, 4]
    assert _table_rows(time, 4).tolist() == [2, 3, 4]
    assert _table_rows(time, "1 year").tolist() == [4]
    assert _table_rows(time, 1e-12).tolist() == [0, 1, 2, 3, 4]  # 1e13 requests
    assert _table_rows(time, [7, "2 days", 2.1, 9999]).tolist() == [1, 3, 4]
    assert _table_rows(time, [9999]).tolist() == [4]
    assert _table_rows(time[:1], "1 hour").tolist() == [0]
    # the same steps as a search over every request
    time = np.cumsum(np.random.default_rng(1).uniform(0.1, 3.0, 200)) * day
    for interval in (0.3, 1.7, 11.0):
        requests = np.arange(interval * day, time[-1], interval * day)
        nearest = np.abs(time[:, None] - requests).argmin(axis=0)
        assert _table_rows(time, interval).tolist() == sorted({*nearest.tolist(), time.size - 1})


def _read_table(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.mark.parametrize("kind, fluid", [("u-loop", "Water"), ("coaxial", "CO2"), ("coaxial", "constant")])
def test_results_table_values(kind: str, fluid: str, tmp_path: Path) -> None:
    """The table agrees with the result arrays, the energy balance and the saved results."""
    d = _small(kind)
    for period in d["periods"]:
        period["inlet_pressure_bar"] = 90.0
        period["mass_flow_kg_s"] = min(period["mass_flow_kg_s"], 5.0)
        period["fluid"] = fluid
        if fluid == "constant":
            period["fluid"] = {
                "density_kg_m3": 1000.0,
                "heat_capacity_J_kgK": 4200.0,
                "viscosity_Pa_s": 6e-4,
                "conductivity_W_mK": 0.65,
            }
    d["output"] = {"directory": str(tmp_path / "out"), "results_table": "1 hour", "sections": {"auto": False}}
    res = run_case(load_case(d, base_dir=tmp_path), verbose=False)
    r, net = res.primary, res.primary.network
    rows = _read_table(tmp_path / "out" / "results_table.csv")
    assert len(rows) == r.time.size  # the interval is shorter than the time step

    def column(name: str) -> np.ndarray:
        return np.array([float(row[name] or "nan") for row in rows])

    np.testing.assert_allclose(column("time_days"), r.time / 86400, rtol=1e-7)
    np.testing.assert_allclose(column("outlet_temperature_C"), r.outlet_temperature, rtol=1e-7)
    flowing = r.mass_flow > 0
    power = (
        column("mass_flow_kg_s") * 1e3 * (column("outlet_enthalpy_kJ_kg") - column("inlet_enthalpy_kJ_kg"))
    )
    np.testing.assert_allclose(power[flowing], r.fluid_heat_flow[flowing], rtol=1e-5, atol=1.0)
    # the enthalpies are those of the solver, and consistent with the temperatures
    np.testing.assert_allclose(
        column("outlet_enthalpy_kJ_kg"), r.node_enthalpy[:, net.outlet_node] / 1e3, rtol=1e-7
    )
    properties = make_properties(r.config.periods[0].fluid, r.config.property_backend)
    np.testing.assert_allclose(
        properties.state_from_enthalpy(r.outlet_pressure, r.node_enthalpy[:, net.outlet_node]).temperature,
        r.outlet_temperature,
        atol=1e-9,
    )
    assert r.two_phase() == (0, [])
    assert np.isnan(column("inlet_temperature_C")[~flowing]).all()  # nothing is injected during shut-in
    assert np.isfinite(column("inlet_pressure_bar")).all()

    toe = net.cell_downstream_node[net.branches[0].cells[-1]]
    np.testing.assert_allclose(
        column("bottom_hole_fluid_temperature_C"), r.node_temperature[:, toe], rtol=1e-7
    )
    np.testing.assert_allclose(
        column("bottom_hole_fluid_pressure_bar"), r.node_pressure[:, toe] / 1e5, rtol=1e-7
    )
    np.testing.assert_allclose(
        column("bottom_hole_fluid_enthalpy_kJ_kg"), r.node_enthalpy[:, toe] / 1e3, rtol=1e-7
    )
    if kind == "u-loop":
        lateral = net.branches[1]
        end = net.cell_downstream_node[lateral.cells[-1]]
        np.testing.assert_allclose(
            column("lateral-1_start_fluid_temperature_C"), column("bottom_hole_fluid_temperature_C")
        )
        np.testing.assert_allclose(
            column("lateral-1_end_fluid_temperature_C"), r.node_temperature[:, end], rtol=1e-7
        )
        np.testing.assert_allclose(
            column("lateral-1_end_rock_wall_temperature_C"),
            r.rock_wall_temperature[:, net.cell_rock_element[lateral.cells[-1]]],
            rtol=1e-7,
        )
        flows = [column(f"{b.name}_mass_flow_kg_s") for b in net.branches if b.name.startswith("lateral")]
        np.testing.assert_allclose(np.sum(flows, axis=0), r.mass_flow, rtol=1e-6)
    else:
        assert any("annulus-down_horizontal_middle_fluid_temperature_C" in row for row in rows)
    loaded = export_results_table(load_results(res.master)["NumPy"], tmp_path / "loaded.csv", "1 hour")
    for row, loaded_row in zip(rows, _read_table(loaded)):
        assert row["period"] == loaded_row["period"]
        assert [float(v or 0) for k, v in row.items() if k != "period"] == pytest.approx(
            [float(v or 0) for k, v in loaded_row.items() if k != "period"], rel=1e-6
        )


def test_two_phase_fluid(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Boiling CO2: a warning, and the enthalpies of the solver, which temperature does not give."""
    import dataclasses

    day = 86400.0
    well = CoaxialWell(np.array([[0.0, 0, 0], [0, 0, -2000], [1500, 0, -2000]]), flow="CXA")
    period = OperatingPeriod("circulation", 10 * day, "CO2", 10.0, 30.0, 72e5)
    case = load_case(_small("coaxial"), base_dir=tmp_path)
    case = dataclasses.replace(
        case, config=SimulationConfig(well, RockProperties(), [period], day, backend="NumPy")
    )
    res = run_case(case, output_dir=tmp_path / "out")
    r, net = res.primary, res.primary.network
    assert r.two_phase() == (10, ["tube-up"])
    assert "liquid and vapour together in 10 of 10 steps (tube-up)" in capsys.readouterr().out
    convergence = read_results(res.master)["NumPy"]["summary"]["attrs"]["convergence"]
    assert convergence["two_phase_steps"] == 10 and convergence["two_phase_branches"] == ["tube-up"]

    rows = _read_table(tmp_path / "out" / "results_table.csv")
    inlet, outlet = (float(rows[-1][f"{end}_enthalpy_kJ_kg"]) for end in ("inlet", "outlet"))
    assert outlet == pytest.approx(r.node_enthalpy[-1, net.outlet_node] / 1e3, rel=1e-7)
    assert 10.0 * 1e3 * (outlet - inlet) == pytest.approx(r.fluid_heat_flow[-1], abs=1.0)
    from_temperature = make_properties("CO2").enthalpy(r.outlet_pressure[-1:], r.outlet_temperature[-1:])
    assert abs(outlet - from_temperature[0] / 1e3) > 1.0

    loaded = load_results(res.master)["NumPy"]
    np.testing.assert_allclose(loaded.node_enthalpy, r.node_enthalpy, rtol=1e-12)
    assert loaded.two_phase() == r.two_phase()


@pytest.mark.parametrize("backend", ["BICUBIC&HEOS", "HEOS"])
@pytest.mark.parametrize("fluid", ["Water", "CO2"])
def test_two_phase_viscosity_and_conductivity(fluid: str, backend: str) -> None:
    """Between those of saturated liquid and vapour, which CoolProp >= 8.1 does not give itself."""
    import CoolProp.CoolProp as CP  # noqa: N817 (the usual CoolProp alias)

    quality = np.array([0.01, 0.25, 0.5, 0.75, 0.99])
    pressure = np.full(quality.size, 40e5)
    state = make_properties(fluid, backend).state_from_enthalpy(
        pressure, CP.PropsSI("H", "P", pressure, "Q", quality, fluid)
    )
    (liquid_viscosity, vapour_viscosity), (liquid_conductivity, vapour_conductivity) = (
        CP.PropsSI(name, "P", 40e5, "Q", np.array([0.0, 1.0]), fluid) for name in ("V", "L")
    )
    np.testing.assert_allclose(
        1.0 / state.viscosity, (1.0 - quality) / liquid_viscosity + quality / vapour_viscosity, rtol=1e-3
    )
    np.testing.assert_allclose(
        state.conductivity, (1.0 - quality) * liquid_conductivity + quality * vapour_conductivity, rtol=1e-3
    )
    np.testing.assert_allclose(state.density, CP.PropsSI("D", "P", pressure, "Q", quality, fluid), rtol=1e-3)


def test_two_phase_limits() -> None:
    """Between the saturation enthalpies of CoolProp, from the triple to the critical pressure."""
    import CoolProp.CoolProp as CP  # noqa: N817 (the usual CoolProp alias)

    for fluid in ("Water", "CO2"):
        properties = make_properties(fluid)
        critical_pressure = CP.PropsSI("Pcrit", fluid)
        pressure = critical_pressure * np.array([0.1, 0.3, 0.7, 0.9, 0.99, 0.999])
        liquid, vapour = (CP.PropsSI("H", "P", pressure, "Q", quality, fluid) for quality in (0, 1))
        for enthalpy, expected in (
            (liquid - 200.0, False),
            (liquid + 200.0, True),
            (vapour - 200.0, True),
            (vapour + 200.0, False),
        ):
            assert (properties.two_phase(pressure, enthalpy) == expected).all()
        between = 0.5 * (liquid + vapour)
        assert not properties.two_phase(np.full(6, 1.001 * critical_pressure), between).any()
        assert not properties.two_phase(np.full(6, 0.5 * CP.PropsSI("ptriple", fluid)), between).any()

    # a blend for which CoolProp finds no saturation state at some temperatures near the critical point
    pressure = np.full(3, 30e5)
    liquid, vapour = (CP.PropsSI("H", "P", pressure, "Q", quality, "R410A") for quality in (0, 1))
    enthalpy = np.array([liquid[0] - 2e3, 0.5 * (liquid[1] + vapour[1]), vapour[2] + 2e3])
    assert make_properties("R410A").two_phase(pressure, enthalpy).tolist() == [False, True, False]


def test_results_file_without_enthalpy(tmp_path: Path) -> None:
    """A file of version 0.1.0 loads and plots; only the enthalpies in the table are empty."""
    import h5py

    from clg_sam import viz

    d = _small("coaxial")
    d["output"] = {"directory": str(tmp_path / "out"), "sections": {"auto": False}}
    res = run_case(load_case(d, base_dir=tmp_path), verbose=False)
    table = _read_table(export_results_table(res.primary, tmp_path / "new.csv", 1))
    with h5py.File(res.master, "r+") as h5file:
        del h5file["NumPy/fields/fluid_enthalpy_kJ_kg"]
    loaded = load_results(res.master)
    assert np.isnan(loaded["NumPy"].node_enthalpy).all() and loaded["NumPy"].two_phase() == (None, [])
    viz.full_report(loaded, tmp_path / "plots", write_data=False)
    for row, old_row in zip(
        table, _read_table(export_results_table(loaded["NumPy"], tmp_path / "old.csv", 1))
    ):
        for name, value in row.items():
            if "enthalpy" in name:
                assert old_row[name] == ""
            elif name != "period" and value:
                assert float(old_row[name]) == pytest.approx(float(value), rel=1e-6)


@pytest.mark.parametrize("flow", ["CXA", "CXC"])
def test_results_table_points_of_a_coaxial_well(flow: str) -> None:
    """Bottom hole at the far end; the middle of the horizontal part lies between two nodes."""
    well = CoaxialWell(np.array([[0, 0, 0], [0, 0, -1000], [500, 0, -1000]]), flow=flow)
    net = build_network(well)
    points = {name: position for name, _, position in _table_points(net)}
    annulus = "annulus-down" if flow == "CXA" else "annulus-up"
    assert points == pytest.approx({"bottom_hole": 1500.0, f"{annulus}_horizontal_middle": 1250.0})
    vertical = build_network(CoaxialWell(np.array([[0.0, 0, 0], [0, 0, -1000]]), flow=flow))
    assert [name for name, _, _ in _table_points(vertical)] == ["bottom_hole"]
    weights = _interpolation_weights(np.array([30.0, 20.0, 10.0]), 22.5)
    assert weights @ [3.0, 2.0, 1.0] == pytest.approx(2.25)


def test_cli_init_check_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "case.yaml"
    assert cli(["init", str(path), "--type", "coaxial"]) == 0
    assert cli(["init", str(path)]) == 1  # refuses to overwrite
    assert cli(["init", str(tmp_path / "case.toml")]) == 1  # templates are YAML
    assert cli(["check", str(path)]) == 0
    assert "input file is valid" in capsys.readouterr().out
    d = _small("coaxial")
    d["output"]["directory"] = "out"
    small = tmp_path / "small.json"
    small.write_text(json.dumps(d), encoding="utf-8")
    assert cli(["run", str(small), "-q"]) == 0
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == [
        "comparison.json",
        "data",
        "figures",
        "out.h5",
        "results_table.csv",
    ]
    d["output"] = {  # the master file and nothing else
        "directory": "out2",
        "times": ["6 hours"],
        "results_table": "none",
    }
    small.write_text(json.dumps(d), encoding="utf-8")
    assert cli(["run", str(small), "-q"]) == 0
    assert [path.name for path in (tmp_path / "out2").iterdir()] == ["out2.h5"]
    master, figure_dir = str(tmp_path / "out2" / "out2.h5"), tmp_path / "out2" / "figures"
    assert cli(["plot", master, "--key", "-q"]) == 0  # figures from the file, no re-run
    figs = sorted(path.name for path in figure_dir.iterdir())
    assert len(figs) == 5 and figs[0] == "01_wellhead.png" and "section" in figs[4]
    for arguments in ([], ["--all"]):  # every figure is the default; --all is still accepted
        shutil.rmtree(figure_dir)
        assert cli(["plot", master, "-q", *arguments]) == 0
        figs = sorted(path.stem.split("_", 1)[1] for path in figure_dir.iterdir())
        assert {"schematic", "heat_sources", "pumping", "cooled_radius"} <= set(figs)
        assert sum(name.startswith("section_") for name in figs) > 1
    with pytest.raises(SystemExit):
        cli(["plot", master, "--all", "--key"])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cli(["plot", "--help"])
    help_text = capsys.readouterr().out
    assert "--key" in help_text and "--all" not in help_text
    stored = read_results(tmp_path / "out2" / "out2.h5")["sections"]
    assert stored["attrs"] is not None and len(stored) > 1
    assert all(  # every section stored at the one requested time
        section["temperature_C"].shape[0] == 1 for name, section in stored.items() if name != "attrs"
    )
    bad = tmp_path / "bad.json"
    d["rock"]["oops"] = 1
    bad.write_text(json.dumps(d), encoding="utf-8")
    assert cli(["check", str(bad)]) == 1


def test_cli_benchmark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The reduced benchmark runs with both engines, on states the single-phase model covers."""
    monkeypatch.setenv("RAYON_NUM_THREADS", str(os.cpu_count() or 1))  # the command sets it if missing
    assert cli(["benchmark", "--quick", "--engines", "Rust,NumPy", "--outdir", str(tmp_path)]) == 0
    assert "Numerical agreement" in (tmp_path / "benchmark_report.md").read_text(encoding="utf-8")
    report = json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))
    assert list(report["cases"]) == ["uloop", "coaxial"]
    for case in report["cases"].values():
        assert list(case["runs"]) == ["Rust", "NumPy"]
        for run in case["runs"].values():
            assert run["unconverged_steps"] == run["two_phase_steps"] == 0
            assert run["energy"]["relative_residual"] < 1e-5
            assert run["energy"]["rock_heat_charge_J"] < 0 < run["energy"]["rock_heat_extract_J"]
        agreement = case["agreement"]
        assert agreement["coupled_Rust_vs_NumPy"]["outlet_temperature_max_abs_K"] < 1e-8
        assert agreement["Rust_vs_NumPy_engine"]["history_max_rel"] < 1e-10
        assert agreement["field_Rust_vs_NumPy_max_abs_K"] < 1e-8
    assert set(report["stress"]["variants"]) == {"screened", "dense"}
    for cases in ("u-loop", ","):  # an unknown name, an empty list
        with pytest.raises(SystemExit):
            cli(["benchmark", "--quick", "--cases", cases, "--outdir", str(tmp_path)])


def test_infeasible_operating_point_is_explained() -> None:
    from clg_sam.fluid_dynamics import OperatingPointError

    d = _small("coaxial")
    d["periods"] = [
        {
            "name": "too-fast",
            "duration_days": 0.25,
            "fluid": "Water",
            "mass_flow_kg_s": 120.0,
            "inlet_temperature_C": 20.0,
            "inlet_pressure_bar": 50.0,
        }
    ]
    with pytest.raises(OperatingPointError, match="not feasible"):
        run_case(load_case(d), verbose=False)


def test_configure_from_python_and_output_named_after_file(tmp_path: Path) -> None:
    path = write_template(tmp_path / "uloop_water.yaml", "u-loop")
    data = read_input(path)  # plain dict, same keys and units as the file
    data["periods"][2]["fluid"] = "Water"
    data["solver"]["friction_model"] = "colebrook"
    case = load_case(data, file=path)
    assert case.config.periods[2].fluid == "Water" and case.config.solver.friction_model == "colebrook"
    assert case.output.directory == tmp_path / "output" / "uloop_water"
    assert load_case(path).output.directory == tmp_path / "output" / "uloop_water"
    data["output"]["directory"] = "results/{name}"
    assert load_case(data, file=path).output.directory == tmp_path / "results" / case.name


def test_variable_time_steps_and_pulse_merging(tmp_path: Path) -> None:
    d = _small()
    d["simulation"].update(time_step_hours=0.5, time_step_growth=1.3, max_time_step_hours=4.0)
    d["rock_model"] = {"merge_pulses": True, "merge_ratio": 0.1}
    d["output"] = {"directory": str(tmp_path / "out")}
    case = load_case(d)
    steps = case.config.period_step_sizes()
    for period, step_sizes in zip(case.config.periods, steps):
        assert (
            step_sizes.sum() == pytest.approx(period.duration)
            and step_sizes[0] == 1800.0
            and step_sizes.max() <= 4 * 3600.0
        )
    res = run_case(case, verbose=False)
    r = res.primary
    np.testing.assert_allclose(
        r.time[np.array(r.period_end_steps()) - 1],
        np.cumsum([period.duration for period in case.config.periods]),
    )
    assert r.energy_balance()["relative_residual"] < 1e-5
    loaded = load_results(res.master)["NumPy"]
    points = r.network.rock_segments.midpoint[:3] + [0.5, 0.5, 0.0]
    np.testing.assert_array_equal(loaded.rock_temperature(points, 10), r.rock_temperature(points, 10))


def test_nrel_reference_on_a_clg_sam_case() -> None:
    """NREL SBT v1 (if available locally) runs on a translated CLG-SAM case."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
    from compare_with_nrel_sbt import DEFAULT_SBT, nrel_reference

    if not DEFAULT_SBT.is_file():
        pytest.skip("NREL SBT.py not available")
    from clg_sam import Simulator

    d = _small()
    d["periods"] = [
        dict(
            d["periods"][0],
            duration_days=2.0,
            fluid="Water",
            mass_flow_kg_s=15.0,
            inlet_temperature_C=40.0,
            inlet_pressure_bar=50.0,
        )
    ]
    r = Simulator(load_case(d).config).run()
    for version in (1, 2):
        reference = nrel_reference(r, times=np.arange(0, 49) * 3600.0, version=version)
        assert reference["time_s"].size == 48
        assert (
            abs(reference["outlet_temperature_C"][-1] - r.outlet_temperature[-1]) < 3.0
        )  # same physics up to SBT simplifications
    assert reference["outlet_pressure_bar"].size == 48  # v2 also computes the pressure


def test_operation_file_with_daily_cycles(tmp_path: Path) -> None:
    rows = [
        "# daily storage cycles: charge by day, produce by night",
        "name,duration_hours,fluid,mass_flow_kg_s,inlet_temperature_C,inlet_pressure_bar",
    ]
    for _ in range(3):
        rows += ["charge,12,Water,15,120,50", "produce,10,Water,15,30,50", "idle,2,Water,0,15,50"]
    (tmp_path / "operation.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    d = _small()
    d.pop("periods")
    d["operation_file"] = "operation.csv"
    d["output"] = {
        "directory": str(tmp_path / "out"),
        "figures": ["wellhead", "energy", "well_profiles", "profiles"],
        "sections": {"auto": False},
    }
    case = load_case(d, base_dir=tmp_path)
    assert len(case.config.periods) == 9 and case.config.periods[0].duration == 12 * 3600.0
    res = run_case(case, verbose=False)
    balance = res.primary.energy_balance()
    assert (
        balance["rock_heat_charge_J"] < 0 < balance["rock_heat_produce_J"]
    )  # summed over the cycles of each name
    d["periods"] = [
        {
            "duration_days": 1.0,
            "fluid": "Water",
            "mass_flow_kg_s": 1.0,
            "inlet_temperature_C": 20.0,
            "inlet_pressure_bar": 50.0,
        }
    ]
    with pytest.raises(InputError, match="not both"):
        load_case(d, base_dir=tmp_path)
    (tmp_path / "bad.csv").write_text(
        "duration_hours,fluid,mass_flow_kg_s,inlet_temperature_C\n1,Water,-2,20\n",
        encoding="utf-8",
    )
    d.pop("periods")
    d["operation_file"] = "bad.csv"
    with pytest.raises(InputError, match="operation_file row 1"):
        load_case(d, base_dir=tmp_path)


def test_unconverged_steps_warn() -> None:
    """A step that stops at the iteration limit is reported, not only flagged in the result."""
    d = _small()
    d.setdefault("solver", {})["max_iterations"] = 1  # convergence needs at least two iterations
    case = load_case(d)
    with pytest.warns(UserWarning, match="time steps did not converge"):
        result = Simulator(case.config).run()
    assert not result.converged.any()


def test_loading_without_the_stored_engine_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When the engine that wrote a result is missing, loading falls back to NumPy and says so."""
    import clg_sam.backends

    case = load_case(_small())
    master = write_outputs(Simulator(case.config).run(), tmp_path / "out", case=case)[0]
    real_get_backend = clg_sam.backends.get_backend
    calls: list[str] = []

    def stored_engine_missing(name: str) -> Any:
        calls.append(name)
        if len(calls) == 1:
            raise ImportError("engine not built")
        return real_get_backend(name)

    monkeypatch.setattr(clg_sam.backends, "get_backend", stored_engine_missing)
    with pytest.warns(UserWarning, match="engine is not available here"):
        loaded = load_results(master)
    assert "NumPy" in loaded


REPOSITORY = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".rs", ".toml", ".yaml", ".yml", ".html", ".csv", ".json", ".txt", ".cff"}


def test_package_ships_the_licence_notices() -> None:
    """The licences of CLG-SAM and of the Rust libraries in the engine are installed with it."""
    installed = {Path(str(path)).name: path for path in importlib.metadata.files("clg-sam") or []}
    assert {"LICENSE", "NOTICE", "THIRD_PARTY_LICENSES"} <= set(installed)
    notices = Path(str(installed["THIRD_PARTY_LICENSES"].locate())).read_text(encoding="utf-8")
    for library in ("faer", "rayon", "pyo3", "numpy", "libm"):
        assert f"\n{library} " in notices, library


def test_code_and_input_files_are_ascii() -> None:
    """Code, templates, examples, the viewer, the tests and the settings are plain ASCII.

    Figures and the viewer still show symbols such as the degree sign (matplotlib mathtext,
    HTML entities). The Markdown documentation is not checked.
    """
    files = [path for path in REPOSITORY.iterdir() if path.is_file() and path.suffix in TEXT_SUFFIXES]
    files.append(REPOSITORY / "justfile")
    for folder in ("src", "engines", "examples", "validation", "tests", ".github"):
        for parent, subfolders, names in os.walk(REPOSITORY / folder):
            subfolders[:] = [name for name in subfolders if name not in {"output", "target", "__pycache__"}]
            files += [Path(parent) / name for name in names if Path(name).suffix in TEXT_SUFFIXES]
    offending = [
        f"{path.relative_to(REPOSITORY)}:{number}"
        for path in files
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if not line.isascii()
    ]
    assert len(files) > 40, files  # the folders were found
    assert not offending, "non-ASCII characters at " + ", ".join(offending)
