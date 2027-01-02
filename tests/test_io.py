"""Input files: templates, validation messages, all formats, and an end-to-end run from a file."""

import importlib.metadata
import json
import os
import shutil
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from clg_sam import CoaxialWell, MultilateralULoop, Simulator
from clg_sam.cli import main as cli
from clg_sam.io import (
    InputError,
    load_case,
    load_results,
    read_input,
    read_results,
    template_path,
    write_outputs,
    write_template,
)
from clg_sam.io.case import parse_time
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
    ]
    d["output"] = {"directory": "out2", "times": ["6 hours"]}  # the master file and nothing else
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
