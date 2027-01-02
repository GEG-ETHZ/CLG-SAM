"""Wellbore fluid core: closures, network topology, conservation and limits."""

import dataclasses
import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from clg_sam import (
    CoaxialWell,
    ConstantProperties,
    KernelOptions,
    MultilateralULoop,
    OperatingPeriod,
    RockProperties,
    SimulationConfig,
    Simulator,
    WallLayer,
    WellSection,
    build_network,
    fan_lateral,
    minimum_curvature,
    vertical_trajectory,
)
from clg_sam.fluid_dynamics import (
    annulus_laminar_factor,
    friction_churchill,
    friction_colebrook,
    friction_haaland,
    nusselt_annulus,
    nusselt_pipe,
)
from clg_sam.geometry import FlowNetwork, refine_ends
from clg_sam.orchestrator import SimulationResult
from clg_sam.properties import FluidProperties


# ---------------------------------------------------------------- friction ---
def test_laminar_friction_is_64_over_re() -> None:
    reynolds = np.array([100.0, 500.0, 1500.0])
    for fn in (friction_churchill, friction_colebrook, friction_haaland):
        np.testing.assert_allclose(fn(reynolds, 1e-4), 64 / reynolds, rtol=2e-3)


@pytest.mark.parametrize("reynolds", [1e4, 1e5, 1e6, 1e7])
@pytest.mark.parametrize("relative_roughness", [1e-6, 1e-4, 1e-3, 1e-2])
def test_churchill_and_haaland_match_colebrook_in_turbulence(
    reynolds: float, relative_roughness: float
) -> None:
    colebrook_friction = float(friction_colebrook(np.array([reynolds]), relative_roughness)[0])
    # residual of the implicit Colebrook equation
    assert (
        abs(
            1 / math.sqrt(colebrook_friction)
            + 2 * math.log10(relative_roughness / 3.7 + 2.51 / (reynolds * math.sqrt(colebrook_friction)))
        )
        < 1e-9
    )
    assert (
        abs(float(friction_churchill(np.array([reynolds]), relative_roughness)[0]) / colebrook_friction - 1)
        < 0.03
    )
    assert (
        abs(float(friction_haaland(np.array([reynolds]), relative_roughness)[0]) / colebrook_friction - 1)
        < 0.03
    )


def test_annulus_laminar_values() -> None:
    # pipe (kappa = 0): f Re = 64; Shah & London (1978) kappa = 0.5: f Re = 95.25; plates: 96
    assert annulus_laminar_factor(np.array([0.0]))[0] == 1.0
    assert 64 * annulus_laminar_factor(np.array([0.5]))[0] == pytest.approx(95.25, rel=1e-3)
    assert annulus_laminar_factor(np.array([0.999]))[0] == pytest.approx(1.5, rel=1e-2)


def test_nusselt_regimes_continuous_and_monotone() -> None:
    reynolds = np.logspace(2, 6, 400)
    nusselt = nusselt_pipe(reynolds, np.full(reynolds.size, 5.0))
    assert nusselt[0] == pytest.approx(3.66)
    assert np.all(np.diff(nusselt) >= -1e-12)
    for wall in ("inner", "outer"):
        annulus_nusselt = nusselt_annulus(reynolds, np.full(reynolds.size, 5.0), 0.5, wall)
        assert np.all(np.diff(annulus_nusselt) >= -1e-12)


# ---------------------------------------------------------------- geometry ---
def test_minimum_curvature_quarter_circle() -> None:
    # build from vertical to horizontal over 90 deg with constant dogleg: radius R = MD / (pi/2)
    measured_depth = np.linspace(0, 1000 * math.pi / 2, 50)
    inclination = np.linspace(0, 90, 50)
    xyz = minimum_curvature(measured_depth, inclination, np.full(50, 90.0))
    assert xyz[-1, 0] == pytest.approx(1000.0, rel=1e-6)  # east
    assert xyz[-1, 2] == pytest.approx(-1000.0, rel=1e-6)  # down


def test_coaxial_network_topology() -> None:
    net = build_network(CoaxialWell(vertical_trajectory(1000.0, max_length=100.0)))
    assert net.n_cells == 20 and net.n_nodes == 21 and net.rock_segments.n_segments == 10
    # toe node shared, inlet/outlet at the surface
    assert net.node_xyz[net.inlet_node, 2] == 0 and net.node_xyz[net.outlet_node, 2] == 0
    assert net.cell_downstream_node[9] == net.cell_upstream_node[10] == 10
    assert net.pair_annulus_cell.size == net.pair_tube_cell.size == 10


def test_refine_ends_doubles_the_lengths_and_keeps_the_vertices() -> None:
    path = np.array([[0.0, 0, 0], [100.0, 0, 0], [200.0, 0, 0], [300.0, 0, 0]])
    lengths = np.diff(refine_ends(path, 2.0)[:, 0])
    np.testing.assert_allclose(lengths, [2, 4, 8, 16, 32, 38, 100, 38, 32, 16, 8, 4, 2])
    np.testing.assert_allclose(np.diff(refine_ends(path, 2.0, start=False)[:, 0])[:3], [100, 100, 38])
    np.testing.assert_array_equal(refine_ends(path, 100.0), path)
    # a short path, and vertices closer together than the first length, leave no tiny pieces
    np.testing.assert_allclose(np.diff(refine_ends(path[:2] / 10, 2.0)[:, 0]), [2, 3, 3, 2])
    uneven = np.array([[0.0, 0, 0], [3.5, 0, 0], [4.5, 0, 0], [40.0, 30.0, 0]])
    refined = refine_ends(uneven, 2.0)
    assert all((refined == vertex).all(axis=1).any() for vertex in uneven)
    assert np.sort(np.linalg.norm(np.diff(refined, axis=0), axis=1))[1] >= 2.0
    # the lengths grow from a short leg near the end, not only with the distance from the end
    short_leg = np.array([[0.0, 0, 0], [10.0, 0, 0], [13.0, 0, 0], [113.0, 0, 0]])
    for path, direction in ((short_leg, 1), (short_leg[::-1], -1)):
        lengths = np.abs(np.diff(refine_ends(path, 2.0)[:, 0]))[::direction]
        np.testing.assert_allclose(lengths[:6], [2, 4, 4, 3, 6, 12])
        assert np.max(np.maximum(lengths[1:] / lengths[:-1], lengths[:-1] / lengths[1:])) <= 3.0


@pytest.mark.parametrize("lateral_radius", [0.1, 0.4])
def test_uloop_elements_are_short_at_the_junctions(lateral_radius: float) -> None:
    injector = vertical_trajectory(1000.0)
    producer = vertical_trajectory(1000.0, x=800.0)
    laterals = [fan_lateral(injector[-1], producer[-1], offset, n_segments=8) for offset in (-60.0, 60.0)]
    well = MultilateralULoop(injector, producer, laterals, lateral_section=WellSection(lateral_radius, []))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no element shorter than 10 radii
        net = build_network(well)
    lengths = [net.cell_length[branch.cells] for branch in net.branches]
    first = max(2.0, 10 * lateral_radius)
    for lateral in lengths[1:-1]:
        assert lateral[0] == pytest.approx(first) and lateral[-1] == pytest.approx(first)
    assert lengths[0][-1] == lengths[-1][0] == pytest.approx(2.0)  # both toes
    assert lengths[0][0] == lengths[-1][-1] == pytest.approx(100.0)  # not at the surface
    uniform = build_network(dataclasses.replace(well, junction_segment_length=100.0))
    assert uniform.cell_length.min() > 50.0
    assert {tuple(xyz) for xyz in uniform.node_xyz} <= {tuple(xyz) for xyz in net.node_xyz}


def test_uloop_rejects_disconnected_laterals() -> None:
    injector = vertical_trajectory(1000.0)
    producer = vertical_trajectory(1000.0, x=500.0)
    disconnected_lateral = fan_lateral(injector[-1] + [0, 0, 10.0], producer[-1], 10.0)
    with pytest.raises(ValueError):
        build_network(MultilateralULoop(injector, producer, [disconnected_lateral]))


# ---------------------------------------------------------------- physics ----
def _water() -> ConstantProperties:
    return ConstantProperties(density=1000.0, heat_capacity=4200.0, viscosity=6e-4, conductivity=0.65)


def _sim(
    well: CoaxialWell | MultilateralULoop | FlowNetwork,
    periods: Sequence[OperatingPeriod],
    time_step: float = 3600.0,
    **kw: Any,
) -> SimulationResult:
    cfg = SimulationConfig(
        well=well,
        rock=RockProperties(),
        periods=periods,
        time_step=time_step,
        backend="NumPy",
        kernel=KernelOptions(),
        **kw,
    )
    return Simulator(cfg).run()


def test_static_column_stays_on_geotherm_and_hydrostatic() -> None:
    """No flow and no driving force: the fluid must stay in equilibrium with the geotherm.

    A stagnant cell is a well-mixed volume represented by its outlet node, so
    in equilibrium that node carries the geotherm at the cell midpoint.
    """
    well = CoaxialWell(vertical_trajectory(1500.0, max_length=150.0))
    rock = RockProperties()
    initial_node_temperature = rock.initial_temperature(build_network(well).node_xyz[:, 2])
    r = _sim(well, [OperatingPeriod("rest", 2 * 86400, _water(), 0.0, rock.surface_temperature, 50e5)])
    net = r.network
    mid_cell_temperature = rock.initial_temperature(net.cell_mid_z)
    # after the first steps the column relaxes onto the cell-average geotherm with negligible heat flow
    assert (
        np.max(np.abs(r.node_temperature[-1][net.cell_downstream_node] - mid_cell_temperature)) < 0.03
    )  # residual: slow diffusive recovery of the rock
    assert np.max(np.abs(r.rock_heat_flow[-1])) < 0.02 * np.max(np.abs(r.rock_heat_flow[0]) + 1.0)
    assert np.allclose(r.node_temperature[0][net.inlet_node], initial_node_temperature[net.inlet_node])
    node_pressure = r.node_pressure[-1]
    toe_node = r.network.cell_downstream_node[r.network.branches[0].cells[-1]]
    assert node_pressure[toe_node] - node_pressure[0] == pytest.approx(1000.0 * 9.80665 * 1500.0, rel=1e-6)


def test_uloop_producer_section() -> None:
    """producer_section gives the producer its own build-up.

    Without it the producer uses vertical_section.
    """
    injector = vertical_trajectory(2000.0, max_length=200.0)
    producer = vertical_trajectory(2000.0, x=700.0, max_length=200.0)
    lateral = np.array([injector[-1], producer[-1]])
    cased = WellSection(0.1, [WallLayer(0.01, 45.0, "casing")])
    insulated = WellSection(0.1, [WallLayer(0.01, 45.0, "tubing"), WallLayer(0.02, 0.02, "insulation")])

    def well(section: WellSection | None = None) -> MultilateralULoop:
        return MultilateralULoop(
            injector, producer, [lateral], vertical_section=cased, producer_section=section
        )

    np.testing.assert_array_equal(
        build_network(well()).cell_wall_resistance_outer,
        build_network(well(cased)).cell_wall_resistance_outer,
    )
    net = build_network(well(insulated))
    wall_resistance = net.cell_wall_resistance_outer
    assert np.all(
        wall_resistance[net.branches[-1].cells] > 10 * wall_resistance[net.branches[0].cells]
    )  # only the producer is insulated
    # producer_section_depths limits it to an interval: here the upper 1000 m (cells of 100 m)
    top = build_network(
        MultilateralULoop(
            injector,
            producer,
            [lateral],
            vertical_section=cased,
            producer_section=insulated,
            producer_section_depths=(0.0, 1000.0),
        )
    )
    producer_cells = top.branches[-1].cells
    mid_depth = -0.5 * (
        top.node_xyz[top.cell_upstream_node[producer_cells], 2]
        + top.node_xyz[top.cell_downstream_node[producer_cells], 2]
    )
    top_wall_resistance = top.cell_wall_resistance_outer
    np.testing.assert_allclose(
        top_wall_resistance[producer_cells[mid_depth < 1000]], wall_resistance[net.branches[-1].cells][0]
    )
    np.testing.assert_allclose(
        top_wall_resistance[producer_cells[mid_depth > 1000]], wall_resistance[net.branches[0].cells][0]
    )
    assert (mid_depth < 1000).sum() == 10
    # insulation reduces the heat exchanged through the producer wall, in either direction
    period = [OperatingPeriod("produce", 5 * 86400, _water(), 20.0, 30.0, 50e5)]
    base_run, insulated_run = _sim(well(), period), _sim(well(insulated), period)
    producer_elements = net.cell_rock_element[net.branches[-1].cells]
    assert (
        np.abs(insulated_run.rock_heat_flux[-1, producer_elements]).sum()
        < 0.5 * np.abs(base_run.rock_heat_flux[-1, producer_elements]).sum()
    )
    # fluid that arrives hotter than the shallow rock (low flow, long lateral) is produced hotter
    long_lateral = np.array([injector[-1], injector[-1] + [3000.0, 0, 0]])
    far_producer = vertical_trajectory(2000.0, x=3000.0, max_length=200.0)
    slow_periods = [OperatingPeriod("produce", 5 * 86400, _water(), 3.0, 30.0, 50e5)]

    def far(section: WellSection | None = None) -> MultilateralULoop:
        return MultilateralULoop(
            injector, far_producer, [long_lateral], vertical_section=cased, producer_section=section
        )

    assert (
        _sim(far(insulated), slow_periods).outlet_temperature[-1]
        > _sim(far(), slow_periods).outlet_temperature[-1] + 0.5
    )


def test_energy_is_conserved_for_coaxial_and_uloop() -> None:
    periods = [
        OperatingPeriod("charge", 86400, _water(), 15.0, 90.0, 100e5),
        OperatingPeriod("soak", 43200, _water(), 0.0, 15.0, 100e5),
        OperatingPeriod("produce", 86400, _water(), 15.0, 20.0, 100e5),
    ]
    injector = vertical_trajectory(1500.0, max_length=150.0)
    producer = vertical_trajectory(1500.0, x=800.0, max_length=150.0)
    laterals = [fan_lateral(injector[-1], producer[-1], offset, n_segments=8) for offset in (-40.0, 40.0)]
    for well in (
        CoaxialWell(vertical_trajectory(1500.0, max_length=150.0)),
        MultilateralULoop(injector, producer, laterals, lateral_section=WellSection(0.1, [])),
    ):
        r = _sim(well, periods)
        assert r.converged.all()
        assert r.energy_balance()["relative_residual"] < 1e-5
        # charging stores heat in the rock (negative extraction), production recovers some
        balance = r.energy_balance()
        assert balance["rock_heat_charge_J"] < 0 < balance["rock_heat_produce_J"]


def test_parallel_laterals_balance_outlet_pressures() -> None:
    injector = vertical_trajectory(1500.0, max_length=150.0)
    producer = vertical_trajectory(1500.0, x=800.0, max_length=150.0)
    laterals = [
        fan_lateral(injector[-1], producer[-1], offset, n_segments=8) for offset in (-60.0, 0.0, 60.0)
    ]
    well = MultilateralULoop(
        injector, producer, laterals, lateral_section=WellSection(0.1, []), lateral_allocation=[0.6, 0.3, 0.1]
    )
    r = _sim(well, [OperatingPeriod("produce", 6 * 3600, _water(), 20.0, 20.0, 100e5)])
    net = r.network
    node_pressure = r.node_pressure[-1]
    _, ends, _ = net.mixing[0]
    spread = np.ptp(node_pressure[ends]) / np.mean(node_pressure[0] - node_pressure[ends])
    assert spread < 1e-3
    lateral_fractions = r.branch_fractions[-1][1:4]
    assert lateral_fractions.sum() == pytest.approx(1.0)
    assert lateral_fractions[0] == pytest.approx(lateral_fractions[2], rel=1e-3)  # symmetric outer laterals


def test_rock_near_a_junction_stays_between_injection_and_undisturbed_temperature() -> None:
    """Uniform elements overdraw the rock shared by the wells at a junction; short ones do not."""
    injector = vertical_trajectory(2000.0)
    producer = vertical_trajectory(2000.0, x=800.0)
    laterals = [
        fan_lateral(injector[-1], producer[-1], offset, n_segments=8) for offset in (-90.0, -30.0, 30.0, 90.0)
    ]
    well = MultilateralULoop(injector, producer, laterals, lateral_section=WellSection(0.1, []))
    produce = [OperatingPeriod("produce", 180 * 86400, _water(), 20.0, 30.0, 100e5)]
    angle = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = injector[-1] + np.column_stack([np.cos(angle), np.sin(angle), np.zeros(24)])  # 1 m around the toe

    def coldest(junction_segment_length: float) -> float:
        loop = dataclasses.replace(well, junction_segment_length=junction_segment_length)
        return float(_sim(loop, produce, time_step=5 * 86400.0).rock_temperature(ring).min())

    assert coldest(100.0) < 20.0  # below the injection temperature
    assert 30.0 < coldest(2.0) < 85.0


def test_steady_state_vertical_pipe_approaches_line_source_ramey() -> None:
    """Long-time injection in a vertical U-loop leg vs an exact ODE for constant wall resistance.

    With q = (T_rock - T_f)/R_total and R_total = R_film + f(t)/(2 pi k), the
    fluid temperature obeys mdot cp dT/ds = (T0(s) - T)/R_total (Ramey 1962).
    Here we only check the sign and order of magnitude of the heating, which
    guards against sign errors in the rock coupling.
    """
    injector = vertical_trajectory(2000.0, max_length=100.0)
    producer = vertical_trajectory(2000.0, x=10.0, max_length=100.0)
    lateral = np.array([injector[-1], producer[-1]])
    well = MultilateralULoop(injector, producer, [lateral], vertical_section=WellSection(0.1, []))
    r = _sim(well, [OperatingPeriod("produce", 3 * 86400, _water(), 10.0, 20.0, 100e5)])
    assert r.outlet_temperature[-1] > 20.0 + 5.0
    assert r.rock_heat_flow[-1] > 0


@pytest.mark.parametrize("fluid", ["Water", "CO2"])
def test_coolprop_ph_state_consistent(fluid: str) -> None:
    props = FluidProperties(fluid)
    pressure = np.array([100e5, 150e5])
    temperature = np.array([40.0, 120.0])
    enthalpy = props.enthalpy(pressure, temperature)
    state = props.state_from_enthalpy(pressure, enthalpy)
    np.testing.assert_allclose(state.temperature, temperature, atol=0.02)
    assert np.all(state.density > 0) and np.all(state.heat_capacity > 0) and np.all(state.viscosity > 0)


def test_sco2_storage_cycle_with_real_properties_converges() -> None:
    well = CoaxialWell(vertical_trajectory(2500.0, max_length=125.0))
    r = _sim(
        well,
        [
            OperatingPeriod("charge", 43200, "CO2", 15.0, 150.0, 120e5),
            OperatingPeriod("extract", 43200, "CO2", 15.0, 35.0, 100e5),
        ],
        time_step=1800.0,
    )
    assert r.converged.all()
    extracting = r.period == 1
    assert np.all(r.outlet_temperature[extracting] > 35.0)
    balance = r.energy_balance()
    assert balance["relative_residual"] < 1e-3


def test_one_working_fluid_per_run() -> None:
    well = CoaxialWell(vertical_trajectory(1500.0, max_length=150.0))
    mixed = [
        OperatingPeriod("charge", 3600, "Water", 15.0, 90.0, 120e5),
        OperatingPeriod("extract", 3600, "CO2", 15.0, 35.0, 100e5),
    ]
    with pytest.raises(ValueError, match="same working fluid"):
        _sim(well, mixed)
    cfg = SimulationConfig(
        well=well,
        rock=RockProperties(),
        periods=[],
        time_step=3600.0,
        backend="NumPy",
        kernel=KernelOptions(),
    )
    sim = Simulator(cfg, horizon_days=1.0)
    sim.advance(mixed[0])
    with pytest.raises(ValueError, match="one working fluid per run"):
        sim.advance(mixed[1])


# ---------------------------------------------------- wall heat storage ---
def _case_with_layers(
    kind: str,
    density_heat_capacity: tuple[float, float] | None,
    period_days: tuple[float, ...] = (1.0, 0.25, 1.0),
    fluid: str | None = None,
) -> SimulationConfig:
    from clg_sam.io import load_case, read_input, template_path

    d = read_input(template_path(kind))
    for period, period_duration in zip(d["periods"], period_days):
        period["duration_days"] = period_duration
        if fluid:
            period["fluid"] = fluid
    well_input = d["well"]
    layers = (
        [
            layer
            for s in ("vertical_section", "lateral_section")
            for layer in well_input.get(s, {}).get("layers", [])
        ]
        + well_input.get("tube_layers", [])
        + well_input.get("outer_layers", [])
    )
    for layer in layers:
        layer.pop("density_kg_m3", None), layer.pop("heat_capacity_J_kgK", None)
        if density_heat_capacity is not None:
            layer["density_kg_m3"], layer["heat_capacity_J_kgK"] = density_heat_capacity
    return load_case(d).config


@pytest.mark.parametrize("kind", ["u-loop", "coaxial"])
def test_wall_storage_energy_balance_and_limits(kind: str) -> None:
    """Layer heat storage conserves energy; a vanishing capacity reproduces the steady layers."""
    steady = Simulator(_case_with_layers(kind, None)).run()
    tiny = Simulator(_case_with_layers(kind, (1e-9, 1.0))).run()
    full = Simulator(_case_with_layers(kind, (4000.0, 800.0))).run()
    np.testing.assert_allclose(tiny.outlet_temperature, steady.outlet_temperature, atol=1e-6)
    assert full.energy_balance()["relative_residual"] < 1e-4
    soak = full.period == 1
    assert (
        np.max(np.abs(full.outlet_temperature[soak] - steady.outlet_temperature[soak])) > 0.1
    )  # storage matters while shut in


@pytest.mark.parametrize("kind", ["u-loop", "coaxial"])
def test_rust_wellbore_solve_matches_numpy(kind: str) -> None:
    """The Rust wellbore solver reproduces the NumPy solver."""
    import dataclasses

    cfg = _case_with_layers(kind, (4000.0, 800.0), period_days=(0.5, 0.1, 0.5))
    results = {
        engine: Simulator(dataclasses.replace(cfg, backend=engine)).run() for engine in ("NumPy", "Rust")
    }
    np.testing.assert_allclose(
        results["Rust"].outlet_temperature, results["NumPy"].outlet_temperature, atol=1e-9
    )
    np.testing.assert_allclose(
        results["Rust"].rock_heat_flux, results["NumPy"].rock_heat_flux, rtol=1e-8, atol=1e-8
    )


# ------------------------------------------------ supercritical heat transfer ---
def test_jackson_exponent_and_pseudo_critical_temperature() -> None:
    from clg_sam.fluid_dynamics import jackson_exponent

    pseudo_critical_temperature = 45.0
    np.testing.assert_allclose(
        jackson_exponent(np.array([30.0, 120.0]), np.array([35.0, 140.0]), pseudo_critical_temperature), 0.4
    )  # away
    straddle = jackson_exponent(np.array([40.0]), np.array([60.0]), pseudo_critical_temperature)[0]
    assert straddle == pytest.approx(
        0.4 + 0.2 * ((60.0 + 273.15) / (pseudo_critical_temperature + 273.15) - 1)
    )
    assert jackson_exponent(np.array([40.0]), np.array([60.0]), np.nan)[0] == 0.4  # subcritical
    co2_pseudo_critical_temperature = FluidProperties("CO2").pseudo_critical_temperature(
        np.array([80e5, 100e5, 50e5])
    )
    assert co2_pseudo_critical_temperature[0] == pytest.approx(
        34.6, abs=0.6
    ) and co2_pseudo_critical_temperature[1] == pytest.approx(45.0, abs=0.8)  # NIST: 34.6, 45.0
    assert np.isnan(co2_pseudo_critical_temperature[2])


def test_jackson_model_runs_on_sco2_cycle() -> None:
    import dataclasses

    cfg = _case_with_layers("u-loop", None, period_days=(0.5, 0.1, 0.5), fluid="CO2")
    base_run = Simulator(cfg).run()
    jackson_run = Simulator(
        dataclasses.replace(cfg, solver=dataclasses.replace(cfg.solver, heat_transfer_model="jackson"))
    ).run()
    assert jackson_run.converged.all() and jackson_run.energy_balance()["relative_residual"] < 1e-5
    assert (
        0 < np.max(np.abs(jackson_run.outlet_temperature - base_run.outlet_temperature)) < 2.0
    )  # different film, same rock-limited outcome


def test_jackson_correction_leaves_laminar_flow_unchanged() -> None:
    """Jackson's property factor corrects turbulent forced convection only.

    In laminar flow it equals Gnielinski.
    """
    import dataclasses

    cfg = _case_with_layers("coaxial", None, fluid="CO2")
    cfg = dataclasses.replace(cfg, periods=[OperatingPeriod("laminar", 43200, "CO2", 0.005, 120.0, 150e5)])
    base_run = Simulator(cfg).run()
    jackson_run = Simulator(
        dataclasses.replace(cfg, solver=dataclasses.replace(cfg.solver, heat_transfer_model="jackson"))
    ).run()
    assert (
        np.max(np.abs(base_run.outlet_temperature - base_run.inlet_temperature)) > 1.0
    )  # the fluid exchanges heat
    np.testing.assert_allclose(jackson_run.outlet_temperature, base_run.outlet_temperature, atol=1e-9)


# ---------------------------------------------------- step by step, travel time ---
def test_step_by_step_equals_run_and_travel_time() -> None:
    import dataclasses

    cfg = _case_with_layers("coaxial", None, period_days=(0.5, 0.1, 0.5))
    cfg = dataclasses.replace(
        cfg, periods=[dataclasses.replace(period, fluid="Water") for period in cfg.periods]
    )
    full = Simulator(cfg).run()
    sim = Simulator(dataclasses.replace(cfg, periods=[]), horizon_days=0.3)  # horizon too short: tables grow
    for period in cfg.periods:
        sim.advance(period)
        assert sim.result().time[-1] == pytest.approx(sim.time)
        assert sim.state is not None
        np.testing.assert_array_equal(sim.result().node_enthalpy[-1], sim.state.enthalpy)
    step = sim.result()
    np.testing.assert_allclose(step.outlet_temperature, full.outlet_temperature, atol=1e-6)
    assert step.period_names == full.period_names
    # coaxial: one flow path, travel time = fluid mass / mass flow
    flowing = full.mass_flow > 0
    assert full.travel_time is not None and full.travel_time_min is not None
    np.testing.assert_allclose(full.travel_time[flowing], full.travel_time_min[flowing])
    net = full.network
    fluid_volume = float(np.sum(net.cell_area * net.cell_length))
    assert full.travel_time[flowing][-1] == pytest.approx(
        fluid_volume * 1000.0 / full.mass_flow[flowing][-1], rel=0.1
    )
    assert np.isnan(full.travel_time[~flowing]).all()
