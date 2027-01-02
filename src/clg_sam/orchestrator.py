"""User-facing controller: configuration, backend routing and the time loop.

Typical use::

    from clg_sam import (SimulationConfig, OperatingPeriod, Simulator,
                                RockProperties, CoaxialWell, vertical_trajectory)

    cfg = SimulationConfig(
        well=CoaxialWell(vertical_trajectory(3000.0)),
        rock=RockProperties(),
        periods=[OperatingPeriod("charge", 3 * 86400, "Water", 15.0, 150.0, 120e5),
                OperatingPeriod("extract", 3 * 86400, "Water", 20.0, 35.0, 120e5)],
        time_step=1800.0,
        backend="Rust",            # BackendEngine = 'Rust' | 'NumPy'
    )
    result = Simulator(cfg).run()

Step by step (e.g. operation decided day by day from market prices)::

    sim = Simulator(cfg)                      # cfg.periods may be empty
    for day in range(365):
        op = OperatingPeriod(f"day {day}", 86400.0, "Water", flow(day), 40.0, 30e5)
        sim.advance(op)                       # simulate one more period, keeping all history
        if sim.result().outlet_temperature[-1] < 50.0: ...  # look at the state, decide the next period
    result = sim.result()

Each time step: (1) the backend evaluates the SBT history convolution once;
(2) the wellbore solver iterates hydraulics, CoolProp properties, the
lateral flow split and the implicit energy/rock system to convergence;
(3) the converged heat extraction is appended to the rock history.
The rock history persists across periods, so heat stored in one period is
recovered in the next.
"""

from __future__ import annotations

import enum
import math
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .backends import KernelOptions, get_backend
from .fluid_dynamics import NetworkState, SolverOptions, WellboreFluidSolver
from .geometry import CoaxialWell, FlowNetwork, MultilateralULoop, build_network
from .properties import ConstantProperties, FluidProperties, make_properties
from .rock_sbt import RockProperties, SBTRockModel


class BackendEngine(str, enum.Enum):
    """Structural toggle selecting the SBT computational backend."""

    RUST = "Rust"
    NUMPY = "NumPy"


@dataclass
class OperatingPeriod:
    """Constant operating conditions over ``duration`` seconds.

    ``mass_flow = 0`` is a shut-in (the static fluid column keeps exchanging
    heat with the rock). ``inlet_pressure`` is the wellhead injection pressure.
    """

    name: str
    duration: float  # [s]
    fluid: str | FluidProperties | ConstantProperties
    mass_flow: float  # [kg/s]
    inlet_temperature: float  # [degC]
    inlet_pressure: float  # [Pa]


@dataclass
class SimulationConfig:
    """Everything one run needs: well, rock, operating periods, time stepping and solver options."""

    well: CoaxialWell | MultilateralULoop | FlowNetwork
    rock: RockProperties
    periods: Sequence[OperatingPeriod]
    time_step: float = 3600.0  # (first) time step of every period [s]
    backend: BackendEngine | str = BackendEngine.RUST
    kernel: KernelOptions = field(default_factory=KernelOptions)
    solver: SolverOptions = field(default_factory=SolverOptions)
    property_backend: str = "BICUBIC&HEOS"
    time_step_growth: float = (
        1.0  # each step is this factor longer than the previous one (restarts every period)
    )
    max_time_step: float | None = None  # longest time step [s] when time_step_growth > 1

    @property
    def backend_name(self) -> str:
        """Name of the SBT backend (``"Rust"`` or ``"NumPy"``)."""
        return self.backend.value if isinstance(self.backend, BackendEngine) else str(self.backend)

    def steps_for(self, duration: float) -> np.ndarray:
        """Time-step lengths [s] of one period of ``duration`` [s].

        Uniform (``time_step_growth = 1``): ``round(duration / time_step)`` steps of ``time_step``.
        Variable: steps start at ``time_step`` at the start of every period and grow by
        ``time_step_growth`` up to ``max_time_step``; the last step is shortened (or merged into the
        previous one) to end on the period end.
        """
        if self.time_step_growth == 1.0:
            return np.full(max(1, round(duration / self.time_step)), self.time_step)
        longest_step = self.max_time_step or math.inf
        steps, step, total = [], self.time_step, 0.0
        while total < duration * (1 - 1e-12):
            steps.append(min(step, longest_step, duration - total))
            total += steps[-1]
            step *= self.time_step_growth
        if len(steps) > 1 and steps[-1] < 0.5 * steps[-2]:
            last = steps.pop()
            steps[-1] += last
        return np.array(steps)

    def period_step_sizes(self) -> list[np.ndarray]:
        """Time-step lengths [s] of every period (see :meth:`steps_for`)."""
        return [self.steps_for(period.duration) for period in self.periods]

    def step_sizes(self) -> np.ndarray:
        """Time-step lengths [s] of all periods, in order."""
        return np.concatenate(self.period_step_sizes())

    def steps_per_period(self) -> list[int]:
        """Number of time steps in each period."""
        return [steps.size for steps in self.period_step_sizes()]


@dataclass
class Timings:
    """Wall-clock times [s] of the parts of a run, and the number of property evaluations."""

    wall: float = 0.0
    setup: float = 0.0
    engine_build: float = 0.0
    engine_history: float = 0.0
    engine_field: float = 0.0
    properties: float = 0.0
    linear_solve: float = 0.0
    property_evaluations: int = 0

    @property
    def engine_total(self) -> float:
        """Total time spent in the SBT backend [s]."""
        return self.engine_build + self.engine_history + self.engine_field


@dataclass
class SimulationResult:
    """Time series and fields of a run: one row per time step."""

    config: SimulationConfig
    network: FlowNetwork
    rock_model: SBTRockModel
    time: np.ndarray  # end of each step [s]
    period: np.ndarray  # period index per step
    mass_flow: np.ndarray
    inlet_temperature: np.ndarray  # wellhead inlet temperature [degC]
    inlet_pressure: np.ndarray  # wellhead inlet pressure [Pa]
    outlet_temperature: np.ndarray  # wellhead outlet temperature [degC]
    outlet_pressure: np.ndarray  # wellhead outlet pressure [Pa]
    rock_heat_flow: np.ndarray  # heat from rock into the fluid [W] (negative while charging)
    fluid_heat_flow: np.ndarray  # mass flow (h_out - h_in) [W]
    fluid_storage_heat_flow: np.ndarray  # rate of change of fluid energy stored in the wells [W]
    iterations: np.ndarray
    converged: np.ndarray
    node_temperature: np.ndarray  # [steps, nodes] fluid temperature [degC]
    node_pressure: np.ndarray  # [steps, nodes] fluid pressure [Pa]
    node_enthalpy: np.ndarray  # [steps, nodes] fluid enthalpy [J/kg] (NaN: from a file of version 0.1.0)
    rock_heat_flux: np.ndarray  # [steps, rock elements] heat from the rock face [W/m]
    rock_wall_temperature: np.ndarray  # [steps, rock elements] borehole-wall (rock-face) temperature [degC]
    branch_fractions: np.ndarray  # [steps, branches]
    timings: Timings
    period_names: list[str]
    # fluid travel time from the injector wellhead to the producer wellhead [s] (NaN while shut in):
    # mean over the flow (fluid mass in the loop / mass flow), fastest and slowest flow path
    travel_time: np.ndarray | None = None
    travel_time_min: np.ndarray | None = None
    travel_time_max: np.ndarray | None = None

    @property
    def backend(self) -> str:
        """Name of the SBT backend that produced the result."""
        return self.config.backend_name

    @property
    def step_length(self) -> np.ndarray:
        """Length of every time step [s]."""
        return np.diff(self.time, prepend=0.0)

    def energy_balance(self) -> dict[str, float]:
        """Energy [J] from the rock, into the fluid and stored in the wells, and the relative residual.

        Also holds the rock energy per period name (``rock_heat_<name>_J``).
        """
        step_length = self.step_length
        rock_heat = float(np.sum(self.rock_heat_flow * step_length))
        fluid_heat = float(np.sum(self.fluid_heat_flow * step_length))
        fluid_storage_heat = float(np.sum(self.fluid_storage_heat_flow * step_length))
        scale = float(np.sum(np.abs(self.rock_heat_flow) * step_length)) or 1.0
        out = {
            "rock_heat_J": rock_heat,
            "fluid_heat_J": fluid_heat,
            "fluid_storage_heat_J": fluid_storage_heat,
            "relative_residual": abs(rock_heat - fluid_heat - fluid_storage_heat) / scale,
        }
        for period_index, name in enumerate(self.period_names):  # periods with the same name are summed
            in_period = self.period == period_index
            out[f"rock_heat_{name}_J"] = out.get(f"rock_heat_{name}_J", 0.0) + float(
                np.sum(self.rock_heat_flow[in_period] * step_length[in_period])
            )
        return out

    def two_phase(self) -> tuple[int | None, list[str]]:
        """Number of time steps with liquid and vapour together in the wells, and the branches where.

        The model is single-phase: friction and heat transfer are not reliable there. The step count
        is None if the enthalpy is not known (file of version 0.1.0).
        """
        if np.isnan(self.node_enthalpy).all():
            return None, []
        net = self.network
        properties = make_properties(self.config.periods[0].fluid, self.config.property_backend)
        two_phase = properties.two_phase(self.node_pressure, self.node_enthalpy)
        two_phase[self.mass_flow <= 0, net.inlet_node] = False  # shut in: the inlet values are not a fluid's
        nodes: np.ndarray = np.any(two_phase, axis=0)
        cells = nodes[net.cell_upstream_node] | nodes[net.cell_downstream_node]
        names = [net.branches[i].name for i in np.unique(net.cell_branch[cells])]
        return int(two_phase.any(axis=1).sum()), names

    def rock_temperature(self, points: np.ndarray, step: int | None = None) -> np.ndarray:
        """Rock temperature [degC] at ``points`` after ``step`` completed steps (default: end)."""
        return self.rock_model.temperature_field(points, n_steps=step)

    def period_end_steps(self) -> list[int]:
        """Number of completed steps at the end of each period."""
        return [int(np.max(np.where(self.period == i)[0])) + 1 for i in range(len(self.period_names))]


def fluid_key(fluid: str | FluidProperties | ConstantProperties) -> str:
    """Identity of a working fluid: its CoolProp name, or its constant properties."""
    return fluid if isinstance(fluid, str) else repr(fluid)


class Simulator:
    """Couples the wellbore fluid solver with the SBT rock model through the chosen backend.

    :meth:`run` simulates every period of the configuration. For operation decided while the run
    goes (e.g. from market prices), call :meth:`advance` with one period at a time and read the
    state so far with :meth:`result`; the rock, the wells and the fluid keep their full history.
    ``horizon_days`` sizes the rock-response table when the periods are not known in advance
    (it grows automatically if the run goes further).
    """

    _SERIES = (
        "time",
        "mass_flow",
        "inlet_temperature",
        "inlet_pressure",
        "outlet_temperature",
        "outlet_pressure",
        "rock_heat_flow",
        "fluid_heat_flow",
        "fluid_storage_heat_flow",
        "iterations",
        "travel_time",
        "travel_time_min",
        "travel_time_max",
    )

    def __init__(self, config: SimulationConfig, horizon_days: float | None = None):
        """Build the flow network, the backend, the rock model and the wellbore solver.

        Args:
            config: Run configuration.
            horizon_days: Length of the rock-response table [days] when the periods are not
                known in advance; by default the total duration of ``config.periods``.

        Raises:
            ValueError: If the periods use more than one working fluid.
        """
        setup_start = time.perf_counter()
        fluids = {fluid_key(period.fluid) for period in config.periods}
        if len(fluids) > 1:
            raise ValueError(
                f"all periods must use the same working fluid (one fluid per run), got {sorted(fluids)}"
            )
        self.cfg = config
        self.network = build_network(config.well)
        self.backend = get_backend(config.backend_name)
        planned = config.period_step_sizes()
        steps = np.concatenate(planned) if planned else np.array([config.time_step])
        horizon = (
            horizon_days * 86400.0 if horizon_days else (float(steps.sum()) if planned else 365 * 86400.0)
        )
        self.rock = SBTRockModel(
            self.network.rock_segments,
            config.rock,
            self.backend,
            None,
            config.kernel,
            horizon=horizon,
            min_step=float(steps.min()),
        )
        self.solver = WellboreFluidSolver(self.network, config.solver, engine=config.backend_name)
        self._property_models: dict[str, FluidProperties | ConstantProperties] = {}  # per CoolProp name
        self._flow_path_cells = self._flow_paths()  # cells of every inlet-to-outlet flow path
        # running state
        self.state: NetworkState | None = None
        self._fluid: str | None = None
        self.time = 0.0
        self.periods: list[OperatingPeriod] = []
        self._rows: dict[str, list[Any]] = {key: [] for key in self._SERIES}  # one list per result field
        self._rows.update(
            period=[],
            converged=[],
            node_temperature=[],
            node_pressure=[],
            node_enthalpy=[],
            rock_heat_flux=[],
            rock_wall_temperature=[],
            branch_fractions=[],
        )
        self._run_time = 0.0  # wall-clock time spent in advance() [s]
        self.setup_time = time.perf_counter() - setup_start

    @property
    def n_steps(self) -> int:
        """Number of time steps simulated so far."""
        return len(self._rows["time"])

    def _properties(
        self, fluid: str | FluidProperties | ConstantProperties
    ) -> FluidProperties | ConstantProperties:
        """Property model of ``fluid``, created once per CoolProp name."""
        if not isinstance(fluid, str):
            return fluid
        if fluid not in self._property_models:
            self._property_models[fluid] = make_properties(fluid, self.cfg.property_backend)
        return self._property_models[fluid]

    def _flow_paths(self) -> list[np.ndarray]:
        """Cells of every flow path from the inlet to the outlet (one per parallel branch)."""
        net = self.network
        groups = net.parallel_groups()
        parallel = {i for ids in groups.values() for i in ids}
        serial = np.concatenate(
            [net.branches[i].cells for i in range(len(net.branches)) if i not in parallel]
            or [np.zeros(0, dtype=int)]
        )
        if not parallel:
            return [np.asarray(serial, dtype=int)]
        return [np.concatenate([serial, net.branches[i].cells]).astype(int) for i in sorted(parallel)]

    def _travel_times(self, node_density: np.ndarray, mass_flow: float) -> tuple[float, float, float]:
        """Mean, fastest and slowest fluid travel time from the inlet to the outlet wellhead [s]."""
        if mass_flow <= 0:
            return math.nan, math.nan, math.nan
        net, solver = self.network, self.solver
        cell_mass = (
            0.5
            * (node_density[net.cell_upstream_node] + node_density[net.cell_downstream_node])
            * net.cell_area
            * solver.cell_length
        )
        cell_travel_time = cell_mass / (mass_flow * solver.cell_flow_fraction)
        path_times = [float(np.sum(cell_travel_time[cells])) for cells in self._flow_path_cells]
        return float(np.sum(cell_mass) / mass_flow), min(path_times), max(path_times)

    def advance(self, period: OperatingPeriod, verbose: bool = False) -> None:
        """Simulate one more operating period, continuing from the current state."""
        cfg, net, solver, rock = self.cfg, self.network, self.solver, self.rock
        wall_start = time.perf_counter()
        if self._fluid is not None and fluid_key(period.fluid) != self._fluid:
            raise ValueError(
                f"period '{period.name}' uses {fluid_key(period.fluid)}, but this run uses {self._fluid}: "
                "one working fluid per run (see docs/METHODOLOGY.md section 10)"
            )
        period_index = len(self.periods)
        self.periods.append(period)
        props = self._properties(period.fluid)
        if self.state is None:  # fill the loop: fluid at rest on the geotherm, hydrostatic pressure
            fill_temperature = cfg.rock.initial_temperature(net.node_xyz[:, 2])
            pressure = solver.hydrostatic_state(props, fill_temperature, period.inlet_pressure)
            solid_temperature, tube_wall_temperature = solver.initial_solids(
                fill_temperature, rock.initial_rock_temperature
            )
            self.state = NetworkState(
                fill_temperature.copy(),
                pressure,
                props.enthalpy(pressure, fill_temperature),
                None,
                None,
                None,
                solid_temperature,
                tube_wall_temperature,
            )
            self._fluid = fluid_key(period.fluid)
            if verbose:
                print(f"[{cfg.backend_name}] period '{period.name}': fluid {props}")
        state = self.state
        rock_segment_length = net.rock_segments.length
        cell_mass_factor = net.cell_area * solver.cell_length
        rows = self._rows
        enthalpy_old = state.enthalpy.copy()
        unconverged_steps, period_steps = 0, 0
        for time_step in cfg.steps_for(period.duration):
            period_steps += 1
            rock.begin_step(time_step)
            history_term = rock.history_term()
            state, diagnostics = solver.solve_step(
                props,
                state,
                period.mass_flow,
                period.inlet_temperature,
                period.inlet_pressure,
                enthalpy_old,
                time_step,
                rock,
                history_term,
            )
            assert state.rock_heat_flux is not None
            rows["rock_wall_temperature"].append(rock.wall_temperature(state.rock_heat_flux, history_term))
            rock.commit(state.rock_heat_flux)
            node_density = props.state_from_enthalpy(state.pressure, state.enthalpy).density
            downstream = net.cell_downstream_node
            fluid_storage_rate = (
                float(
                    np.sum(
                        node_density[downstream]
                        * cell_mass_factor
                        * (state.enthalpy[downstream] - enthalpy_old[downstream])
                    )
                    / time_step
                )
                + diagnostics.solid_storage
            )
            enthalpy_old = state.enthalpy.copy()
            self.time += time_step
            travel_times = self._travel_times(node_density, period.mass_flow)
            outlet, inlet = net.outlet_node, net.inlet_node
            for key, value in (
                ("time", self.time),
                ("mass_flow", period.mass_flow),
                ("inlet_temperature", period.inlet_temperature),
                ("inlet_pressure", period.inlet_pressure),
                ("outlet_temperature", state.temperature[outlet]),
                ("outlet_pressure", state.pressure[outlet]),
                ("rock_heat_flow", float(state.rock_heat_flux @ rock_segment_length)),
                ("fluid_heat_flow", period.mass_flow * (state.enthalpy[outlet] - state.enthalpy[inlet])),
                ("fluid_storage_heat_flow", fluid_storage_rate),
                ("iterations", diagnostics.iterations),
                ("travel_time", travel_times[0]),
                ("travel_time_min", travel_times[1]),
                ("travel_time_max", travel_times[2]),
                ("period", period_index),
                ("converged", diagnostics.converged),
                ("node_temperature", state.temperature),
                ("node_pressure", state.pressure),
                ("node_enthalpy", state.enthalpy),
                ("rock_heat_flux", state.rock_heat_flux),
                ("branch_fractions", state.branch_fractions),
            ):
                rows[key].append(value)
            if not diagnostics.converged:
                unconverged_steps += 1
                if verbose:
                    print(f"[{cfg.backend_name}] t={self.time / 86400:8.3f} d {period.name}: not converged")
        if verbose:
            print(
                f"[{cfg.backend_name}] t={self.time / 86400:8.2f} d end of '{period.name}': "
                f"outlet {state.temperature[net.outlet_node]:7.2f} C, "
                f"{state.pressure[net.outlet_node] / 1e5:7.2f} bar"
            )
        if unconverged_steps:
            warnings.warn(
                f"period '{period.name}': {unconverged_steps} of {period_steps} time steps did not converge "
                "(result.converged marks them); try a shorter time step or more Picard iterations",
                stacklevel=2,
            )
        self.state = state
        self._run_time += time.perf_counter() - wall_start

    def result(self) -> SimulationResult:
        """Results of everything simulated so far (a snapshot; the simulator can continue)."""
        import dataclasses

        rows, solver, rock = self._rows, self.solver, self.rock
        if not rows["time"]:
            raise RuntimeError("nothing simulated yet: call advance(period) or run()")
        series = {key: np.asarray(rows[key], dtype=float) for key in self._SERIES}
        series["iterations"] = series["iterations"].astype(int)
        timings = Timings(
            wall=self._run_time + self.setup_time,
            setup=self.setup_time,
            engine_build=rock.timers.build,
            engine_history=rock.timers.history,
            properties=solver.time_properties,
            linear_solve=solver.time_linear,
            property_evaluations=solver.property_evaluations,
        )
        return SimulationResult(
            config=dataclasses.replace(self.cfg, periods=list(self.periods)),
            network=self.network,
            rock_model=rock,
            period=np.asarray(rows["period"], dtype=int),
            converged=np.asarray(rows["converged"], dtype=bool),
            node_temperature=np.array(rows["node_temperature"]),
            node_pressure=np.array(rows["node_pressure"]),
            node_enthalpy=np.array(rows["node_enthalpy"]),
            rock_heat_flux=np.array(rows["rock_heat_flux"]),
            rock_wall_temperature=np.array(rows["rock_wall_temperature"]),
            branch_fractions=np.array(rows["branch_fractions"]),
            timings=timings,
            period_names=[period.name for period in self.periods],
            **series,
        )

    def run(self, verbose: bool = False) -> SimulationResult:
        """Simulate every period of the configuration and return the results."""
        for period in self.cfg.periods:
            self.advance(period, verbose=verbose)
        return self.result()


def run_simulation(config: SimulationConfig, verbose: bool = False) -> SimulationResult:
    """Run every period of ``config`` and return the results."""
    return Simulator(config).run(verbose=verbose)
