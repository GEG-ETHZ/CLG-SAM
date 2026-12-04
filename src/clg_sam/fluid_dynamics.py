"""Wellbore fluid core: friction and heat-transfer closures, the momentum
march, and the implicit energy / rock-coupling system for one time step.

Governing equations for every cell c (upstream node u, downstream node d,
mass flow mdot_c, area A_c, length L_c, elevation change dz_c):

Momentum (quasi-steady: pressure waves relax in seconds, far below the time
step), integrated over the cell:

    p_d = p_u - rhobar g dz - f L G|G| / (2 rhobar D_h) - G^2 (1/rho_d - 1/rho_u),   G = mdot_c / A_c

with the Darcy factor f from Churchill (1977, all regimes, default),
Colebrook-White (Newton-solved) or Haaland, and the exact laminar
concentric-annulus correction. Hydrostatic, friction and acceleration
pressure changes are all retained.

Energy (transient, total-energy form, enthalpy as thermodynamic variable):

    rho_d A L (h_d - h_d^old)/dt + mdot_c [h_d - h_u + (v_d^2 - v_u^2)/2 + g dz]
        = L ( q_rock + q_wall )

q_rock is the heat flow per metre from the rock (SBT unknown) and
q_wall the conjugate exchange with the other coaxial channel. Heat
exchange uses the cell temperature Tbar = theta_c T_d + (1-theta_c) T_u with
theta_c = theta + (1-theta) S_c/(S_c + mdot_c), S_c = rhoAL/dt: centred (theta = 1/2) for
convection-dominated cells, the well-mixed outlet node for stagnant ones. The enthalpy is
linearised around the latest iterate, h ~= h* + c_p* (T - T*), which converges to the exact CoolProp enthalpy
balance (including Joule-Thomson and pseudo-critical c_p variation) at the
fixed point. Storage uses donor-cell (fully implicit, upwind) differencing,
which is monotone for any Courant number.

Rock coupling for each rock element r in contact with cell c:

    R_c q_r + sum_j A_rj q_j + Tbar_c = T0_r - h_r

with the radial resistance network R_c (film + casing + cement) and the SBT
current-pulse matrix A and history term h. docs/METHODOLOGY.md section 5 maps these
symbols to the names in the code.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import ArrayLike, NDArray

from .geometry import ANNULUS, FlowNetwork
from .properties import FluidState

if TYPE_CHECKING:
    from .backends.rust_backend import RustWellbore
    from .properties import ConstantProperties, FluidProperties
    from .rock_sbt import SBTRockModel

    Properties = FluidProperties | ConstantProperties

FloatArray = NDArray[np.float64]
# A scalar or an array of values (inputs of the vectorised closures)
ArrayOrFloat = float | NDArray[Any]
# Turbulent Nusselt correlation Nu(Re, Pr)
TurbulentNusselt = Callable[[Any, Any], Any]
# Thermal resistances per unit length: (rock_film_resistance, rock_layers_resistance,
# tube_film_resistance, annulus_inner_film_resistance)
Resistances = tuple[FloatArray, FloatArray, FloatArray, FloatArray]

GRAVITY = 9.80665  # [m/s^2]
MIN_PRESSURE = 1.0e5  # [Pa] lowest pressure accepted anywhere in the loop


class OperatingPointError(RuntimeError):
    """The requested operating point is physically infeasible.

    Example: friction exceeds the available pressure.
    """


# ---------------------------------------------------------------------------
# friction
# ---------------------------------------------------------------------------


def annulus_laminar_factor(radius_ratio: ArrayOrFloat) -> FloatArray:
    """f*Re / 64 for fully developed laminar flow in a concentric annulus (D_h based).

    Exact solution with the radius ratio kappa = r_i / r_o:
    f Re = 64 (1-kappa)^2 / (1 + kappa^2 - (1-kappa^2)/ln(1/kappa)); ->1 for kappa->0, ->1.5 for kappa->1.
    """
    ratio = np.clip(np.asarray(radius_ratio, dtype=float), 1e-9, 1 - 1e-9)
    factor = (1 - ratio) ** 2 / (1 + ratio**2 - (1 - ratio**2) / np.log(1 / ratio))
    return np.where(np.asarray(radius_ratio) <= 0, 1.0, factor)


def friction_churchill(
    reynolds: ArrayOrFloat, relative_roughness: ArrayOrFloat, laminar_factor: ArrayOrFloat = 1.0
) -> FloatArray:
    """Churchill (1977) Darcy friction factor, smooth across laminar/transition/turbulent."""
    reynolds = np.maximum(np.asarray(reynolds, dtype=float), 1e-6)
    churchill_a = (2.457 * np.log(1.0 / ((7.0 / reynolds) ** 0.9 + 0.27 * relative_roughness))) ** 16
    churchill_b = (37530.0 / reynolds) ** 16
    return 8.0 * ((8.0 * laminar_factor / reynolds) ** 12 + (churchill_a + churchill_b) ** -1.5) ** (
        1.0 / 12.0
    )


def friction_colebrook(
    reynolds: ArrayOrFloat,
    relative_roughness: ArrayOrFloat,
    laminar_factor: ArrayOrFloat = 1.0,
    laminar_reynolds: float = 2300.0,
    turbulent_reynolds: float = 4000.0,
) -> FloatArray:
    """Colebrook-White solved by Newton iteration on x = 1/sqrt(f); laminar 64*phi/Re; linear blend."""
    reynolds = np.maximum(np.asarray(reynolds, dtype=float), 1e-6)
    relative_roughness = np.broadcast_to(relative_roughness, np.shape(reynolds))
    turbulent_range_reynolds = np.maximum(reynolds, turbulent_reynolds)
    inverse_sqrt_friction = np.full(np.shape(reynolds), 8.0)
    roughness_term = relative_roughness / 3.7
    for _ in range(30):
        log_argument = roughness_term + 2.51 * inverse_sqrt_friction / turbulent_range_reynolds
        residual = inverse_sqrt_friction + 2.0 * np.log10(log_argument)
        residual_slope = 1.0 + 2.0 / math.log(10) * (2.51 / turbulent_range_reynolds) / log_argument
        newton_step = residual / residual_slope
        inverse_sqrt_friction -= newton_step
        if np.max(np.abs(newton_step)) < 1e-12:
            break
    turbulent_friction = 1.0 / inverse_sqrt_friction**2
    laminar_friction = 64.0 * laminar_factor / reynolds
    laminar_friction_edge = 64.0 * laminar_factor / laminar_reynolds
    blend_weight = np.clip((reynolds - laminar_reynolds) / (turbulent_reynolds - laminar_reynolds), 0.0, 1.0)
    return np.where(
        reynolds <= laminar_reynolds,
        laminar_friction,
        (1 - blend_weight) * laminar_friction_edge + blend_weight * turbulent_friction,
    )


def friction_haaland(
    reynolds: ArrayOrFloat,
    relative_roughness: ArrayOrFloat,
    laminar_factor: ArrayOrFloat = 1.0,
    laminar_reynolds: float = 2300.0,
    turbulent_reynolds: float = 4000.0,
) -> FloatArray:
    """Haaland (1983) Darcy friction factor; laminar 64*phi/Re; linear blend through the transition."""
    reynolds = np.maximum(np.asarray(reynolds, dtype=float), 1e-6)
    turbulent_friction = (
        -1.8 * np.log10((relative_roughness / 3.7) ** 1.11 + 6.9 / np.maximum(reynolds, turbulent_reynolds))
    ) ** -2
    laminar_friction = 64.0 * laminar_factor / reynolds
    blend_weight = np.clip((reynolds - laminar_reynolds) / (turbulent_reynolds - laminar_reynolds), 0.0, 1.0)
    return np.where(
        reynolds <= laminar_reynolds,
        laminar_friction,
        (1 - blend_weight) * 64.0 * laminar_factor / laminar_reynolds + blend_weight * turbulent_friction,
    )


FRICTION_MODELS: dict[str, Callable[..., FloatArray]] = {
    "churchill": friction_churchill,
    "colebrook": friction_colebrook,
    "haaland": friction_haaland,
}


def friction_factor(
    reynolds: ArrayOrFloat,
    relative_roughness: ArrayOrFloat,
    radius_ratio: ArrayOrFloat = 0.0,
    model: str = "churchill",
) -> FloatArray:
    """Darcy friction factor for pipes (radius ratio 0) or concentric annuli (D_h based)."""
    try:
        fn = FRICTION_MODELS[model.lower()]
    except KeyError:
        raise ValueError(f"unknown friction model {model!r}; choose {sorted(FRICTION_MODELS)}") from None
    return fn(reynolds, relative_roughness, annulus_laminar_factor(radius_ratio))


# ---------------------------------------------------------------------------
# convective heat transfer
# ---------------------------------------------------------------------------


def _gnielinski(reynolds: Any, prandtl: Any) -> Any:
    """Gnielinski turbulent pipe correlation (Petukhov friction factor)."""
    reynolds = np.maximum(reynolds, 1.0)
    friction = (1.8 * np.log10(np.maximum(reynolds, 10.0)) - 1.5) ** -2
    return (
        (friction / 8)
        * (reynolds - 1000)
        * prandtl
        / (1 + 12.7 * np.sqrt(friction / 8) * (prandtl ** (2 / 3) - 1))
    )


def _blend(
    reynolds: ArrayOrFloat,
    laminar_nusselt: ArrayOrFloat,
    turbulent_nusselt_fn: Callable[[FloatArray], Any],
    laminar_reynolds: float = 2300.0,
    turbulent_reynolds: float = 1e4,
) -> FloatArray:
    """Gnielinski (2013) linear interpolation through the transition region."""
    reynolds = np.asarray(reynolds, dtype=float)
    turbulent_nusselt = turbulent_nusselt_fn(np.maximum(reynolds, turbulent_reynolds))
    turbulent_nusselt_edge = turbulent_nusselt_fn(np.full_like(reynolds, turbulent_reynolds))
    blend_weight = np.clip((reynolds - laminar_reynolds) / (turbulent_reynolds - laminar_reynolds), 0.0, 1.0)
    transition_nusselt = (1 - blend_weight) * laminar_nusselt + blend_weight * turbulent_nusselt_edge
    return np.where(
        reynolds <= laminar_reynolds,
        laminar_nusselt,
        np.where(reynolds >= turbulent_reynolds, turbulent_nusselt, transition_nusselt),
    )


def nusselt_jackson_base(reynolds: ArrayOrFloat, prandtl: ArrayOrFloat) -> FloatArray:
    """Turbulent part of Jackson (2002) for supercritical fluids.

    Nu_0 = 0.0183 Re^0.82 Pr^0.5 (bulk properties). The full correlation multiplies it by
    (rho_w / rho_b)^0.3 (cp_bar / cp_b)^n, see :func:`jackson_exponent`.
    """
    return 0.0183 * np.maximum(reynolds, 1.0) ** 0.82 * np.asarray(prandtl) ** 0.5


def jackson_exponent(
    bulk_temperature: ArrayOrFloat, wall_temperature: ArrayOrFloat, pseudo_critical_temperature: ArrayOrFloat
) -> FloatArray:
    """Exponent n of Jackson (2002) from the bulk, wall and pseudo-critical temperatures [degC].

    n = 0.4 away from the pseudo-critical point; it grows when the film between the colder and the
    warmer of T_b and T_w straddles T_pc (heating: T_b < T_pc < T_w), and in the band
    T_pc < T_b < 1.2 T_pc (in kelvin). Below the critical pressure (T_pc = NaN) n = 0.4.
    """
    colder_temperature_kelvin = np.minimum(bulk_temperature, wall_temperature) + 273.15
    warmer_temperature_kelvin = np.maximum(bulk_temperature, wall_temperature) + 273.15
    pseudo_critical_temperature_kelvin = np.asarray(pseudo_critical_temperature, dtype=float) + 273.15
    with np.errstate(invalid="ignore"):
        exponent = np.full(np.shape(colder_temperature_kelvin), 0.4)
        straddle = (colder_temperature_kelvin <= pseudo_critical_temperature_kelvin) & (
            pseudo_critical_temperature_kelvin < warmer_temperature_kelvin
        )
        exponent = np.where(
            straddle,
            0.4 + 0.2 * (warmer_temperature_kelvin / pseudo_critical_temperature_kelvin - 1.0),
            exponent,
        )
        band = (pseudo_critical_temperature_kelvin < colder_temperature_kelvin) & (
            colder_temperature_kelvin <= 1.2 * pseudo_critical_temperature_kelvin
        )
        exponent = np.where(
            band,
            0.4
            + 0.2
            * (warmer_temperature_kelvin / pseudo_critical_temperature_kelvin - 1.0)
            * (1.0 - 5.0 * (colder_temperature_kelvin / pseudo_critical_temperature_kelvin - 1.0)),
            exponent,
        )
    return np.where(np.isfinite(pseudo_critical_temperature_kelvin), exponent, 0.4)


def nusselt_pipe(
    reynolds: ArrayOrFloat, prandtl: ArrayOrFloat, turbulent: TurbulentNusselt | None = None
) -> FloatArray:
    """Circular pipe: laminar 3.66, turbulent ``turbulent(reynolds, prandtl)`` (default Gnielinski).

    The transition between them is linear.
    """
    prandtl = np.asarray(prandtl, dtype=float)
    turbulent_correlation = turbulent or _gnielinski
    return _blend(reynolds, 3.66, lambda reynolds_values: turbulent_correlation(reynolds_values, prandtl))


def nusselt_annulus(
    reynolds: ArrayOrFloat,
    prandtl: ArrayOrFloat,
    radius_ratio: ArrayOrFloat,
    wall: str,
    turbulent: TurbulentNusselt | None = None,
) -> FloatArray:
    """Concentric annulus, one wall heated (VDI Heat Atlas G2 / Gnielinski 2009).

    With the radius ratio kappa = r_i / r_o:
    laminar: Nu_i = 3.66 + 1.2 kappa^-0.8, Nu_o = 3.66 + 1.2 kappa^0.5
    turbulent: Nu_pipe(Re_Dh) x F_ann, F_i = 0.75 kappa^-0.17, F_o = 0.9 - 0.15 kappa^0.6
    """
    radius_ratio = np.clip(np.asarray(radius_ratio, dtype=float), 1e-3, 0.999)
    prandtl = np.asarray(prandtl, dtype=float)
    if wall == "inner":
        laminar_nusselt = 3.66 + 1.2 * radius_ratio**-0.8
        annulus_factor = 0.75 * radius_ratio**-0.17
    elif wall == "outer":
        laminar_nusselt = 3.66 + 1.2 * radius_ratio**0.5
        annulus_factor = 0.9 - 0.15 * radius_ratio**0.6
    else:
        raise ValueError("wall must be 'inner' or 'outer'")
    turbulent_correlation = turbulent or _gnielinski
    return _blend(
        reynolds,
        laminar_nusselt,
        lambda reynolds_values: turbulent_correlation(reynolds_values, prandtl) * annulus_factor,
    )


def nusselt_dittus_boelter(
    reynolds: ArrayOrFloat, prandtl: ArrayOrFloat, laminar_nusselt: ArrayOrFloat
) -> FloatArray:
    """Dittus-Boelter 0.023 Re^0.8 Pr^0.4 above Re = 2300, constant laminar value below.

    This is the closure of the NREL SBT reference code (laminar: pipe 4,
    annulus outer wall 5, inner wall 6); offered for cross-validation.
    """
    reynolds = np.asarray(reynolds, dtype=float)
    return np.where(
        reynolds > 2300.0,
        0.023 * np.maximum(reynolds, 1.0) ** 0.8 * np.asarray(prandtl) ** 0.4,
        laminar_nusselt,
    )


def film_resistance(heat_transfer_coefficient: ArrayOrFloat, radius: ArrayOrFloat) -> FloatArray:
    """Convective resistance per unit length [m K/W] of a film on ``radius`` [m]."""
    resistance: FloatArray = 1.0 / (2 * math.pi * np.asarray(radius) * np.asarray(heat_transfer_coefficient))
    return resistance


# ---------------------------------------------------------------------------
# solver state and options
# ---------------------------------------------------------------------------


@dataclass
class SolverOptions:
    """Numerical options of the wellbore fluid solver."""

    friction_model: str = "churchill"
    heat_transfer_model: str = (
        "gnielinski"  # or "dittus-boelter" (NREL SBT closure), "jackson" (supercritical)
    )
    # downstream-node weight theta of the exchange temperature in convection-dominated cells
    exchange_weight: float = 0.5
    max_iterations: int = 40
    temperature_tolerance: float = 1e-4  # [K]
    pressure_tolerance: float = 1e-7  # relative
    relaxation: float = 1.0
    lateral_imbalance_tolerance: float = 1e-4  # relative spread of parallel-branch pressure drops
    lateral_relaxation: float = 0.7
    include_storage: bool = True


@dataclass
class StepDiagnostics:
    """Convergence record of one coupled time step."""

    iterations: int = 0
    converged: bool = False
    max_temperature_change: float = 0.0
    relative_pressure_change: float = 0.0
    lateral_imbalance: float = 0.0
    solid_storage: float = 0.0  # heat stored in the solid layers during the step [W]


@dataclass
class NetworkState:
    """Nodal fields of the flow network."""

    temperature: np.ndarray  # [degC]
    pressure: np.ndarray  # [Pa]
    enthalpy: np.ndarray  # [J/kg]
    rock_heat_flux: np.ndarray | None = None  # heat from the rock face per metre [W/m]
    branch_fractions: np.ndarray | None = None  # branch flow fractions
    # heat into the fluid per metre [W/m] (= rock_heat_flux without layer storage)
    fluid_heat_flux: np.ndarray | None = None
    solid_temperature: np.ndarray | None = None  # solid-layer temperature per rock element [degC]
    tube_wall_temperature: np.ndarray | None = None  # coaxial tube-wall temperature per pair [degC]

    def copy(self) -> NetworkState:
        """Return a deep copy of every array."""

        def copy_or_none(array: np.ndarray | None) -> np.ndarray | None:
            return None if array is None else array.copy()

        return NetworkState(
            self.temperature.copy(),
            self.pressure.copy(),
            self.enthalpy.copy(),
            copy_or_none(self.rock_heat_flux),
            copy_or_none(self.branch_fractions),
            copy_or_none(self.fluid_heat_flux),
            copy_or_none(self.solid_temperature),
            copy_or_none(self.tube_wall_temperature),
        )


@dataclass
class CellHydraulics:
    """Per-cell hydraulic quantities (mean density, velocity, Re, friction factor, pressure drops)."""

    mean_density: np.ndarray
    velocity: np.ndarray
    reynolds: np.ndarray
    friction_factor: np.ndarray
    gravity_pressure_drop: np.ndarray
    friction_pressure_drop: np.ndarray
    acceleration_pressure_drop: np.ndarray


# ---------------------------------------------------------------------------
# the per-step coupled solver
# ---------------------------------------------------------------------------


class WellboreFluidSolver:
    """Hydraulic-thermal solver of a :class:`FlowNetwork` coupled to an SBT rock model."""

    def __init__(self, network: FlowNetwork, options: SolverOptions | None = None, engine: str = "NumPy"):
        """Set up the unknown numbering for ``network``; ``engine`` is "NumPy" or "Rust"."""
        self.net = network
        self.opt = options or SolverOptions()
        self._rust: RustWellbore | None = None
        self._sys: dict[str, Any] | None = None
        if engine == "Rust":  # assembly and sparse solve in the Rust engine
            from .backends.rust_backend import RustWellbore

            self._rust = RustWellbore()
        n = network
        self.cell_length = n.cell_length
        self.cell_elevation_change = n.cell_elevation_change
        self.cell_flow_fraction = n.cell_fraction()
        self.unknown_of_node = np.full(n.n_nodes, -1)
        others = [i for i in range(n.n_nodes) if i != n.inlet_node]
        self.unknown_of_node[others] = np.arange(len(others))
        self.n_node_unknowns = len(others)
        self.n_rock_elements = n.rock_segments.n_segments
        self.mixing_nodes = {m for m, _, _ in n.mixing}
        self.property_evaluations = 0
        self.time_properties = 0.0
        self.time_linear = 0.0

    # -- hydraulics -----------------------------------------------------------
    def cell_hydraulics(self, fluid_state: FluidState, mass_flow: float) -> CellHydraulics:
        """Mean density, velocity, Reynolds number, friction factor and pressure drops per cell."""
        n = self.net
        upstream, downstream = n.cell_upstream_node, n.cell_downstream_node
        cell_mass_flow = mass_flow * self.cell_flow_fraction
        mass_flux = cell_mass_flow / n.cell_area
        mean_density = 0.5 * (fluid_state.density[upstream] + fluid_state.density[downstream])
        mean_viscosity = 0.5 * (fluid_state.viscosity[upstream] + fluid_state.viscosity[downstream])
        reynolds = np.abs(mass_flux) * n.cell_hydraulic_diameter / mean_viscosity
        friction = friction_factor(
            reynolds,
            n.cell_roughness / n.cell_hydraulic_diameter,
            n.cell_radius_ratio,
            self.opt.friction_model,
        )
        gravity_pressure_drop = mean_density * GRAVITY * self.cell_elevation_change
        friction_pressure_drop = (
            friction
            * self.cell_length
            * mass_flux
            * np.abs(mass_flux)
            / (2 * mean_density * n.cell_hydraulic_diameter)
        )
        acceleration_pressure_drop = mass_flux**2 * (
            1 / fluid_state.density[downstream] - 1 / fluid_state.density[upstream]
        )
        return CellHydraulics(
            mean_density,
            mass_flux / mean_density,
            reynolds,
            friction,
            gravity_pressure_drop,
            friction_pressure_drop,
            acceleration_pressure_drop,
        )

    def march_pressure(self, hydraulics: CellHydraulics, inlet_pressure: float) -> np.ndarray:
        """Pressure at every node by marching branches in flow order."""
        n = self.net
        pressure = np.empty(n.n_nodes)
        pressure[n.inlet_node] = inlet_pressure
        pressure_drop = (
            hydraulics.gravity_pressure_drop
            + hydraulics.friction_pressure_drop
            + hydraulics.acceleration_pressure_drop
        )
        done = {n.inlet_node}
        pending = list(range(len(n.branches)))
        while pending:
            progressed = False
            for ib in list(pending):
                cells = n.branches[ib].cells
                start = n.cell_upstream_node[cells[0]]
                if start not in done:
                    continue
                pressure[n.cell_downstream_node[cells]] = pressure[start] - np.cumsum(pressure_drop[cells])
                done.update(n.cell_downstream_node[cells].tolist())
                pending.remove(ib)
                progressed = True
            for mixing_node, inflow_nodes, _ in n.mixing:
                if mixing_node not in done and all(i in done for i in inflow_nodes):
                    pressure[mixing_node] = np.mean(pressure[inflow_nodes])
                    done.add(mixing_node)
                    progressed = True
            if not progressed:
                raise RuntimeError("flow network is not connected in flow order")
        return pressure

    def balance_laterals(self, hydraulics: CellHydraulics, mass_flow: float) -> float:
        """One Newton-type update of the parallel-branch flow split; returns relative imbalance."""
        n = self.net
        if not n.balance_laterals or mass_flow <= 0:
            return 0.0
        worst_imbalance = 0.0
        for _, branch_ids in n.parallel_groups().items():
            branch_fraction = np.array([n.branches[i].fraction for i in branch_ids])
            lateral_mass_flow = branch_fraction * mass_flow
            lateral_pressure_drop = np.array(
                [
                    np.sum(
                        hydraulics.gravity_pressure_drop[n.branches[i].cells]
                        + hydraulics.friction_pressure_drop[n.branches[i].cells]
                        + hydraulics.acceleration_pressure_drop[n.branches[i].cells]
                    )
                    for i in branch_ids
                ]
            )
            dynamic_pressure_drop = np.array(
                [
                    np.sum(
                        1.8 * hydraulics.friction_pressure_drop[n.branches[i].cells]
                        + 2.0 * hydraulics.acceleration_pressure_drop[n.branches[i].cells]
                    )
                    for i in branch_ids
                ]
            )
            # d(pressure drop)/d(mass flow) [Pa s/kg]
            pressure_drop_slope = (
                np.maximum(
                    np.abs(dynamic_pressure_drop), 1e-9 * np.max(np.abs(lateral_pressure_drop)) + 1e-12
                )
                / lateral_mass_flow
            )
            common_pressure_drop = (
                mass_flow - lateral_mass_flow.sum() + np.sum(lateral_pressure_drop / pressure_drop_slope)
            ) / np.sum(1 / pressure_drop_slope)
            new_mass_flow = (
                lateral_mass_flow
                + self.opt.lateral_relaxation
                * (common_pressure_drop - lateral_pressure_drop)
                / pressure_drop_slope
            )
            new_mass_flow = np.clip(new_mass_flow, 0.05 * lateral_mass_flow, None)
            new_mass_flow *= mass_flow / new_mass_flow.sum()
            for i, branch_mass_flow in zip(branch_ids, new_mass_flow):
                n.branches[i].fraction = float(branch_mass_flow / mass_flow)
            worst_imbalance = max(
                worst_imbalance,
                float(np.ptp(lateral_pressure_drop) / max(np.mean(np.abs(lateral_pressure_drop)), 1.0)),
            )
        self.cell_flow_fraction = n.cell_fraction()
        return worst_imbalance

    # -- heat transfer ---------------------------------------------------------
    def _wall_property_factor(
        self,
        props: Properties | None,
        fluid_state: FluidState,  # noqa: ARG002
        cell_pressure: FloatArray,
        bulk_temperature: FloatArray,
        wall_temperature: FloatArray | None,
    ) -> FloatArray:
        """Jackson (2002) property correction (rho_w / rho_b)^0.3 (cp_bar / cp_b)^n per cell.

        The factor is 1 where it is unknown.
        """
        if props is None or not hasattr(props, "pseudo_critical_temperature") or wall_temperature is None:
            return np.ones_like(bulk_temperature)
        valid = np.isfinite(wall_temperature)
        factor = np.ones_like(bulk_temperature)
        if not np.any(valid):
            return factor
        valid_pressure, valid_wall_temperature, valid_bulk_temperature = (
            cell_pressure[valid],
            wall_temperature[valid],
            bulk_temperature[valid],
        )
        wall_state = props.state(valid_pressure, valid_wall_temperature)
        bulk_state = props.state(valid_pressure, valid_bulk_temperature)
        wall_bulk_difference = valid_wall_temperature - valid_bulk_temperature
        mean_heat_capacity = np.where(
            np.abs(wall_bulk_difference) > 1e-3,
            (wall_state.enthalpy - bulk_state.enthalpy)
            / np.where(np.abs(wall_bulk_difference) > 1e-3, wall_bulk_difference, 1.0),
            bulk_state.heat_capacity,
        )
        exponent = jackson_exponent(
            valid_bulk_temperature, valid_wall_temperature, props.pseudo_critical_temperature(valid_pressure)
        )
        factor[valid] = (wall_state.density / bulk_state.density) ** 0.3 * np.clip(
            mean_heat_capacity / bulk_state.heat_capacity, 1e-3, 1e3
        ) ** exponent
        return factor

    def resistances(
        self,
        fluid_state: FluidState,
        hydraulics: CellHydraulics,
        props: Properties | None = None,
        pressure: FloatArray | None = None,
        wall_temperature: FloatArray | None = None,
        tube_wall_temperature_estimate: FloatArray | None = None,
    ) -> Resistances:
        """Thermal resistances per unit length [m K/W].

        Returns ``(rock_film_resistance [cells], rock_layers_resistance [cells], tube_film_resistance
        [pairs], annulus_inner_film_resistance [pairs])``; the tube-wall conduction is
        ``network.pair_wall_resistance``. ``wall_temperature`` / ``tube_wall_temperature_estimate`` are
        wall-temperature estimates for the Jackson model (NaN: none yet); ``pressure`` is the nodal
        pressure, needed by the Jackson model.
        """
        n = self.net
        upstream, downstream = n.cell_upstream_node, n.cell_downstream_node
        mean_conductivity = 0.5 * (fluid_state.conductivity[upstream] + fluid_state.conductivity[downstream])
        mean_prandtl = 0.5 * (fluid_state.prandtl[upstream] + fluid_state.prandtl[downstream])
        is_annulus = n.cell_kind == ANNULUS
        model = self.opt.heat_transfer_model.lower().replace("_", "-")
        jackson = model == "jackson"
        if jackson:  # the property factor corrects the turbulent part only; laminar values are unchanged
            assert pressure is not None, "the Jackson model needs the nodal pressure"
            cell_pressure = 0.5 * (pressure[upstream] + pressure[downstream])
            bulk_temperature = 0.5 * (fluid_state.temperature[upstream] + fluid_state.temperature[downstream])

            def jackson_turbulent(factor: FloatArray) -> TurbulentNusselt:
                return lambda reynolds, prandtl: nusselt_jackson_base(reynolds, prandtl) * factor

        if model == "dittus-boelter":
            rock_wall_nusselt = nusselt_dittus_boelter(
                hydraulics.reynolds, mean_prandtl, np.where(is_annulus, 5.0, 4.0)
            )
        else:
            turbulent_correlation = (
                jackson_turbulent(
                    self._wall_property_factor(
                        props, fluid_state, cell_pressure, bulk_temperature, wall_temperature
                    )
                )
                if jackson
                else _gnielinski
            )
            rock_wall_nusselt = np.where(
                is_annulus,
                nusselt_annulus(
                    hydraulics.reynolds, mean_prandtl, n.cell_radius_ratio, "outer", turbulent_correlation
                ),
                nusselt_pipe(hydraulics.reynolds, mean_prandtl, turbulent_correlation),
            )
        rock_film_resistance = film_resistance(
            rock_wall_nusselt * mean_conductivity / n.cell_hydraulic_diameter, n.cell_film_radius_outer
        )
        tube_film_resistance = annulus_inner_film_resistance = np.zeros(0)
        if n.pair_annulus_cell.size:
            annulus_cells, tube_cells = n.pair_annulus_cell, n.pair_tube_cell
            if model == "dittus-boelter":
                annulus_inner_nusselt = nusselt_dittus_boelter(
                    hydraulics.reynolds[annulus_cells], mean_prandtl[annulus_cells], 6.0
                )
                tube_nusselt = nusselt_dittus_boelter(
                    hydraulics.reynolds[tube_cells], mean_prandtl[tube_cells], 4.0
                )
            elif jackson:
                annulus_factor = self._wall_property_factor(
                    props,
                    fluid_state,
                    cell_pressure[annulus_cells],
                    bulk_temperature[annulus_cells],
                    tube_wall_temperature_estimate,
                )
                tube_factor = self._wall_property_factor(
                    props,
                    fluid_state,
                    cell_pressure[tube_cells],
                    bulk_temperature[tube_cells],
                    tube_wall_temperature_estimate,
                )
                annulus_inner_nusselt = nusselt_annulus(
                    hydraulics.reynolds[annulus_cells],
                    mean_prandtl[annulus_cells],
                    n.cell_radius_ratio[annulus_cells],
                    "inner",
                    jackson_turbulent(annulus_factor),
                )
                tube_nusselt = nusselt_pipe(
                    hydraulics.reynolds[tube_cells], mean_prandtl[tube_cells], jackson_turbulent(tube_factor)
                )
            else:
                annulus_inner_nusselt = nusselt_annulus(
                    hydraulics.reynolds[annulus_cells],
                    mean_prandtl[annulus_cells],
                    n.cell_radius_ratio[annulus_cells],
                    "inner",
                    _gnielinski,
                )
                tube_nusselt = nusselt_pipe(
                    hydraulics.reynolds[tube_cells], mean_prandtl[tube_cells], _gnielinski
                )
            tube_film_resistance = film_resistance(
                tube_nusselt * mean_conductivity[tube_cells] / n.cell_hydraulic_diameter[tube_cells],
                n.pair_tube_radius_in,
            )
            annulus_inner_film_resistance = film_resistance(
                annulus_inner_nusselt
                * mean_conductivity[annulus_cells]
                / n.cell_hydraulic_diameter[annulus_cells],
                n.pair_tube_radius_out,
            )
        return (
            rock_film_resistance,
            n.cell_wall_resistance_outer,
            tube_film_resistance,
            annulus_inner_film_resistance,
        )

    # -- energy + rock system ---------------------------------------------------
    def _system(self) -> dict[str, Any]:
        """Time-invariant index arrays of the energy + rock system (built once).

        Unknowns: enthalpy of every non-inlet node, the heat flow into the fluid (q_f) of every
        rock element and, when the layers store heat, the solid temperature (T_s) and the rock-face
        heat flow (q_r) of every rock element and the tube-wall temperature (T_w) of every coaxial
        pair (symbols of docs/METHODOLOGY.md section 5).
        """
        if self._sys is not None:
            return self._sys
        n = self.net
        n_node_unknowns, n_rock_elements, n_coaxial_pairs = (
            self.n_node_unknowns,
            self.n_rock_elements,
            n.pair_annulus_cell.size,
        )
        wall_capacity = n.cell_wall_capacity_outer
        rock_layers_store_heat = wall_capacity is not None and bool(
            np.any(wall_capacity[n.rock_element_cell] > 0)
        )
        tube_wall_stores_heat = n_coaxial_pairs > 0 and n.pair_wall_capacity > 0
        solid_temperature_offset = n_node_unknowns + n_rock_elements
        rock_face_heat_offset = solid_temperature_offset + (n_rock_elements if rock_layers_store_heat else 0)
        tube_wall_temperature_offset = rock_face_heat_offset + (
            n_rock_elements if rock_layers_store_heat else 0
        )
        mixing_node = np.array([m for m, _, _ in n.mixing], dtype=np.int64)
        # nodes flowing into each mixing node (key "mixing_inflow_nodes" of the engine interface)
        mixing_inflow_nodes = [np.asarray(inflow_nodes, dtype=np.int64) for _, inflow_nodes, _ in n.mixing]
        self._sys = {
            "n_node_unknowns": n_node_unknowns,
            "n_rock_elements": n_rock_elements,
            "n_coaxial_pairs": n_coaxial_pairs,
            "rock_layers_store_heat": rock_layers_store_heat,
            "tube_wall_stores_heat": tube_wall_stores_heat,
            "solid_temperature_offset": solid_temperature_offset,
            "rock_face_heat_offset": rock_face_heat_offset,
            "tube_wall_temperature_offset": tube_wall_temperature_offset,
            "n_unknowns": tube_wall_temperature_offset + (n_coaxial_pairs if tube_wall_stores_heat else 0),
            "node_unknown_index": self.unknown_of_node.astype(np.int64),
            "cell_upstream_node": n.cell_upstream_node.astype(np.int64),
            "cell_downstream_node": n.cell_downstream_node.astype(np.int64),
            "rock_element_cell": n.rock_element_cell.astype(np.int64),
            "pair_annulus_cell": n.pair_annulus_cell.astype(np.int64),
            "pair_tube_cell": n.pair_tube_cell.astype(np.int64),
            "mixing_node": mixing_node,
            "mixing_offsets": np.concatenate([[0], np.cumsum([len(i) for i in mixing_inflow_nodes])]).astype(
                np.int64
            ),
            "mixing_inflow_nodes": (
                np.concatenate(mixing_inflow_nodes) if mixing_inflow_nodes else np.zeros(0, dtype=np.int64)
            ),
        }
        return self._sys

    def exchange_weights(
        self, fluid_storage_coefficient: np.ndarray, cell_mass_flow: np.ndarray
    ) -> np.ndarray:
        """Per-cell weight theta_c of the downstream node in the exchange temperature.

        theta_c = theta + (1 - theta) S_c / (S_c + mdot_c) with the storage coefficient
        S_c = rho A L / dt: centred (theta) when convection dominates (second-order
        steady advection), the well-mixed outlet node when the cell is stagnant
        (shut-in), which removes the odd-even decoupling of the centred scheme.
        """
        base_weight = self.opt.exchange_weight
        total = fluid_storage_coefficient + np.abs(cell_mass_flow)
        with np.errstate(invalid="ignore", divide="ignore"):
            storage_fraction = np.where(total > 0, fluid_storage_coefficient / total, 1.0)
        return base_weight + (1 - base_weight) * storage_fraction

    def system_coefficients(
        self,
        fluid_state: FluidState,
        mass_flow: float,
        inlet_temperature: float,
        inlet_enthalpy: float,
        enthalpy_old: np.ndarray,
        time_step: float,
        resistances: Resistances,
        rock_response_matrix: sp.spmatrix,
        initial_rock_temperature: np.ndarray,
        history_term: np.ndarray,
        solid_temperature_old: np.ndarray,
        tube_wall_temperature_old: np.ndarray,
    ) -> dict[str, Any]:
        """Per-iteration coefficient arrays of the linear system.

        The arrays are engine-neutral, see :func:`solve_energy_numpy`.
        """
        n, system = self.net, self._system()
        rock_film_resistance, rock_layers_resistance, tube_film_resistance, annulus_inner_film_resistance = (
            resistances
        )
        rock_cells = n.rock_element_cell
        cell_mass_flow = mass_flow * self.cell_flow_fraction
        mass_flux_squared = (cell_mass_flow / n.cell_area) ** 2
        downstream_density = fluid_state.density[n.cell_downstream_node]
        kinetic_energy_change = (
            0.5
            * mass_flux_squared
            * (1 / downstream_density**2 - 1 / fluid_state.density[n.cell_upstream_node] ** 2)
        )
        # fluid storage; always kept during shut-in so the system stays well posed
        fluid_storage_coefficient = (
            downstream_density * n.cell_area * self.cell_length / time_step
            if (self.opt.include_storage or mass_flow <= 0)
            else np.zeros(n.n_cells)
        )
        temperature_enthalpy_slope = 1.0 / fluid_state.heat_capacity
        if system["rock_layers_store_heat"]:  # solid node in the middle of the layers
            assert n.cell_wall_capacity_outer is not None
            fluid_side_resistance, rock_side_resistance = (
                rock_film_resistance[rock_cells] + 0.5 * rock_layers_resistance[rock_cells],
                0.5 * rock_layers_resistance[rock_cells],
            )
            solid_capacity_rate = n.cell_wall_capacity_outer[rock_cells] / time_step
        else:
            fluid_side_resistance, rock_side_resistance, solid_capacity_rate = (
                rock_film_resistance[rock_cells] + rock_layers_resistance[rock_cells],
                np.zeros(0),
                np.zeros(0),
            )
        if system["n_coaxial_pairs"]:
            if system["tube_wall_stores_heat"]:
                annulus_conductance = 1.0 / (annulus_inner_film_resistance + 0.5 * n.pair_wall_resistance)
                tube_conductance = 1.0 / (tube_film_resistance + 0.5 * n.pair_wall_resistance)
                tube_wall_capacity_rate = np.full(system["n_coaxial_pairs"], n.pair_wall_capacity / time_step)
            else:
                annulus_conductance, tube_conductance = (
                    1.0 / (annulus_inner_film_resistance + n.pair_wall_resistance + tube_film_resistance),
                    np.zeros(0),
                )
                tube_wall_capacity_rate = np.zeros(0)
        else:
            annulus_conductance = tube_conductance = tube_wall_capacity_rate = np.zeros(0)
        mixing_weights: list[np.ndarray] = []
        for _, inflow_nodes, branch_ids in n.mixing:
            branch_mass_flow = np.array([mass_flow * n.branches[b].fraction for b in branch_ids])
            mixing_weights.append(
                branch_mass_flow
                if branch_mass_flow.sum() > 0
                else np.full(len(inflow_nodes), 1.0 / len(inflow_nodes))
            )
        response_matrix_csr = rock_response_matrix.tocsr()

        def f64(a: ArrayLike) -> FloatArray:
            return np.ascontiguousarray(a, dtype=np.float64)

        return {
            "fluid_storage_coefficient": f64(fluid_storage_coefficient),
            "cell_mass_flow": f64(cell_mass_flow),
            "exchange_weight": f64(self.exchange_weights(fluid_storage_coefficient, cell_mass_flow)),
            "cell_right_hand_side": f64(
                fluid_storage_coefficient * enthalpy_old[n.cell_downstream_node]
                - cell_mass_flow * (kinetic_energy_change + GRAVITY * self.cell_elevation_change)
            ),
            "cell_length": f64(self.cell_length),
            "temperature_enthalpy_slope": f64(temperature_enthalpy_slope),
            "temperature_intercept": f64(
                fluid_state.temperature - fluid_state.enthalpy * temperature_enthalpy_slope
            ),
            "mixing_weights": f64(np.concatenate(mixing_weights) if mixing_weights else np.zeros(0)),
            "fluid_side_resistance": f64(fluid_side_resistance),
            "rock_side_resistance": f64(rock_side_resistance),
            "solid_capacity_rate": f64(solid_capacity_rate),
            "solid_temperature_old": f64(
                solid_temperature_old if system["rock_layers_store_heat"] else np.zeros(0)
            ),
            "annulus_conductance": f64(annulus_conductance),
            "tube_conductance": f64(tube_conductance),
            "tube_wall_capacity_rate": f64(tube_wall_capacity_rate),
            "tube_wall_temperature_old": f64(
                tube_wall_temperature_old if system["tube_wall_stores_heat"] else np.zeros(0)
            ),
            "response_matrix_indptr": response_matrix_csr.indptr.astype(np.int64),
            "response_matrix_indices": response_matrix_csr.indices.astype(np.int64),
            "response_matrix_values": f64(response_matrix_csr.data),
            "initial_rock_temperature": f64(initial_rock_temperature),
            "history_term": f64(history_term),
            "inlet_temperature": float(inlet_temperature),
            "inlet_enthalpy": float(inlet_enthalpy),
        }

    def assemble_and_solve(
        self,
        fluid_state: FluidState,
        mass_flow: float,
        inlet_temperature: float,
        inlet_enthalpy: float,
        enthalpy_old: np.ndarray,
        time_step: float,
        resistances: Resistances,
        rock_response_matrix: sp.spmatrix,
        initial_rock_temperature: np.ndarray,
        history_term: np.ndarray,
        solid_temperature_old: np.ndarray | None = None,
        tube_wall_temperature_old: np.ndarray | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray | None, FloatArray | None]:
        """Assemble and solve the energy + rock system.

        Returns ``(enthalpy [nodes], fluid_heat_flux, rock_heat_flux, solid_temperature,
        tube_wall_temperature)``.
        """
        system = self._system()
        coefficients = self.system_coefficients(
            fluid_state,
            mass_flow,
            inlet_temperature,
            inlet_enthalpy,
            enthalpy_old,
            time_step,
            resistances,
            rock_response_matrix,
            initial_rock_temperature,
            history_term,
            solid_temperature_old if solid_temperature_old is not None else np.zeros(self.n_rock_elements),
            tube_wall_temperature_old
            if tube_wall_temperature_old is not None
            else np.zeros(system["n_coaxial_pairs"]),
        )
        solution = (
            self._rust.solve_energy(system, coefficients)
            if self._rust is not None
            else solve_energy_numpy(system, coefficients)
        )
        n, n_node_unknowns, n_rock_elements = self.net, system["n_node_unknowns"], system["n_rock_elements"]
        enthalpy = np.empty(n.n_nodes)
        enthalpy[n.inlet_node] = inlet_enthalpy
        has_unknown = system["node_unknown_index"] >= 0
        enthalpy[has_unknown] = solution[system["node_unknown_index"][has_unknown]]
        fluid_heat_flux = solution[n_node_unknowns : n_node_unknowns + n_rock_elements]
        if system["rock_layers_store_heat"]:
            solid_temperature, rock_heat_flux = (
                solution[
                    system["solid_temperature_offset"] : system["solid_temperature_offset"] + n_rock_elements
                ],
                solution[system["rock_face_heat_offset"] : system["rock_face_heat_offset"] + n_rock_elements],
            )
        else:
            solid_temperature, rock_heat_flux = None, fluid_heat_flux
        tube_wall_temperature = (
            solution[
                system["tube_wall_temperature_offset"] : system["tube_wall_temperature_offset"]
                + system["n_coaxial_pairs"]
            ]
            if system["tube_wall_stores_heat"]
            else None
        )
        return enthalpy, fluid_heat_flux, rock_heat_flux, solid_temperature, tube_wall_temperature

    def solid_storage_rate(
        self,
        solid_temperature: np.ndarray | None,
        solid_temperature_old: np.ndarray | None,
        tube_wall_temperature: np.ndarray | None,
        tube_wall_temperature_old: np.ndarray | None,
        time_step: float,
    ) -> float:
        """Rate of heat stored in the solid layers [W] during the step."""
        n, system = self.net, self._system()
        rate = 0.0
        if system["rock_layers_store_heat"]:
            assert n.cell_wall_capacity_outer is not None
            assert solid_temperature is not None and solid_temperature_old is not None
            rock_cells = n.rock_element_cell
            rate += float(
                np.sum(
                    n.cell_wall_capacity_outer[rock_cells]
                    * self.cell_length[rock_cells]
                    * (solid_temperature - solid_temperature_old)
                )
                / time_step
            )
        if system["tube_wall_stores_heat"]:
            assert tube_wall_temperature is not None and tube_wall_temperature_old is not None
            rate += float(
                np.sum(
                    n.pair_wall_capacity
                    * self.cell_length[n.pair_annulus_cell]
                    * (tube_wall_temperature - tube_wall_temperature_old)
                )
                / time_step
            )
        return rate

    def initial_solids(
        self, node_temperature: np.ndarray, rock_temperature: np.ndarray
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Initial solid temperatures: the undisturbed rock (layers) and the channel mean (tube wall)."""
        system, n = self._system(), self.net
        solid_temperature = rock_temperature.copy() if system["rock_layers_store_heat"] else None
        tube_wall_temperature = None
        if system["tube_wall_stores_heat"]:
            annulus_cells, tube_cells = n.pair_annulus_cell, n.pair_tube_cell
            tube_wall_temperature = 0.25 * (
                node_temperature[n.cell_upstream_node[annulus_cells]]
                + node_temperature[n.cell_downstream_node[annulus_cells]]
                + node_temperature[n.cell_upstream_node[tube_cells]]
                + node_temperature[n.cell_downstream_node[tube_cells]]
            )
        return solid_temperature, tube_wall_temperature

    # -- one coupled time step ------------------------------------------------------
    def solve_step(
        self,
        props: Properties,
        state: NetworkState,
        mass_flow: float,
        inlet_temperature: float,
        inlet_pressure: float,
        enthalpy_old: np.ndarray,
        time_step: float,
        rock: SBTRockModel,
        history_term: np.ndarray,
    ) -> tuple[NetworkState, StepDiagnostics]:
        """Picard iteration of hydraulics, properties, flow split and the energy/rock system.

        The thermodynamic state is carried as (pressure, enthalpy); temperature and all
        transport properties follow from CoolProp's (p, h) surface.
        """
        n = self.net
        diagnostics = StepDiagnostics()
        pressure = state.pressure.copy()
        pressure[n.inlet_node] = inlet_pressure
        inlet_enthalpy = float(props.enthalpy(np.array([inlet_pressure]), np.array([inlet_temperature]))[0])
        enthalpy = state.enthalpy.copy()
        enthalpy[n.inlet_node] = inlet_enthalpy
        fluid_heat_flux = (
            np.zeros(self.n_rock_elements) if state.fluid_heat_flux is None else state.fluid_heat_flux.copy()
        )
        rock_heat_flux = fluid_heat_flux if state.rock_heat_flux is None else state.rock_heat_flux.copy()
        solid_temperature_old, tube_wall_temperature_old = (
            state.solid_temperature,
            state.tube_wall_temperature,
        )
        solid_temperature, tube_wall_temperature = solid_temperature_old, tube_wall_temperature_old
        previous_temperature = state.temperature.copy()
        jackson = self.opt.heat_transfer_model.lower() == "jackson"
        resistances = None
        fluid_state = None
        for iteration in range(1, self.opt.max_iterations + 1):
            timer_start = time.perf_counter()
            fluid_state = props.state_from_enthalpy(pressure, enthalpy)
            fluid_state.temperature[n.inlet_node] = inlet_temperature
            self.time_properties += time.perf_counter() - timer_start
            self.property_evaluations += n.n_nodes
            max_temperature_change = float(np.max(np.abs(fluid_state.temperature - previous_temperature)))
            previous_temperature = fluid_state.temperature
            hydraulics = self.cell_hydraulics(fluid_state, mass_flow)
            new_pressure = self.march_pressure(hydraulics, inlet_pressure)
            self._check_pressure(new_pressure, hydraulics, mass_flow, inlet_pressure)
            imbalance = self.balance_laterals(hydraulics, mass_flow)
            wall_temperature = tube_wall_temperature_estimate = None
            if jackson:  # wall temperatures from the previous iterate
                bulk_temperature = 0.5 * (
                    fluid_state.temperature[n.cell_upstream_node]
                    + fluid_state.temperature[n.cell_downstream_node]
                )
                wall_temperature = np.full(n.n_cells, np.nan)
                if resistances is not None:
                    wall_temperature[n.rock_element_cell] = (
                        bulk_temperature[n.rock_element_cell]
                        + fluid_heat_flux * resistances[0][n.rock_element_cell]
                    )
                if n.pair_annulus_cell.size:
                    tube_wall_temperature_estimate = 0.5 * (
                        bulk_temperature[n.pair_annulus_cell] + bulk_temperature[n.pair_tube_cell]
                    )
            resistances = self.resistances(
                fluid_state, hydraulics, props, new_pressure, wall_temperature, tube_wall_temperature_estimate
            )
            timer_start = time.perf_counter()
            new_enthalpy, fluid_heat_flux, rock_heat_flux, solid_temperature, tube_wall_temperature = (
                self.assemble_and_solve(
                    fluid_state,
                    mass_flow,
                    inlet_temperature,
                    inlet_enthalpy,
                    enthalpy_old,
                    time_step,
                    resistances,
                    rock.response_matrix,
                    rock.initial_rock_temperature,
                    history_term,
                    solid_temperature_old,
                    tube_wall_temperature_old,
                )
            )
            self.time_linear += time.perf_counter() - timer_start
            # enthalpy change divided by the heat capacity: a temperature change [K]
            enthalpy_temperature_change = float(
                np.max(np.abs(new_enthalpy - enthalpy)) / np.max(np.maximum(fluid_state.heat_capacity, 1.0))
            )
            relative_pressure_change = float(
                np.max(np.abs(new_pressure - pressure)) / max(np.max(np.abs(new_pressure)), 1.0)
            )
            relaxation = self.opt.relaxation
            enthalpy = enthalpy + relaxation * (new_enthalpy - enthalpy)
            pressure = new_pressure
            diagnostics = StepDiagnostics(
                iteration,
                False,
                max(max_temperature_change, enthalpy_temperature_change),
                relative_pressure_change,
                imbalance,
            )
            balanced = (
                (not n.balance_laterals) or mass_flow <= 0 or imbalance < self.opt.lateral_imbalance_tolerance
            )
            if (
                iteration > 1
                and max(max_temperature_change, enthalpy_temperature_change) < self.opt.temperature_tolerance
                and relative_pressure_change < self.opt.pressure_tolerance
                and balanced
            ):
                diagnostics.converged = True
                break
        fluid_state = props.state_from_enthalpy(pressure, enthalpy)
        fluid_state.temperature[n.inlet_node] = inlet_temperature
        self.property_evaluations += n.n_nodes
        branch_fractions = np.array([b.fraction for b in n.branches])
        diagnostics.solid_storage = self.solid_storage_rate(
            solid_temperature,
            solid_temperature_old,
            tube_wall_temperature,
            tube_wall_temperature_old,
            time_step,
        )
        return (
            NetworkState(
                fluid_state.temperature,
                pressure,
                enthalpy,
                rock_heat_flux,
                branch_fractions,
                fluid_heat_flux,
                solid_temperature,
                tube_wall_temperature,
            ),
            diagnostics,
        )

    def _check_pressure(
        self, pressure: np.ndarray, hydraulics: CellHydraulics, mass_flow: float, inlet_pressure: float
    ) -> None:
        """Stop with an explanation when the pressure falls below MIN_PRESSURE anywhere in the loop."""
        i = int(np.argmin(pressure))
        if pressure[i] >= MIN_PRESSURE:
            return
        n = self.net
        depth = max(0.0, -float(n.node_xyz[i, 2]))
        friction_loss_bar = float(np.sum(hydraulics.friction_pressure_drop)) / 1e5
        raise OperatingPointError(
            f"pressure drops to {pressure[i] / 1e5:.1f} bar at node {i} (depth {depth:.0f} m) with mass flow "
            f"{mass_flow:g} kg/s and inlet pressure {inlet_pressure / 1e5:g} bar; total friction loss "
            f"{friction_loss_bar:.1f} bar. "
            "This operating point is not feasible: reduce the mass flow, raise the inlet pressure, or "
            "enlarge the flow area (radii in [well])."
        )

    def hydrostatic_state(
        self, props: Properties, temperature: np.ndarray, inlet_pressure: float, iterations: int = 30
    ) -> np.ndarray:
        """Static pressure field (no flow) for the nodal temperature field ``temperature``."""
        n = self.net
        pressure: np.ndarray = inlet_pressure - 1000.0 * GRAVITY * (
            n.node_xyz[:, 2] - n.node_xyz[n.inlet_node, 2]
        )
        for _ in range(iterations):
            fluid_state = props.state(pressure, temperature)
            hydraulics = self.cell_hydraulics(fluid_state, 0.0)
            new_pressure = self.march_pressure(hydraulics, inlet_pressure)
            if np.max(np.abs(new_pressure - pressure)) < 1e-3:
                return new_pressure
            pressure = new_pressure
        return pressure


# ---------------------------------------------------------------------------
# reference (NumPy/SciPy) assembly and solve of the energy + rock system
# ---------------------------------------------------------------------------


def solve_energy_numpy(system: dict[str, Any], coefficients: dict[str, Any]) -> FloatArray:  # noqa: C901
    """Assemble and solve the linear energy + rock system of one Picard iteration.

    This is the reference implementation.

    ``system``: index arrays from ``WellboreFluidSolver._system``; ``coefficients``: arrays from
    ``system_coefficients``. Rows, in order of the unknowns (symbols of docs/METHODOLOGY.md section 5):

    * energy of every non-inlet node (storage + convection exact in h; exchange temperatures
      Tbar_c = theta_c T_d + (1 - theta_c) T_u linearised as T = a + b h);
    * rock elements: ``R q_f + Tbar + A q_f = T0 - h`` (no layer storage), or with storage
      ``R_1 q_f + Tbar - T_s = 0``, ``(C/dt) T_s + q_f - q_r = (C/dt) T_s_old`` and
      ``R_2 q_r + T_s + A q_r = T0 - h``;
    * coaxial tube walls with storage:
      ``(C_w/dt + g_a + g_t) T_w - g_a Tbar_a - g_t Tbar_t = (C_w/dt) T_w_old``.
    """
    node_unknown_index = system["node_unknown_index"]
    cell_upstream_node, cell_downstream_node = system["cell_upstream_node"], system["cell_downstream_node"]
    n_node_unknowns, n_rock_elements = system["n_node_unknowns"], system["n_rock_elements"]
    n_coaxial_pairs, n_unknowns = system["n_coaxial_pairs"], system["n_unknowns"]
    exchange_weight, cell_length = coefficients["exchange_weight"], coefficients["cell_length"]
    temperature_enthalpy_slope = coefficients["temperature_enthalpy_slope"]
    temperature_intercept = coefficients["temperature_intercept"]
    inlet_temperature, inlet_enthalpy = coefficients["inlet_temperature"], coefficients["inlet_enthalpy"]
    right_hand_side = np.zeros(n_unknowns)
    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    value_parts: list[np.ndarray] = []

    def add_enthalpy_terms(rows: np.ndarray, nodes: np.ndarray, weights: np.ndarray) -> None:
        unknowns = node_unknown_index[nodes]
        at_inlet = unknowns < 0
        if np.any(at_inlet):
            np.add.at(right_hand_side, rows[at_inlet], -weights[at_inlet] * inlet_enthalpy)
        row_parts.append(rows[~at_inlet])
        col_parts.append(unknowns[~at_inlet])
        value_parts.append(weights[~at_inlet])

    def add_temperature_terms(rows: np.ndarray, nodes: np.ndarray, weights: np.ndarray) -> None:
        unknowns = node_unknown_index[nodes]
        at_inlet = unknowns < 0
        if np.any(at_inlet):
            np.add.at(right_hand_side, rows[at_inlet], -weights[at_inlet] * inlet_temperature)
        interior = ~at_inlet
        row_parts.append(rows[interior])
        col_parts.append(unknowns[interior])
        value_parts.append(weights[interior] * temperature_enthalpy_slope[nodes[interior]])
        np.add.at(
            right_hand_side, rows[interior], -weights[interior] * temperature_intercept[nodes[interior]]
        )

    def add_exchange_temperature_terms(rows: np.ndarray, cells: np.ndarray, coefficient: np.ndarray) -> None:
        """Add ``coefficient`` times the exchange temperature of ``cells`` into ``rows``."""
        add_temperature_terms(
            np.concatenate([rows, rows]),
            np.concatenate([cell_downstream_node[cells], cell_upstream_node[cells]]),
            np.concatenate(
                [coefficient * exchange_weight[cells], coefficient * (1 - exchange_weight[cells])]
            ),
        )

    def add_linear_terms(rows: np.ndarray, cols: np.ndarray, values: np.ndarray) -> None:
        row_parts.append(rows)
        col_parts.append(cols)
        value_parts.append(values)

    downstream_rows = node_unknown_index[cell_downstream_node]
    fluid_storage_coefficient, cell_mass_flow = (
        coefficients["fluid_storage_coefficient"],
        coefficients["cell_mass_flow"],
    )
    add_enthalpy_terms(downstream_rows, cell_downstream_node, fluid_storage_coefficient + cell_mass_flow)
    add_enthalpy_terms(downstream_rows, cell_upstream_node, -cell_mass_flow)
    np.add.at(right_hand_side, downstream_rows, coefficients["cell_right_hand_side"])
    # heat from the rock side into the fluid
    rock_element_cell = system["rock_element_cell"]
    fluid_heat_rows = n_node_unknowns + np.arange(n_rock_elements)
    add_linear_terms(downstream_rows[rock_element_cell], fluid_heat_rows, -cell_length[rock_element_cell])
    # conjugate exchange between coaxial channels
    if n_coaxial_pairs:
        annulus_cells, tube_cells = system["pair_annulus_cell"], system["pair_tube_cell"]
        annulus_rows, tube_rows = downstream_rows[annulus_cells], downstream_rows[tube_cells]
        annulus_conductance, tube_conductance = (
            coefficients["annulus_conductance"],
            coefficients["tube_conductance"],
        )
        if system["tube_wall_stores_heat"]:
            tube_wall_rows = system["tube_wall_temperature_offset"] + np.arange(n_coaxial_pairs)
            add_exchange_temperature_terms(
                annulus_rows, annulus_cells, annulus_conductance * cell_length[annulus_cells]
            )
            add_linear_terms(annulus_rows, tube_wall_rows, -annulus_conductance * cell_length[annulus_cells])
            add_exchange_temperature_terms(tube_rows, tube_cells, tube_conductance * cell_length[tube_cells])
            add_linear_terms(tube_rows, tube_wall_rows, -tube_conductance * cell_length[tube_cells])
            add_linear_terms(
                tube_wall_rows,
                tube_wall_rows,
                coefficients["tube_wall_capacity_rate"] + annulus_conductance + tube_conductance,
            )
            add_exchange_temperature_terms(tube_wall_rows, annulus_cells, -annulus_conductance)
            add_exchange_temperature_terms(tube_wall_rows, tube_cells, -tube_conductance)
            right_hand_side[tube_wall_rows] += (
                coefficients["tube_wall_capacity_rate"] * coefficients["tube_wall_temperature_old"]
            )
        else:
            add_exchange_temperature_terms(
                annulus_rows, annulus_cells, annulus_conductance * cell_length[annulus_cells]
            )
            add_exchange_temperature_terms(
                annulus_rows, tube_cells, -annulus_conductance * cell_length[annulus_cells]
            )
            add_exchange_temperature_terms(
                tube_rows, tube_cells, annulus_conductance * cell_length[tube_cells]
            )
            add_exchange_temperature_terms(
                tube_rows, annulus_cells, -annulus_conductance * cell_length[tube_cells]
            )
    # mixing junctions: exact enthalpy mixing
    mixing_weights = coefficients["mixing_weights"]
    for im, mixing_node in enumerate(system["mixing_node"]):
        segment = slice(system["mixing_offsets"][im], system["mixing_offsets"][im + 1])
        inflow_nodes, weights = system["mixing_inflow_nodes"][segment], mixing_weights[segment]
        mixing_row = node_unknown_index[mixing_node]
        add_enthalpy_terms(np.full(inflow_nodes.size, mixing_row), inflow_nodes, weights)
        add_enthalpy_terms(np.array([mixing_row]), np.array([mixing_node]), np.array([-weights.sum()]))
    # rock coupling rows
    response_matrix = sp.csr_matrix(
        (
            coefficients["response_matrix_values"],
            coefficients["response_matrix_indices"],
            coefficients["response_matrix_indptr"],
        ),
        shape=(n_rock_elements, n_rock_elements),
    ).tocoo()
    add_linear_terms(fluid_heat_rows, fluid_heat_rows, coefficients["fluid_side_resistance"])
    add_exchange_temperature_terms(fluid_heat_rows, rock_element_cell, np.ones(n_rock_elements))
    if system["rock_layers_store_heat"]:
        solid_temperature_rows = system["solid_temperature_offset"] + np.arange(n_rock_elements)
        rock_face_heat_rows = system["rock_face_heat_offset"] + np.arange(n_rock_elements)
        add_linear_terms(fluid_heat_rows, solid_temperature_rows, -np.ones(n_rock_elements))
        add_linear_terms(solid_temperature_rows, solid_temperature_rows, coefficients["solid_capacity_rate"])
        add_linear_terms(solid_temperature_rows, fluid_heat_rows, np.ones(n_rock_elements))
        add_linear_terms(solid_temperature_rows, rock_face_heat_rows, -np.ones(n_rock_elements))
        right_hand_side[solid_temperature_rows] += (
            coefficients["solid_capacity_rate"] * coefficients["solid_temperature_old"]
        )
        add_linear_terms(rock_face_heat_rows, rock_face_heat_rows, coefficients["rock_side_resistance"])
        add_linear_terms(rock_face_heat_rows, solid_temperature_rows, np.ones(n_rock_elements))
        add_linear_terms(
            system["rock_face_heat_offset"] + response_matrix.row,
            system["rock_face_heat_offset"] + response_matrix.col,
            response_matrix.data,
        )
        right_hand_side[rock_face_heat_rows] += (
            coefficients["initial_rock_temperature"] - coefficients["history_term"]
        )
    else:
        add_linear_terms(
            n_node_unknowns + response_matrix.row, n_node_unknowns + response_matrix.col, response_matrix.data
        )
        right_hand_side[fluid_heat_rows] += (
            coefficients["initial_rock_temperature"] - coefficients["history_term"]
        )
    system_matrix = sp.csc_matrix(
        (np.concatenate(value_parts), (np.concatenate(row_parts), np.concatenate(col_parts))),
        shape=(n_unknowns, n_unknowns),
    )
    solution: FloatArray = spla.spsolve(system_matrix, right_hand_side)
    return solution
