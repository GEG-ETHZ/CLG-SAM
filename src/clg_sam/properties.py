"""Thermophysical properties of the working fluid (CoolProp).

Properties are re-evaluated at every node and every non-linear iteration from
the local pressure and temperature. Two CoolProp back-ends are useful:

* ``"HEOS"``: the full Helmholtz-energy equations of state (IAPWS-95 for
  water, Span-Wagner for CO2) and the reference transport correlations;
  exact but ~10-70 us per state.
* ``"BICUBIC&HEOS"`` (default): CoolProp's own bicubic tables generated
  from HEOS (cached in ``~/.CoolProp/Tables``); ~0.5 us per state and smooth
  across the pseudo-critical line of sCO2.

Any state the tabular back-end cannot resolve is retried with HEOS.
:class:`ConstantProperties` provides an incompressible fluid for
verification against analytical solutions and the reference SBT v1 model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

try:
    import CoolProp.CoolProp as CP  # noqa: N817 (the usual CoolProp alias)
except ImportError as exc:  # pragma: no cover
    raise ImportError("CoolProp is required: pip install CoolProp") from exc

KELVIN = 273.15

_ALIASES = {"water": "Water", "h2o": "Water", "co2": "CO2", "sco2": "CO2", "carbondioxide": "CO2"}


def canonical_fluid(name: str) -> str:
    """CoolProp name of a fluid alias ("water", "sCO2", ...); unknown names are returned unchanged."""
    return _ALIASES.get(name.strip().lower().replace(" ", "").replace("-", ""), name)


@dataclass
class FluidState:
    """Node-wise fluid state (SI units, temperature in degC)."""

    pressure: np.ndarray  # [Pa]
    temperature: np.ndarray  # [degC]
    density: np.ndarray  # [kg/m^3]
    enthalpy: np.ndarray  # specific enthalpy [J/kg]
    heat_capacity: np.ndarray  # specific isobaric heat capacity [J/kg/K]
    viscosity: np.ndarray  # dynamic viscosity [Pa s]
    conductivity: np.ndarray  # thermal conductivity [W/m/K]

    @property
    def prandtl(self) -> NDArray[np.float64]:
        """Prandtl number cp mu / k [-]."""
        out: NDArray[np.float64] = self.heat_capacity * self.viscosity / self.conductivity
        return out


class FluidProperties:
    """CoolProp property evaluator for one pure fluid."""

    def __init__(self, fluid: str, backend: str = "BICUBIC&HEOS") -> None:
        """Create the CoolProp states for ``fluid`` with the CoolProp ``backend``."""
        self.fluid = canonical_fluid(fluid)
        self.backend = backend
        self._state = CP.AbstractState(backend, self.fluid)  # CoolProp state of the chosen backend
        # CoolProp state of the full HEOS equation of state (fallback and exact evaluations)
        self._heos_state = CP.AbstractState("HEOS", self.fluid) if backend != "HEOS" else self._state
        self.calls = 0
        # states closer than this to the saturation line are nudged into the single-phase region
        self.saturation_hits = 0

    def __repr__(self) -> str:
        """Fluid and CoolProp backend."""
        return f"FluidProperties({self.fluid!r}, backend={self.backend!r})"

    def pseudo_critical_temperature(self, pressure: ArrayLike) -> NDArray[np.float64]:
        """Temperature of the isobaric c_p maximum [degC] at ``pressure`` [Pa] above the critical pressure.

        NaN at or below the critical pressure. Tabulated once per fluid (c_p scan at 50 pressures
        between 1.002 and 6 times the critical pressure), then interpolated.
        """
        if not hasattr(self, "_pseudo_critical_table"):
            critical_pressure, critical_temperature = self.critical_point
            table_pressures = critical_pressure * np.geomspace(1.002, 6.0, 50)
            scan_temperatures = critical_temperature + np.linspace(0.05, 400.0, 1600)
            table_temperatures = np.empty(table_pressures.size)
            for i, table_pressure in enumerate(table_pressures):
                heat_capacity = self.state(
                    np.full(scan_temperatures.size, table_pressure), scan_temperatures
                ).heat_capacity
                table_temperatures[i] = scan_temperatures[int(np.argmax(heat_capacity))]
            # (pressures [Pa], pseudo-critical temperatures [degC]) of the c_p scan
            self._pseudo_critical_table = (table_pressures, table_temperatures)
        table_pressures, table_temperatures = self._pseudo_critical_table
        pressure = np.asarray(pressure, dtype=float)
        out: NDArray[np.float64] = np.where(
            pressure > table_pressures[0], np.interp(pressure, table_pressures, table_temperatures), np.nan
        )
        return out

    @property
    def critical_point(self) -> tuple[float, float]:
        """(critical pressure [Pa], critical temperature [degC])."""
        return self._heos_state.p_critical(), self._heos_state.T_critical() - KELVIN

    def two_phase(self, pressure: NDArray[np.float64], enthalpy: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Where the fluid is liquid and vapour together, from ``pressure`` [Pa] and ``enthalpy`` [J/kg].

        True between the enthalpies of saturated liquid and vapour. These are tabulated once per fluid
        at 400 temperatures from the triple to the critical point, closer together towards the critical
        point, and interpolated in log(pressure) (error below 0.5 kJ/kg for water and CO2).
        Temperatures that CoolProp cannot resolve (some refrigerant blends, near the critical point)
        are left out.
        """
        out = np.zeros(pressure.shape, dtype=bool)
        below_critical = pressure < self._heos_state.p_critical()
        if not below_critical.any():
            return out
        if not hasattr(self, "_saturation_table"):
            state = self._heos_state
            critical_temperature = state.T_critical()
            lowest_temperature = max(state.Ttriple(), state.Tmin())
            distance = np.linspace(1.0, 0.0, 400, endpoint=False) ** 3
            rows = []
            for temperature in critical_temperature - (critical_temperature - lowest_temperature) * distance:
                try:
                    state.update(CP.QT_INPUTS, 0.0, temperature)
                    saturation_pressure, liquid_enthalpy = state.p(), state.hmass()
                    state.update(CP.QT_INPUTS, 1.0, temperature)
                except ValueError:
                    continue
                rows.append((math.log(saturation_pressure), liquid_enthalpy, state.hmass()))
            # log of the saturation pressure [Pa], enthalpy of saturated liquid and vapour [J/kg]
            self._saturation_table = np.array(rows).T
        log_pressure, liquid, vapour = self._saturation_table
        log_point_pressure, point_enthalpy = np.log(pressure[below_critical]), enthalpy[below_critical]
        out[below_critical] = (
            (log_point_pressure >= log_pressure[0])  # no liquid below the triple pressure
            & (point_enthalpy > np.interp(log_point_pressure, log_pressure, liquid))
            & (point_enthalpy < np.interp(log_point_pressure, log_pressure, vapour))
        )
        return out

    def _update_from_temperature(
        self, pressure: float, temperature_kelvin: float
    ) -> Any:  # a CoolProp AbstractState
        try:
            self._state.update(CP.PT_INPUTS, pressure, temperature_kelvin)
            return self._state
        except ValueError:
            pass
        try:
            self._heos_state.update(CP.PT_INPUTS, pressure, temperature_kelvin)
            return self._heos_state
        except ValueError:
            # (p, T) on the saturation curve is degenerate for a pure fluid: the
            # model is single-phase, so take the nearest single-phase state.
            self.saturation_hits += 1
            for temperature_offset in (1e-3, -1e-3, 1e-2, -1e-2, 0.1, -0.1):
                try:
                    self._heos_state.update(CP.PT_INPUTS, pressure, temperature_kelvin + temperature_offset)
                    return self._heos_state
                except ValueError:
                    continue
            raise

    def state(self, pressure: np.ndarray, temperature: np.ndarray) -> FluidState:
        """Evaluate the fluid state at ``pressure`` [Pa] and ``temperature`` [degC]."""
        pressure = np.asarray(pressure, dtype=float)
        temperature = np.asarray(temperature, dtype=float)
        n_points = pressure.size
        out = np.empty((5, n_points))
        for i, (point_pressure, point_temperature) in enumerate(zip(pressure.ravel(), temperature.ravel())):
            coolprop_state = self._update_from_temperature(point_pressure, point_temperature + KELVIN)
            out[0, i] = coolprop_state.rhomass()
            out[1, i] = coolprop_state.hmass()
            out[2, i] = coolprop_state.cpmass()
            out[3, i] = coolprop_state.viscosity()
            out[4, i] = coolprop_state.conductivity()
        self.calls += n_points
        shape = pressure.shape
        return FluidState(pressure.copy(), temperature.copy(), *(row.reshape(shape) for row in out))

    def _update_from_enthalpy(self, pressure: float, enthalpy: float) -> Any:  # a CoolProp AbstractState
        try:
            self._state.update(CP.HmassP_INPUTS, enthalpy, pressure)
            return self._state
        except ValueError:
            self._heos_state.update(CP.HmassP_INPUTS, enthalpy, pressure)
            return self._heos_state

    @staticmethod
    def _viscosity_and_conductivity(
        coolprop_state: Any,  # a CoolProp AbstractState
        pressure: float,
    ) -> tuple[float, float]:
        """Dynamic viscosity [Pa s] and thermal conductivity [W/m/K] of ``coolprop_state``.

        Liquid and vapour together have neither, and CoolProp raises an error for them since 8.1.0.
        The values of saturated liquid and vapour at ``pressure`` [Pa] are then weighted by mass
        fraction, the viscosity as 1/viscosity (McAdams et al. 1942), like CoolProp's tables did before.
        This changes ``coolprop_state``: read its other properties first.
        """
        vapour_fraction = coolprop_state.Q()  # outside 0 to 1 for a single phase
        if not 0.0 < vapour_fraction < 1.0:
            return coolprop_state.viscosity(), coolprop_state.conductivity()
        coolprop_state.update(CP.PQ_INPUTS, pressure, 0.0)
        liquid = coolprop_state.viscosity(), coolprop_state.conductivity()
        coolprop_state.update(CP.PQ_INPUTS, pressure, 1.0)
        vapour = coolprop_state.viscosity(), coolprop_state.conductivity()
        return (
            1.0 / ((1.0 - vapour_fraction) / liquid[0] + vapour_fraction / vapour[0]),
            (1.0 - vapour_fraction) * liquid[1] + vapour_fraction * vapour[1],
        )

    def state_from_enthalpy(self, pressure: np.ndarray, enthalpy: np.ndarray) -> FluidState:
        """State from pressure [Pa] and specific enthalpy [J/kg]: the solver's primary variables.

        Using (p, h) for every property evaluation keeps the conserved variable
        and the property tables mutually consistent (CoolProp's tabulated
        (p, T) and (p, h) surfaces differ by up to kJ/kg near the
        pseudo-critical line of CO2).
        """
        pressure = np.asarray(pressure, dtype=float)
        enthalpy = np.asarray(enthalpy, dtype=float)
        n_points = pressure.size
        out = np.empty((5, n_points))
        for i, (point_pressure, point_enthalpy) in enumerate(zip(pressure.ravel(), enthalpy.ravel())):
            coolprop_state = self._update_from_enthalpy(point_pressure, point_enthalpy)
            out[0, i] = coolprop_state.T() - KELVIN
            out[1, i] = coolprop_state.rhomass()
            out[2, i] = coolprop_state.cpmass()
            out[3, i], out[4, i] = self._viscosity_and_conductivity(coolprop_state, point_pressure)
        self.calls += n_points
        shape = pressure.shape
        return FluidState(
            pressure.copy(),
            out[0].reshape(shape),
            out[1].reshape(shape),
            enthalpy.copy(),
            out[2].reshape(shape),
            out[3].reshape(shape),
            out[4].reshape(shape),
        )

    def enthalpy(self, pressure: np.ndarray, temperature: np.ndarray, exact: bool = True) -> np.ndarray:
        """Specific enthalpy [J/kg] at ``pressure`` [Pa] and ``temperature`` [degC].

        ``exact`` uses the full HEOS equation of state; it is meant for boundary and initial values.
        """
        pressure = np.asarray(pressure, dtype=float)
        temperature = np.asarray(temperature, dtype=float)
        out = np.empty(pressure.size)
        for i, (point_pressure, point_temperature) in enumerate(zip(pressure.ravel(), temperature.ravel())):
            if exact:
                try:
                    self._heos_state.update(CP.PT_INPUTS, point_pressure, point_temperature + KELVIN)
                    out[i] = self._heos_state.hmass()
                    continue
                except ValueError:
                    pass
            out[i] = self._update_from_temperature(point_pressure, point_temperature + KELVIN).hmass()
        self.calls += pressure.size
        return out.reshape(pressure.shape)

    def density(self, pressure: np.ndarray, temperature: np.ndarray) -> np.ndarray:
        """Density [kg/m^3] at ``pressure`` [Pa] and ``temperature`` [degC]."""
        pressure = np.asarray(pressure, dtype=float)
        temperature = np.asarray(temperature, dtype=float)
        out = np.empty(pressure.size)
        for i, (point_pressure, point_temperature) in enumerate(zip(pressure.ravel(), temperature.ravel())):
            out[i] = self._update_from_temperature(point_pressure, point_temperature + KELVIN).rhomass()
        self.calls += pressure.size
        return out.reshape(pressure.shape)

    @property
    def temperature_bounds(self) -> tuple[float, float]:
        """Valid temperature range of the equation of state [degC]."""
        return self._heos_state.Tmin() - KELVIN + 0.5, self._heos_state.Tmax() - KELVIN - 1.0

    def temperature_from_enthalpy(self, pressure: np.ndarray, enthalpy: np.ndarray) -> np.ndarray:
        """Temperature [degC] from pressure and enthalpy; NaN where neither back-end can resolve the state."""
        pressure = np.asarray(pressure, dtype=float)
        enthalpy = np.asarray(enthalpy, dtype=float)
        out = np.empty(pressure.size)
        for i, (point_pressure, point_enthalpy) in enumerate(zip(pressure.ravel(), enthalpy.ravel())):
            try:
                self._state.update(CP.HmassP_INPUTS, point_enthalpy, point_pressure)
                out[i] = self._state.T()
            except ValueError:
                try:
                    self._heos_state.update(CP.HmassP_INPUTS, point_enthalpy, point_pressure)
                    out[i] = self._heos_state.T()
                except ValueError:
                    out[i] = np.nan
        self.calls += pressure.size
        return out.reshape(pressure.shape) - KELVIN


class ConstantProperties:
    """Incompressible fluid with constant properties.

    Enthalpy is h = cp (T - 0 degC) + p / rho, so the energy equation keeps
    its exact form (frictional heating appears through the pressure term).
    """

    def __init__(
        self,
        density: float = 1000.0,
        heat_capacity: float = 4200.0,
        viscosity: float = 6e-4,
        conductivity: float = 0.667,
        name: str = "constant",
    ) -> None:
        """Set the density [kg/m^3], heat capacity [J/kg/K], viscosity [Pa s] and conductivity [W/m/K]."""
        self.density_value, self.heat_capacity, self.viscosity, self.conductivity = (
            density,
            heat_capacity,
            viscosity,
            conductivity,
        )
        self.fluid = name
        self.backend = "constant"
        self.calls = 0

    def __repr__(self) -> str:
        """Property values."""
        return (
            f"ConstantProperties(density={self.density_value}, heat_capacity={self.heat_capacity}, "
            f"viscosity={self.viscosity}, conductivity={self.conductivity})"
        )

    @property
    def critical_point(self) -> tuple[float, float]:
        """(NaN, NaN): an incompressible fluid has no critical point."""
        return float("nan"), float("nan")

    def two_phase(
        self,
        pressure: NDArray[np.float64],
        enthalpy: NDArray[np.float64],  # noqa: ARG002 (FluidProperties interface)
    ) -> NDArray[np.bool_]:
        """False everywhere: an incompressible fluid does not boil."""
        return np.zeros(pressure.shape, dtype=bool)

    @property
    def temperature_bounds(self) -> tuple[float, float]:
        """No temperature limits: (-inf, inf)."""
        return -np.inf, np.inf

    def state(self, pressure: ArrayLike, temperature: ArrayLike) -> FluidState:
        """Fluid state at ``pressure`` [Pa] and ``temperature`` [degC]."""
        pressure = np.asarray(pressure, dtype=float)
        temperature = np.asarray(temperature, dtype=float)
        ones = np.ones_like(pressure)
        return FluidState(
            pressure.copy(),
            temperature.copy(),
            self.density_value * ones,
            self.enthalpy(pressure, temperature),
            self.heat_capacity * ones,
            self.viscosity * ones,
            self.conductivity * ones,
        )

    def enthalpy(
        self,
        pressure: ArrayLike,
        temperature: ArrayLike,
        exact: bool = True,  # noqa: ARG002 (FluidProperties interface)
    ) -> NDArray[np.float64]:
        """Enthalpy cp T + p / rho [J/kg] at ``temperature`` [degC]."""
        out: NDArray[np.float64] = (
            self.heat_capacity * np.asarray(temperature, dtype=float)
            + np.asarray(pressure, dtype=float) / self.density_value
        )
        return out

    def state_from_enthalpy(self, pressure: ArrayLike, enthalpy: ArrayLike) -> FluidState:
        """Fluid state at ``pressure`` [Pa] and specific ``enthalpy`` [J/kg]."""
        return self.state(pressure, self.temperature_from_enthalpy(pressure, enthalpy))

    def density(self, pressure: ArrayLike, temperature: ArrayLike) -> NDArray[np.float64]:  # noqa: ARG002 (FluidProperties interface)
        """Constant density [kg/m^3], shaped like ``pressure``."""
        out: NDArray[np.float64] = self.density_value * np.ones_like(np.asarray(pressure, dtype=float))
        return out

    def temperature_from_enthalpy(self, pressure: ArrayLike, enthalpy: ArrayLike) -> NDArray[np.float64]:
        """Temperature [degC] from pressure [Pa] and enthalpy [J/kg]."""
        out: NDArray[np.float64] = (
            np.asarray(enthalpy, dtype=float) - np.asarray(pressure, dtype=float) / self.density_value
        ) / self.heat_capacity
        return out


_CACHE: dict[tuple[str, str], FluidProperties] = {}


def make_properties(
    fluid: str | FluidProperties | ConstantProperties, backend: str = "BICUBIC&HEOS"
) -> FluidProperties | ConstantProperties:
    """Factory accepting a fluid name or a property object; CoolProp evaluators are cached."""
    if isinstance(fluid, (FluidProperties, ConstantProperties)):
        return fluid
    key = (canonical_fluid(fluid), backend)
    if key not in _CACHE:
        _CACHE[key] = FluidProperties(fluid, backend)
    return _CACHE[key]
