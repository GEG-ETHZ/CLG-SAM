"""CLG-SAM: transient wellbore hydraulic-thermal simulator for closed-loop
(AGS) geothermal systems, coupled to a Slender-Body-Theory rock model with
a Rust computational engine (and a NumPy reference implementation).
"""

from importlib.metadata import version as _installed_version

# Set in engines/rust_engine/Cargo.toml, the one place for the version. Defined first:
# submodules import it.
__version__ = _installed_version("clg-sam")

from .backends import KernelOptions, get_backend
from .fluid_dynamics import SolverOptions, WellboreFluidSolver, friction_factor
from .geometry import (
    CoaxialWell,
    MultilateralULoop,
    WallLayer,
    WellSection,
    build_network,
    fan_lateral,
    minimum_curvature,
    resample_polyline,
    vertical_trajectory,
)
from .io import load_case, load_results, write_template
from .orchestrator import (
    BackendEngine,
    OperatingPeriod,
    SimulationConfig,
    SimulationResult,
    Simulator,
    run_simulation,
)
from .properties import ConstantProperties, FluidProperties
from .rock_sbt import RockProperties, SBTRockModel
from .workflow import CaseResult, run_case

__all__ = [
    "BackendEngine",
    "CaseResult",
    "CoaxialWell",
    "ConstantProperties",
    "FluidProperties",
    "KernelOptions",
    "MultilateralULoop",
    "OperatingPeriod",
    "RockProperties",
    "SBTRockModel",
    "SimulationConfig",
    "SimulationResult",
    "Simulator",
    "SolverOptions",
    "WallLayer",
    "WellSection",
    "WellboreFluidSolver",
    "build_network",
    "fan_lateral",
    "load_case",
    "load_results",
    "friction_factor",
    "get_backend",
    "minimum_curvature",
    "resample_polyline",
    "run_case",
    "run_simulation",
    "vertical_trajectory",
    "write_template",
]
