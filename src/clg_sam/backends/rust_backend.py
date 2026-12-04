"""Rust backend: the PyO3 extension ``clg_sam._rust_engine``, built into the clg-sam package by maturin.

Arrays are handed to Rust as C-contiguous NumPy buffers that Rust borrows
in place (zero copy); returned tables are Rust ``Vec``s moved into NumPy.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .base import KernelOptions, ResponseTables, SBTBackend, SegmentArrays

ENGINE_NOT_BUILT = (
    "The Rust engine is missing from this installation of clg-sam. Reinstall clg-sam; in a clone\n"
    'of the repository, run `uv sync` with a Rust toolchain installed. Or set engines: ["NumPy"]\n'
    "under simulation in the input file."
)


class RustBackend(SBTBackend):
    """SBT backend running in the compiled Rust engine."""

    name = "Rust"

    def __init__(self) -> None:
        """Import the Rust extension.

        Raises:
            ImportError: If the Rust engine is not built.
        """
        try:
            import clg_sam._rust_engine as engine
        except ImportError as exc:  # pragma: no cover - depends on local build
            raise ImportError(ENGINE_NOT_BUILT) from exc
        self._engine = engine

    def info(self) -> dict[str, Any]:
        """Engine details reported by the Rust extension."""
        return dict(self._engine.engine_info())

    def build_response_tables(
        self,
        segments: SegmentArrays,
        diffusivity: float,
        conductivity: float,
        self_table_log10_fourier_min: float,
        self_table_log10_step: float,
        self_table_response: NDArray[np.float64],
        times: NDArray[np.float64],
        options: KernelOptions,
    ) -> ResponseTables:
        """Step-response tables computed by the Rust engine (see :meth:`SBTBackend.build_response_tables`)."""
        times = np.ascontiguousarray(times, dtype=np.float64)
        # the kernel options are passed by position, in the order of the Rust signature
        self_step_response, pair_row_offsets, pair_columns, pair_step_response = (
            self._engine.build_response_tables(
                segments.start,
                segments.end,
                segments.radius,
                float(diffusivity),
                float(conductivity),
                float(self_table_log10_fourier_min),
                float(self_table_log10_step),
                np.ascontiguousarray(self_table_response, dtype=np.float64),
                times,
                options.gauss_points,
                options.point_source_ratio,
                options.max_panels,
                options.image,
                options.screening_tolerance,
                options.image_sign,
            )
        )
        return ResponseTables(
            times=times,
            self_step_response=self_step_response,
            pair_row_offsets=pair_row_offsets,
            pair_columns=pair_columns,
            pair_step_response=pair_step_response,
        )

    def history(
        self,
        tables: ResponseTables,
        block_bounds: NDArray[np.float64],
        block_heat_flux: NDArray[np.float64],
        current_time: float,
    ) -> NDArray[np.float64]:
        """History term [K] computed by the Rust engine (see :meth:`SBTBackend.history`)."""
        out: NDArray[np.float64] = self._engine.history_blocks(
            tables.times,
            tables.self_step_response,
            tables.pair_row_offsets,
            tables.pair_columns,
            tables.pair_step_response,
            np.ascontiguousarray(block_bounds, dtype=np.float64),
            np.ascontiguousarray(block_heat_flux, dtype=np.float64),
            float(current_time),
        )
        return out

    def merge_blocks(
        self,
        block_bounds: NDArray[np.float64],
        block_heat_flux: NDArray[np.float64],
        n_blocks: int,
        current_time: float,
        merge_ratio: float,
    ) -> int:
        """Merge old history blocks in place in the Rust engine; returns the new block count."""
        return int(
            self._engine.merge_blocks(
                block_bounds, block_heat_flux, int(n_blocks), float(current_time), float(merge_ratio)
            )
        )

    def rock_temperature_change(
        self,
        points: NDArray[np.float64],
        segments: SegmentArrays,
        diffusivity: float,
        conductivity: float,
        block_start_times: NDArray[np.float64],
        block_heat_flux: NDArray[np.float64],
        evaluation_time: float,
        options: KernelOptions,
    ) -> NDArray[np.float64]:
        """Rock temperature change [K] computed by the Rust engine.

        See :meth:`SBTBackend.rock_temperature_change`.
        """
        # the kernel options are passed by position, in the order of the Rust signature
        out: NDArray[np.float64] = self._engine.rock_temperature_change(
            np.ascontiguousarray(points, dtype=np.float64),
            segments.start,
            segments.end,
            segments.radius,
            float(diffusivity),
            float(conductivity),
            np.ascontiguousarray(block_start_times, dtype=np.float64),
            np.ascontiguousarray(block_heat_flux, dtype=np.float64),
            float(evaluation_time),
            options.gauss_points,
            options.point_source_ratio,
            options.max_panels,
            options.image,
            options.image_sign,
        )
        return out


class RustWellbore:
    """Wellbore energy + rock system: assembly and sparse LU solve in the Rust engine (faer)."""

    def __init__(self) -> None:
        """Import the Rust extension.

        Raises:
            ImportError: If the Rust engine is not built.
        """
        try:
            import clg_sam._rust_engine as engine
        except ImportError as exc:  # pragma: no cover - depends on local build
            raise ImportError(ENGINE_NOT_BUILT) from exc
        self._engine = engine

    def solve_energy(self, system: dict[str, Any], coefficients: dict[str, Any]) -> NDArray[np.float64]:
        """Assemble and solve one time step of the energy system in the Rust engine.

        The arrays are passed by position, in the order of the Rust signature.

        Args:
            system: Structure of the system (indices, offsets and sizes), fixed for a run.
            coefficients: Coefficients and old values of the current time step.

        Returns:
            The solution vector of the energy system.
        """
        out: NDArray[np.float64] = self._engine.solve_energy(
            system["node_unknown_index"],
            system["cell_upstream_node"],
            system["cell_downstream_node"],
            system["rock_element_cell"],
            system["pair_annulus_cell"],
            system["pair_tube_cell"],
            system["mixing_node"],
            system["mixing_offsets"],
            system["mixing_inflow_nodes"],
            system["n_node_unknowns"],
            system["n_unknowns"],
            system["solid_temperature_offset"],
            system["rock_face_heat_offset"],
            system["tube_wall_temperature_offset"],
            system["rock_layers_store_heat"],
            system["tube_wall_stores_heat"],
            coefficients["fluid_storage_coefficient"],
            coefficients["cell_mass_flow"],
            coefficients["exchange_weight"],
            coefficients["cell_right_hand_side"],
            coefficients["cell_length"],
            coefficients["temperature_enthalpy_slope"],
            coefficients["temperature_intercept"],
            coefficients["mixing_weights"],
            coefficients["fluid_side_resistance"],
            coefficients["rock_side_resistance"],
            coefficients["solid_capacity_rate"],
            coefficients["solid_temperature_old"],
            coefficients["annulus_conductance"],
            coefficients["tube_conductance"],
            coefficients["tube_wall_capacity_rate"],
            coefficients["tube_wall_temperature_old"],
            coefficients["response_matrix_indptr"],
            coefficients["response_matrix_indices"],
            coefficients["response_matrix_values"],
            coefficients["initial_rock_temperature"],
            coefficients["history_term"],
            coefficients["inlet_temperature"],
            coefficients["inlet_enthalpy"],
        )
        return out
