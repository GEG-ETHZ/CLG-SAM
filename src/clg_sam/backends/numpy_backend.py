"""Pure NumPy/SciPy reference implementation of the SBT engine contract.

It follows ``docs/ENGINE_SPEC.md`` step by step (same quadrature panels,
same point-source switch, same screening) using SciPy's ``erfc`` and serves
as the accuracy oracle for the compiled Rust engine. It is
vectorised over lags and quadrature points but loops over element pairs in
Python, so it is intended for verification and small problems.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import erfc

from .base import KernelOptions, ResponseTables, SBTBackend, SegmentArrays, interpolation_weights

NEGLIGIBLE_ERFC_ARGUMENT = 6.0
"""erfc(6) = 2.15e-17: a term erfc(x) with x at or above this is zero (3D field, finite-length correction)."""


def gauss_legendre(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre rule on [-1, 1] by the Golub-Welsch method.

    Same algorithm as the compiled engines: eigenvalues of the Legendre Jacobi
    matrix (off-diagonal k / sqrt(4k^2 - 1)) by cyclic Jacobi rotations
    (Golub & Van Loan, Alg. 8.5.2); weights 2 v_0^2.
    """
    jacobi = np.zeros((n_points, n_points))
    eigenvectors = np.eye(n_points)
    for k in range(1, n_points):
        jacobi[k - 1, k] = jacobi[k, k - 1] = k / math.sqrt(4.0 * k * k - 1.0)
    for _ in range(100):
        if np.sum(np.triu(jacobi, 1) ** 2) < 1e-32:
            break
        for p in range(n_points):
            for q in range(p + 1, n_points):
                off_diagonal = jacobi[p, q]
                if off_diagonal == 0.0:
                    continue
                cotangent_2 = (jacobi[q, q] - jacobi[p, p]) / (2.0 * off_diagonal)
                tangent = (
                    1.0 / (cotangent_2 + math.sqrt(1.0 + cotangent_2 * cotangent_2))
                    if cotangent_2 >= 0.0
                    else -1.0 / (-cotangent_2 + math.sqrt(1.0 + cotangent_2 * cotangent_2))
                )
                cosine = 1.0 / math.sqrt(1.0 + tangent * tangent)
                sine = tangent * cosine
                column_p, column_q = jacobi[:, p].copy(), jacobi[:, q].copy()
                jacobi[:, p], jacobi[:, q] = (
                    cosine * column_p - sine * column_q,
                    sine * column_p + cosine * column_q,
                )
                row_p, row_q = jacobi[p, :].copy(), jacobi[q, :].copy()
                jacobi[p, :], jacobi[q, :] = cosine * row_p - sine * row_q, sine * row_p + cosine * row_q
                vector_p, vector_q = eigenvectors[:, p].copy(), eigenvectors[:, q].copy()
                eigenvectors[:, p], eigenvectors[:, q] = (
                    cosine * vector_p - sine * vector_q,
                    sine * vector_p + cosine * vector_q,
                )
    nodes = np.diag(jacobi).copy()
    weights = 2.0 * eigenvectors[0, :] ** 2
    order = np.argsort(nodes)
    return nodes[order], weights[order]


def point_segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """Distance [m] from ``point`` to the segment from ``start`` to ``end``."""
    direction = end - start
    length_squared = float(direction @ direction)
    fraction = float((point - start) @ direction) / length_squared if length_squared > 0 else 0.0
    fraction = min(max(fraction, 0.0), 1.0)
    return float(np.linalg.norm(point - (start + fraction * direction)))


def cylinder_response(
    fourier: np.ndarray, log10_fourier_min: float, log10_step: float, table: np.ndarray
) -> np.ndarray:
    """Interpolate the tabulated cylinder-source response at Fourier numbers ``fourier``.

    The ``table`` is uniform in log10(Fo), starting at ``log10_fourier_min`` with spacing
    ``log10_step``. Below the table the response grows as sqrt(Fo); above it, it follows the
    line-source asymptote.
    """
    fourier = np.asarray(fourier, dtype=float)
    log10_fourier = np.log10(fourier)
    grid_position = (log10_fourier - log10_fourier_min) / log10_step
    n_points = table.shape[0]
    out = np.empty_like(fourier)
    below = grid_position <= 0
    above = grid_position >= n_points - 1
    inside = ~(below | above)
    out[below] = table[0] * np.sqrt(fourier[below] / 10.0**log10_fourier_min)
    log10_fourier_last = log10_fourier_min + (n_points - 1) * log10_step
    out[above] = table[-1] + (log10_fourier[above] - log10_fourier_last) * math.log(10.0) / (4 * math.pi)
    index = np.floor(grid_position[inside]).astype(int)
    fraction = grid_position[inside] - index
    out[inside] = table[index] * (1 - fraction) + table[index + 1] * fraction
    return out


def finite_length_correction(
    length: float,
    diffusivity: float,
    conductivity: float,
    times: NDArray[np.float64] | float,
    gauss_rule: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Finite-length correction [m K / W] of a segment's self response at ``times``.

    ``gauss_rule`` is a Gauss-Legendre rule (nodes, weights) on [-1, 1].
    """
    times = np.atleast_1d(np.asarray(times, dtype=float))
    out = np.zeros_like(times)
    gauss_nodes, gauss_weights = gauss_rule
    for index, time in enumerate(times):
        lower_limit = length / (4 * math.sqrt(diffusivity * time))
        if lower_limit >= NEGLIGIBLE_ERFC_ARGUMENT:
            continue
        log_lower, log_upper = math.log(lower_limit), math.log(NEGLIGIBLE_ERFC_ARGUMENT)
        n_panels = max(math.ceil(log_upper - log_lower), 1)
        panel_width = (log_upper - log_lower) / n_panels
        panel_starts = log_lower + np.arange(n_panels)[:, None] * panel_width
        log_points = panel_starts + 0.5 * panel_width * (gauss_nodes[None, :] + 1)
        out[index] = -np.sum(gauss_weights[None, :] * 0.5 * panel_width * erfc(np.exp(log_points))) / (
            2 * math.pi * conductivity
        )
    return out


def line_quadrature(
    point: NDArray[np.float64],
    start: NDArray[np.float64],
    end: NDArray[np.float64],
    regularization_radius: float,
    sign: float,
    conductivity: float,
    gauss_rule: tuple[NDArray[np.float64], NDArray[np.float64]],
    options: KernelOptions,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(distances, coefficients) with F(t) = sum coefficients erfc(distances beta)."""
    length = float(np.linalg.norm(end - start))
    prefactor = sign / (4 * math.pi * conductivity)
    regularization_squared = regularization_radius * regularization_radius
    centre_distance = math.sqrt(float(np.sum((point - 0.5 * (start + end)) ** 2)) + regularization_squared)
    if centre_distance > options.point_source_ratio * length:
        return np.array([centre_distance]), np.array([prefactor * length / centre_distance])
    min_distance = math.sqrt(point_segment_distance(point, start, end) ** 2 + regularization_squared)
    n_panels = min(max(math.ceil(length / min_distance), 1), options.max_panels)
    panel_length = length / n_panels
    direction = (end - start) / length
    gauss_nodes, gauss_weights = gauss_rule
    arc_positions = ((np.arange(n_panels)[:, None] + 0.5 * (gauss_nodes[None, :] + 1)) * panel_length).ravel()
    quadrature_points = start[None, :] + arc_positions[:, None] * direction[None, :]
    distances: NDArray[np.float64] = np.sqrt(
        np.sum((point[None, :] - quadrature_points) ** 2, axis=1) + regularization_squared
    )
    coefficients = prefactor * np.tile(gauss_weights, n_panels) * 0.5 * panel_length / distances
    return distances, coefficients


def _mirror(point: NDArray[np.float64]) -> NDArray[np.float64]:
    out: NDArray[np.float64] = point * np.array([1.0, 1.0, -1.0])
    return out


def _step_response(
    distances: NDArray[np.float64],
    coefficients: NDArray[np.float64],
    inverse_diffusion_length: NDArray[np.float64] | float,
) -> NDArray[np.float64]:
    inverse_diffusion_length = np.atleast_1d(inverse_diffusion_length)
    out: NDArray[np.float64] = erfc(np.outer(inverse_diffusion_length, distances)) @ coefficients
    return out


def _step_response_skipping_negligible(
    distances: NDArray[np.float64],
    coefficients: NDArray[np.float64],
    inverse_diffusion_lengths: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Step responses like :func:`_step_response`, with every term whose argument
    ``distance * beta`` reaches ``NEGLIGIBLE_ERFC_ARGUMENT`` taken as zero (3D field only).
    """
    arguments = np.outer(inverse_diffusion_lengths, distances)
    # boolean indexing: SciPy's erfc(..., where=...) returned wrong values (SciPy 1.17)
    complementary_error = np.zeros_like(arguments)
    relevant = arguments < NEGLIGIBLE_ERFC_ARGUMENT
    complementary_error[relevant] = erfc(arguments[relevant])
    out: NDArray[np.float64] = complementary_error @ coefficients
    return out


class NumpyBackend(SBTBackend):
    """SBT backend in pure NumPy/SciPy, the accuracy reference for the Rust engine."""

    name = "NumPy"

    def info(self) -> dict[str, Any]:
        """Backend name, thread count and erfc source."""
        return {"name": self.name, "threads": 1, "erfc": "scipy.special"}

    def build_response_tables(  # noqa: C901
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
        """Step-response tables computed in NumPy (see :meth:`SBTBackend.build_response_tables`)."""
        n_elements = segments.n_segments
        gauss_rule = gauss_legendre(options.gauss_points)
        gauss_rule_8 = gauss_legendre(8)
        times = np.ascontiguousarray(times, dtype=np.float64)
        inverse_diffusion_lengths = 1.0 / (2 * np.sqrt(diffusivity * times))
        max_time = float(times[-1])
        min_inverse_diffusion_length = 1.0 / (2 * math.sqrt(diffusivity * max_time))
        midpoints, lengths = segments.midpoint, segments.length

        self_step_response = np.zeros((n_elements, times.size))
        self_response_at_max_time = np.zeros(n_elements)
        for i in range(n_elements):
            radius = segments.radius[i]
            response = (
                cylinder_response(
                    diffusivity * times / radius**2,
                    self_table_log10_fourier_min,
                    self_table_log10_step,
                    self_table_response,
                )
                / conductivity
            )
            response += finite_length_correction(lengths[i], diffusivity, conductivity, times, gauss_rule_8)
            if options.image:
                distances, coefficients = line_quadrature(
                    midpoints[i],
                    _mirror(segments.start[i]),
                    _mirror(segments.end[i]),
                    radius,
                    options.image_sign,
                    conductivity,
                    gauss_rule,
                    options,
                )
                response += _step_response(distances, coefficients, inverse_diffusion_lengths)
            self_response_at_max_time[i] = (
                cylinder_response(
                    np.array([diffusivity * max_time / radius**2]),
                    self_table_log10_fourier_min,
                    self_table_log10_step,
                    self_table_response,
                )[0]
                / conductivity
                + finite_length_correction(lengths[i], diffusivity, conductivity, max_time, gauss_rule_8)[0]
            )
            self_step_response[i] = response

        columns_by_row = []
        for i in range(n_elements):
            threshold = options.screening_tolerance * self_response_at_max_time[i]
            receiver_radius = segments.radius[i]
            columns = []
            for j in range(n_elements):
                if j == i:
                    continue
                min_distance = math.sqrt(
                    point_segment_distance(midpoints[i], segments.start[j], segments.end[j]) ** 2
                    + receiver_radius * receiver_radius
                )
                upper_bound = (
                    lengths[j]
                    * math.erfc(min_distance * min_inverse_diffusion_length)
                    / (4 * math.pi * conductivity * min_distance)
                )
                if upper_bound < threshold:
                    continue
                distances, coefficients = line_quadrature(
                    midpoints[i],
                    segments.start[j],
                    segments.end[j],
                    receiver_radius,
                    1.0,
                    conductivity,
                    gauss_rule,
                    options,
                )
                if _step_response(distances, coefficients, min_inverse_diffusion_length)[0] >= threshold:
                    columns.append(j)
            columns_by_row.append(columns)
        pair_row_offsets = np.zeros(n_elements + 1, dtype=np.int64)
        pair_row_offsets[1:] = np.cumsum([len(columns) for columns in columns_by_row])
        pair_columns = np.array([j for columns in columns_by_row for j in columns], dtype=np.int64)
        pair_step_response = np.zeros((pair_columns.size, times.size))
        pair = 0
        for i in range(n_elements):
            receiver_radius = segments.radius[i]
            for j in columns_by_row[i]:
                distances, coefficients = line_quadrature(
                    midpoints[i],
                    segments.start[j],
                    segments.end[j],
                    receiver_radius,
                    1.0,
                    conductivity,
                    gauss_rule,
                    options,
                )
                if options.image:
                    mirror_distances, mirror_coefficients = line_quadrature(
                        midpoints[i],
                        _mirror(segments.start[j]),
                        _mirror(segments.end[j]),
                        receiver_radius,
                        options.image_sign,
                        conductivity,
                        gauss_rule,
                        options,
                    )
                    distances = np.concatenate([distances, mirror_distances])
                    coefficients = np.concatenate([coefficients, mirror_coefficients])
                pair_step_response[pair] = _step_response(distances, coefficients, inverse_diffusion_lengths)
                pair += 1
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
        """History term [K] computed in NumPy (see :meth:`SBTBackend.history`)."""
        n_elements = tables.n_elements
        block_bounds = np.asarray(block_bounds, dtype=np.float64)
        heat_flux_steps = np.diff(
            np.asarray(block_heat_flux, dtype=np.float64), axis=0, prepend=0.0, append=0.0
        )  # [nb + 1, N] step changes
        grid_index, grid_weights = interpolation_weights(current_time - block_bounds, tables.times)
        # step changes of every element spread onto the time grid by the interpolation weights:
        # grid_heat_steps[j, g] = sum_k heat_flux_steps[k, j] grid_weights[k, c] at g = grid_index[k, c]
        grid_heat_steps = np.zeros((n_elements, tables.times.size))
        for stencil in range(4):
            np.add.at(
                grid_heat_steps.T,
                grid_index[:, stencil],
                heat_flux_steps * grid_weights[:, stencil : stencil + 1],
            )
        history: NDArray[np.float64] = np.einsum("ig,ig->i", tables.self_step_response, grid_heat_steps)
        if tables.n_pairs:
            pair_contribution = np.einsum(
                "pg,pg->p", tables.pair_step_response, grid_heat_steps[tables.pair_columns]
            )
            history += np.bincount(tables.pair_rows(), weights=pair_contribution, minlength=n_elements)
        return history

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
        """Rock temperature change [K] computed in NumPy (see :meth:`SBTBackend.rock_temperature_change`)."""
        points = np.asarray(points, dtype=float)
        block_start_times = np.asarray(block_start_times, dtype=float)
        gauss_rule = gauss_legendre(options.gauss_points)
        cutoff_distance = (
            NEGLIGIBLE_ERFC_ARGUMENT
            * 2.0
            * math.sqrt(diffusivity * (evaluation_time - float(block_start_times.min())))
            if block_start_times.size
            else 0.0
        )
        inverse_diffusion_lengths = 1.0 / (2 * np.sqrt(diffusivity * (evaluation_time - block_start_times)))
        heat_flux_steps = np.diff(block_heat_flux, axis=1, prepend=0.0)
        out = np.zeros(points.shape[0])
        for point_index, point in enumerate(points):
            temperature_change = 0.0
            for j in range(segments.n_segments):
                if point_segment_distance(point, segments.start[j], segments.end[j]) > cutoff_distance:
                    continue
                distances, coefficients = line_quadrature(
                    point,
                    segments.start[j],
                    segments.end[j],
                    segments.radius[j],
                    1.0,
                    conductivity,
                    gauss_rule,
                    options,
                )
                if options.image:
                    mirror_distances, mirror_coefficients = line_quadrature(
                        point,
                        _mirror(segments.start[j]),
                        _mirror(segments.end[j]),
                        segments.radius[j],
                        options.image_sign,
                        conductivity,
                        gauss_rule,
                        options,
                    )
                    distances = np.concatenate([distances, mirror_distances])
                    coefficients = np.concatenate([coefficients, mirror_coefficients])
                nonzero = heat_flux_steps[j] != 0.0
                if np.any(nonzero):
                    temperature_change -= float(
                        heat_flux_steps[j, nonzero]
                        @ _step_response_skipping_negligible(
                            distances, coefficients, inverse_diffusion_lengths[nonzero]
                        )
                    )
            out[point_index] = temperature_change
        return out
