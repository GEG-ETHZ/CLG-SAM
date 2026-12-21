"""SBT engines: analytical checks of the Green's functions, Rust / NumPy agreement.

Also covers time stepping and merging of history blocks.
"""

import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.special import erfc, exp1

from clg_sam.backends import KernelOptions, SegmentArrays, get_backend
from clg_sam.rock_sbt import (
    RockProperties,
    SBTRockModel,
    cylinder_table,
    interpolation_weights,
    merge_blocks,
    time_grid,
)

ENGINES = ["NumPy", "Rust"]
CylinderTable = tuple[float, float, NDArray[np.float64]]  # (log10 Fourier min, log10 step, response values)
DIFFUSIVITY, CONDUCTIVITY = 1.15e-6, 2.8


@pytest.fixture(scope="module")
def cylinder_response() -> CylinderTable:
    return cylinder_table()


@pytest.fixture(scope="module")
def branched() -> SegmentArrays:
    polylines = [np.array([[0, 0, -z] for z in np.linspace(0, 1500, 16)], dtype=float)]
    for side in (+1, -1):
        x = np.linspace(0, 1200, 13)
        polylines.append(np.c_[x, side * (25 * np.sin(np.pi * x / 1200) + 3), np.full_like(x, -1500)])
    segment_starts = np.vstack([polyline[:-1] for polyline in polylines])
    segment_ends = np.vstack([polyline[1:] for polyline in polylines])
    return SegmentArrays(segment_starts, segment_ends, np.full(len(segment_starts), 0.1))


def test_cylinder_table_limits(cylinder_response: CylinderTable) -> None:
    log10_fourier_min, log10_fourier_step, response = cylinder_response
    fourier = 10 ** (log10_fourier_min + log10_fourier_step * np.arange(response.size))
    large_fourier = fourier > 1e4
    np.testing.assert_allclose(
        response[large_fourier], exp1(1 / (4 * fourier[large_fourier])) / (4 * np.pi), rtol=2e-4
    )
    small_fourier = fourier < 1e-5
    np.testing.assert_allclose(
        response[small_fourier], np.sqrt(fourier[small_fourier] / np.pi) / np.pi, rtol=2e-2
    )


@pytest.mark.parametrize("name", ENGINES)
def test_self_response_vs_independent_quadrature(name: str, cylinder_response: CylinderTable) -> None:
    """F_ii for a straight element vs scipy quad of the FLS midpoint integral (line-source regime)."""
    backend = get_backend(name)
    segment_length, radius = 50.0, 0.1
    segments = SegmentArrays(np.array([[0, 0, -1000.0]]), np.array([[0, 0, -1050.0]]), np.array([radius]))
    times = np.array([180.0, 720.0]) * 86400.0
    tables = backend.build_response_tables(
        segments,
        DIFFUSIVITY,
        CONDUCTIVITY,
        *cylinder_response,
        times,
        KernelOptions(surface="none", screening_tolerance=0),
    )
    for grid_index, elapsed_time in enumerate(times):
        inverse_length = 1 / (2 * math.sqrt(DIFFUSIVITY * elapsed_time))
        finite_line_source = (
            2
            * quad(
                lambda axial_offset: (
                    erfc(math.hypot(axial_offset, radius) * inverse_length) / math.hypot(axial_offset, radius)
                ),
                0,
                segment_length / 2,
                limit=200,
            )[0]
            / (4 * np.pi * CONDUCTIVITY)
        )
        assert tables.self_step_response[0, grid_index] == pytest.approx(finite_line_source, rel=5e-4)


@pytest.mark.parametrize("name", ENGINES)
def test_pair_response_vs_independent_quadrature(name: str, cylinder_response: CylinderTable) -> None:
    """Parallel offset segments: neighbour kernel vs scipy quad (incl. image source)."""
    backend = get_backend(name)
    segment_starts = np.array([[0, 0, -100.0], [0, 8.0, -100.0]])
    segment_ends = np.array([[0, 0, -150.0], [0, 8.0, -150.0]])
    segments = SegmentArrays(segment_starts, segment_ends, np.array([0.1, 0.1]))
    elapsed_time = 120 * 86400.0
    tables = backend.build_response_tables(
        segments,
        DIFFUSIVITY,
        CONDUCTIVITY,
        *cylinder_response,
        np.array([elapsed_time]),
        KernelOptions(screening_tolerance=0),
    )
    assert tables.n_pairs == 2
    inverse_length = 1 / (2 * math.sqrt(DIFFUSIVITY * elapsed_time))
    point = np.array([0, 0, -125.0])

    def kernel(source_z: float) -> Any:
        distance = math.sqrt(8.0**2 + (point[2] - source_z) ** 2 + 0.01)
        image_distance = math.sqrt(8.0**2 + (point[2] + source_z) ** 2 + 0.01)
        return (
            erfc(distance * inverse_length) / distance
            - erfc(image_distance * inverse_length) / image_distance
        )

    reference = quad(kernel, -150, -100, limit=200)[0] / (4 * np.pi * CONDUCTIVITY)
    assert tables.pair_step_response[0, 0] == pytest.approx(reference, rel=1e-6)


@pytest.mark.parametrize("name", ["Rust"])
def test_compiled_engines_match_numpy_reference(
    name: str, branched: SegmentArrays, cylinder_response: CylinderTable
) -> None:
    """Compiled engine tables, history and field agree with the NumPy reference."""
    backend = get_backend(name)
    reference = get_backend("NumPy")
    opts = KernelOptions(screening_tolerance=1e-9)
    times = time_grid(6 * 3600.0, 30 * 86400.0, 16)
    reference_tables = reference.build_response_tables(
        branched, DIFFUSIVITY, CONDUCTIVITY, *cylinder_response, times, opts
    )
    engine_tables = backend.build_response_tables(
        branched, DIFFUSIVITY, CONDUCTIVITY, *cylinder_response, times, opts
    )
    np.testing.assert_array_equal(engine_tables.pair_row_offsets, reference_tables.pair_row_offsets)
    np.testing.assert_array_equal(engine_tables.pair_columns, reference_tables.pair_columns)
    np.testing.assert_allclose(
        engine_tables.self_step_response, reference_tables.self_step_response, rtol=1e-12, atol=1e-16
    )
    np.testing.assert_allclose(
        engine_tables.pair_step_response, reference_tables.pair_step_response, rtol=1e-10, atol=1e-15
    )
    rng = np.random.default_rng(0)
    bounds = np.cumsum(np.concatenate([[0.0], rng.uniform(3600.0, 86400.0, 30)]))
    block_heat_flux = np.ascontiguousarray(rng.normal(30, 60, (30, branched.n_segments)))
    np.testing.assert_allclose(
        backend.history(engine_tables, bounds, block_heat_flux, bounds[-1] + 6 * 3600.0),
        reference.history(reference_tables, bounds, block_heat_flux, bounds[-1] + 6 * 3600.0),
        rtol=1e-12,
        atol=1e-12,
    )
    pulse_starts = np.cumsum(rng.uniform(3600.0, 86400.0, 40)) - 3600.0
    heat_flux = np.ascontiguousarray(rng.normal(30, 60, (branched.n_segments, pulse_starts.size)))
    points = np.c_[rng.uniform(0, 1200, 20), rng.uniform(-30, 30, 20), np.full(20, -1500.0)]
    evaluation_time = pulse_starts[-1] + 7200.0
    np.testing.assert_allclose(
        backend.rock_temperature_change(
            points, branched, DIFFUSIVITY, CONDUCTIVITY, pulse_starts, heat_flux, evaluation_time, opts
        ),
        reference.rock_temperature_change(
            points, branched, DIFFUSIVITY, CONDUCTIVITY, pulse_starts, heat_flux, evaluation_time, opts
        ),
        rtol=1e-11,
        atol=1e-11,
    )


def test_interpolation_reproduces_step_responses(
    branched: SegmentArrays, cylinder_response: CylinderTable
) -> None:
    """4-point Lagrange in ln t on the table grid vs the step responses evaluated exactly."""
    backend = get_backend("NumPy")
    opts = KernelOptions(screening_tolerance=1e-9)
    times = time_grid(3600.0, 365 * 86400.0, 32)
    tables = backend.build_response_tables(
        branched, DIFFUSIVITY, CONDUCTIVITY, *cylinder_response, times, opts
    )
    evaluation_times = np.sort(
        np.exp(np.random.default_rng(2).uniform(np.log(3600.0), np.log(365 * 86400.0), 25))
    )
    evaluation_times[-1] = times[-1]  # same screening time, so both tables keep the same pairs
    exact = backend.build_response_tables(
        branched, DIFFUSIVITY, CONDUCTIVITY, *cylinder_response, evaluation_times, opts
    )
    indices, weights = interpolation_weights(evaluation_times, times)
    interp_self = np.einsum("ikc,kc->ik", tables.self_step_response[:, indices], weights)
    interp_pair = np.einsum("pkc,kc->pk", tables.pair_step_response[:, indices], weights)
    scale = exact.self_step_response  # relative to the self response at the same time
    assert np.max(np.abs(interp_self - exact.self_step_response) / scale) < 1e-4
    rows = tables.pair_rows()
    assert np.max(np.abs(interp_pair - exact.pair_step_response) / scale[rows]) < 1e-6


def _model(segments: SegmentArrays, steps: ArrayLike, **kw: Any) -> SBTRockModel:
    rock = RockProperties(conductivity=CONDUCTIVITY, density=1.0, heat_capacity=CONDUCTIVITY / DIFFUSIVITY)
    return SBTRockModel(
        segments, rock, get_backend("NumPy"), steps, KernelOptions(screening_tolerance=1e-9, **kw)
    )


def test_history_constant_q_and_variable_steps(branched: SegmentArrays) -> None:
    """Constant q gives the step response at the current time, whatever the step lengths."""
    steps = 3600.0 * 1.3 ** np.arange(25)
    model = _model(branched, steps)
    heat_flux = np.full(branched.n_segments, 40.0)
    for _ in range(24):
        model.commit(heat_flux)
    total = model.history_term() + model.response_matrix @ heat_flux  # completed blocks + current pulse
    end_time = steps.sum()
    exact = model.backend.build_response_tables(
        branched, DIFFUSIVITY, CONDUCTIVITY, *model._self_response_table, np.array([end_time]), model.options
    )
    exact_response = exact.self_step_response[:, 0] + np.bincount(
        exact.pair_rows(), weights=exact.pair_step_response[:, 0], minlength=branched.n_segments
    )
    np.testing.assert_allclose(total, 40.0 * exact_response, rtol=1e-4)


def test_merging_conserves_energy_and_stays_close(branched: SegmentArrays) -> None:
    """Merged blocks keep the time integral of q and change the history only slightly."""
    bounds = np.arange(201) * 3600.0
    heat_flux = np.tile(10.0 + 5 * np.sin(np.arange(200) / 7), (3, 1)).T.copy()  # [blocks, elements]
    integral = np.sum(heat_flux[:, 0]) * 3600.0
    n_blocks = merge_blocks(bounds, heat_flux, 200, bounds[-1], 0.1)
    bounds, heat_flux = bounds[: n_blocks + 1], heat_flux[:n_blocks]
    assert n_blocks < 60 and bounds[-1] == 200 * 3600.0
    assert np.sum(heat_flux[:, 0] * np.diff(bounds)) == pytest.approx(integral, rel=1e-12)
    for k in range(n_blocks - 1):  # every merged block is short compared with its age
        assert bounds[k + 1] - bounds[k] <= 0.1 * (bounds[-1] - bounds[k + 1]) + 3600.0 + 1e-6
    rng = np.random.default_rng(3)
    heat_flux_series = (
        30 + 20 * np.sin(np.arange(300) / 20)[None, :] + rng.normal(0, 5, (branched.n_segments, 300))
    )
    history_by_merge: dict[bool, NDArray[np.float64]] = {}
    for merge in (False, True):
        model = _model(branched, np.full(301, 3600.0), merge_pulses=merge)
        for k in range(300):
            model.commit(heat_flux_series[:, k])
        history_by_merge[merge] = model.history_term()
    assert np.max(np.abs(history_by_merge[True] - history_by_merge[False])) < 1e-3 * np.max(
        np.abs(history_by_merge[False])
    )


def test_rust_history_and_merging_match_numpy(
    branched: SegmentArrays, cylinder_response: CylinderTable
) -> None:
    """Rust history term and block merging agree with the NumPy reference."""
    backend, reference = get_backend("Rust"), get_backend("NumPy")
    opts = KernelOptions(screening_tolerance=1e-9)
    times = time_grid(3600.0, 200 * 86400.0, 32)
    tables = backend.build_response_tables(
        branched, DIFFUSIVITY, CONDUCTIVITY, *cylinder_response, times, opts
    )
    rng = np.random.default_rng(5)
    bounds = np.concatenate([[0.0], np.cumsum(rng.uniform(3600.0, 3 * 86400.0, 60))])
    heat_flux = rng.normal(30, 40, (60, branched.n_segments))
    new_time = bounds[-1] + 7200.0
    np.testing.assert_allclose(
        backend.history(tables, bounds, heat_flux, new_time),
        reference.history(tables, bounds, heat_flux, new_time),
        rtol=1e-12,
        atol=1e-12,
    )
    engine_bounds, engine_heat_flux, reference_bounds, reference_heat_flux = (
        bounds.copy(),
        heat_flux.copy(),
        bounds.copy(),
        heat_flux.copy(),
    )
    n_engine_blocks = backend.merge_blocks(engine_bounds, engine_heat_flux, 60, bounds[-1], 0.2)
    n_reference_blocks = reference.merge_blocks(reference_bounds, reference_heat_flux, 60, bounds[-1], 0.2)
    assert n_engine_blocks == n_reference_blocks < 60
    np.testing.assert_allclose(
        engine_heat_flux[:n_engine_blocks], reference_heat_flux[:n_reference_blocks], rtol=1e-14
    )
    np.testing.assert_array_equal(
        engine_bounds[: n_engine_blocks + 1], reference_bounds[: n_reference_blocks + 1]
    )


@pytest.mark.parametrize("name", ENGINES)
def test_line_source_self_response(name: str) -> None:
    """self_response = "line": infinite line source at the wall + finite-length correction.

    The sum must equal the FLS midpoint integral.
    """
    from clg_sam.rock_sbt import line_source_table

    backend = get_backend(name)
    segment_length, radius = 50.0, 0.1
    segments = SegmentArrays(np.array([[0, 0, -1000.0]]), np.array([[0, 0, -1050.0]]), np.array([radius]))
    times = np.array([0.1, 1.0, 30.0]) * 86400.0
    line_tables = backend.build_response_tables(
        segments,
        DIFFUSIVITY,
        CONDUCTIVITY,
        *line_source_table(),
        times,
        KernelOptions(surface="none", self_response="line", screening_tolerance=0),
    )
    for grid_index, elapsed_time in enumerate(times):
        inverse_length = 1 / (2 * math.sqrt(DIFFUSIVITY * elapsed_time))
        finite_line_source = (
            2
            * quad(
                lambda axial_offset: (
                    erfc(math.hypot(axial_offset, radius) * inverse_length) / math.hypot(axial_offset, radius)
                ),
                0,
                segment_length / 2,
                limit=400,
                points=[radius, 10 * radius],
            )[0]
            / (4 * np.pi * CONDUCTIVITY)
        )
        assert line_tables.self_step_response[0, grid_index] == pytest.approx(finite_line_source, rel=1e-3)


@pytest.mark.parametrize("name", ENGINES)
def test_ground_surface_conditions(name: str, cylinder_response: CylinderTable) -> None:
    """Isothermal surface lowers, insulated surface raises the response by the same image term."""
    backend = get_backend(name)
    segments = SegmentArrays(
        np.array([[0, 0, -20.0], [0, 5.0, -20.0]]),
        np.array([[0, 0, -70.0], [0, 5.0, -70.0]]),
        np.array([0.1, 0.1]),
    )
    times = np.array([30.0, 3650.0]) * 86400.0
    tables_by_surface = {
        surface: backend.build_response_tables(
            segments,
            DIFFUSIVITY,
            CONDUCTIVITY,
            *cylinder_response,
            times,
            KernelOptions(surface=surface, screening_tolerance=0),
        )
        for surface in ("isothermal", "none", "insulated")
    }
    for table_name in ("self_step_response", "pair_step_response"):
        isothermal, no_surface, insulated = (
            getattr(tables_by_surface[surface], table_name) for surface in ("isothermal", "none", "insulated")
        )
        assert np.all(isothermal[:, -1] < no_surface[:, -1]) and np.all(
            no_surface[:, -1] < insulated[:, -1]
        )  # felt after 10 years
        np.testing.assert_allclose(insulated - no_surface, no_surface - isothermal, rtol=1e-10)


@pytest.mark.parametrize("name", ENGINES)
def test_field_matches_wall_temperature_on_borehole(name: str) -> None:
    """The 3D field at an element's wall reproduces the table-based wall temperature (far from ends)."""
    backend = get_backend(name)
    z = np.linspace(-500, -1500, 21)
    segments = SegmentArrays(
        np.c_[np.zeros(20), np.zeros(20), z[:-1]], np.c_[np.zeros(20), np.zeros(20), z[1:]], np.full(20, 0.1)
    )
    time_step, n_steps = 86400.0, 30
    rock = RockProperties(conductivity=CONDUCTIVITY, density=1.0, heat_capacity=CONDUCTIVITY / DIFFUSIVITY)
    model = SBTRockModel(
        segments,
        rock,
        backend,
        np.full(n_steps, time_step),
        KernelOptions(surface="none", screening_tolerance=0.0),
    )
    heat_flux = np.full(20, 50.0)
    for _ in range(n_steps - 1):
        model.commit(heat_flux)
    i = 10
    wall_drop = (model.history_term() + model.response_matrix @ heat_flux)[
        i
    ]  # wall drop after n_steps steps of constant q
    model.commit(heat_flux)
    # on the axis the field kernel is regularised by r_b, i.e. it is the line source seen at the wall
    field_drop = -(
        model.temperature_field(segments.midpoint[i][None, :])[0] - model.initial_rock_temperature[i]
    )
    # cylinder (tables) vs line source (field) differ by O(1/Fo) ~ 1e-3 at Fo ~ 300
    assert field_drop == pytest.approx(wall_drop, rel=3e-3)


def _field_without_skipping(
    points: NDArray[np.float64],
    segments: SegmentArrays,
    block_start_times: NDArray[np.float64],
    heat_flux: NDArray[np.float64],
    evaluation_time: float,
    options: KernelOptions,
) -> tuple[NDArray[np.float64], float]:
    """Plain superposition over every source, block and quadrature point (no term skipped).

    Returns the temperature change and the share of the terms with erfc argument >= 6.
    """
    from clg_sam.backends.numpy_backend import _mirror, gauss_legendre, line_quadrature

    gauss_rule = gauss_legendre(options.gauss_points)
    inverse_diffusion_lengths = 1.0 / (2 * np.sqrt(DIFFUSIVITY * (evaluation_time - block_start_times)))
    heat_flux_steps = np.diff(heat_flux, axis=1, prepend=0.0)
    temperature_change = np.zeros(len(points))
    n_terms = n_negligible_terms = 0
    for point_index, point in enumerate(points):
        for j in range(segments.n_segments):
            distances, coefficients = line_quadrature(
                point,
                segments.start[j],
                segments.end[j],
                segments.radius[j],
                1.0,
                CONDUCTIVITY,
                gauss_rule,
                options,
            )
            mirror_distances, mirror_coefficients = line_quadrature(
                point,
                _mirror(segments.start[j]),
                _mirror(segments.end[j]),
                segments.radius[j],
                options.image_sign,
                CONDUCTIVITY,
                gauss_rule,
                options,
            )
            arguments = np.outer(inverse_diffusion_lengths, np.concatenate([distances, mirror_distances]))
            step_responses = erfc(arguments) @ np.concatenate([coefficients, mirror_coefficients])
            temperature_change[point_index] -= heat_flux_steps[j] @ step_responses
            n_terms += arguments.size
            n_negligible_terms += int(np.count_nonzero(arguments >= 6.0))
    return temperature_change, n_negligible_terms / n_terms


@pytest.mark.parametrize("blocks_in_time_order", [True, False])
@pytest.mark.parametrize("name", ENGINES)
def test_field_skipping_negligible_terms_matches_plain_sum(
    name: str, blocks_in_time_order: bool, branched: SegmentArrays
) -> None:
    """Skipping the terms with erfc argument >= 6 leaves the field unchanged to round-off.

    Unmerged hourly blocks after a long first block, as with merge_pulses off: the recent
    short blocks have not reached most sources yet, so most terms are skipped. Shuffled
    blocks (the oldest block not first) check the whole-source cutoff at the oldest start
    and that the early stop over blocks is not taken out of time order.
    """
    backend = get_backend(name)
    options = KernelOptions(screening_tolerance=0.0)
    rng = np.random.default_rng(11)
    block_start_times = np.concatenate([[0.0], 20 * 86400.0 + 3600.0 * np.arange(120)])
    heat_flux = rng.normal(30, 40, (branched.n_segments, block_start_times.size))
    if not blocks_in_time_order:
        order = rng.permutation(block_start_times.size)
        order = np.concatenate([order[order != 0][:60], [0], order[order != 0][60:]])
        block_start_times, heat_flux = block_start_times[order], heat_flux[:, order]
    along_laterals = rng.uniform(0, 1200, 12)
    lateral_offset = (25 * np.sin(np.pi * along_laterals / 1200) + 3) * rng.choice([-1, 1], 12)
    points = np.c_[along_laterals, lateral_offset + rng.uniform(-8, 8, 12), rng.uniform(-1508, -1492, 12)]
    evaluation_time = float(block_start_times.max() + 3600.0)
    reference, negligible_share = _field_without_skipping(
        points, branched, block_start_times, heat_flux, evaluation_time, options
    )
    assert negligible_share > 0.5
    field = backend.rock_temperature_change(
        points, branched, DIFFUSIVITY, CONDUCTIVITY, block_start_times, heat_flux, evaluation_time, options
    )
    assert np.max(np.abs(reference)) > 0.1  # points the rock has felt
    np.testing.assert_allclose(field, reference, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("n", [1, 2, 3, 6, 8, 12, 20])
def test_golub_welsch_rule_matches_numpy_leggauss(n: int) -> None:
    """Golub-Welsch Gauss-Legendre rule (shared by all engines) vs NumPy's independent implementation."""
    from clg_sam.backends.numpy_backend import gauss_legendre

    nodes, weights = gauss_legendre(n)
    reference_nodes, reference_weights = np.polynomial.legendre.leggauss(n)
    np.testing.assert_allclose(nodes, reference_nodes, atol=1e-14)
    np.testing.assert_allclose(weights, reference_weights, atol=1e-14)
