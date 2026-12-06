//! clg_sam_rust_engine: Rust backend for the CLG-SAM simulator.
//!
//! The crate is split into
//! * [`special`]     erfc and Gauss-Legendre rules,
//! * [`greens`]      SBT self / neighbour Green's functions and the
//!   step-response tables on a logarithmic time grid,
//! * [`convolution`] the history term (superposition of past heat pulses), pulse
//!   merging and the 3D rock-temperature field evaluation,
//! * [`wellbore`]    assembly and sparse LU solve of the wellbore energy + rock system.
//!
//! Python bindings (feature `python`, imported as `clg_sam._rust_engine`) accept
//! C-contiguous `float64`/`int64` NumPy arrays and borrow them without copying;
//! results are moved into new NumPy arrays without copying. All heavy loops run
//! with the GIL released on the rayon thread pool (`RAYON_NUM_THREADS` controls
//! its size).

pub mod convolution;
pub mod greens;
pub mod special;
pub mod wellbore;

#[cfg(feature = "python")]
mod python {
    use crate::convolution;
    use crate::greens::{self, CylinderTable, KernelOptions, Rock, Segments};
    use crate::wellbore;
    use numpy::ndarray::{Array1, Array2};
    use numpy::{
        IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1,
        PyReadwriteArray2, PyUntypedArrayMethods,
    };
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyDict;

    fn contiguous<'a, T: numpy::Element, D: numpy::ndarray::Dimension>(
        array: &'a numpy::PyReadonlyArray<'_, T, D>,
        name: &str,
    ) -> PyResult<&'a [T]> {
        array
            .as_slice()
            .map_err(|_| PyValueError::new_err(format!("`{name}` must be a C-contiguous array")))
    }

    fn check_xyz(array: &PyReadonlyArray2<f64>, n_rows: usize, name: &str) -> PyResult<()> {
        let shape = array.shape();
        if shape[0] != n_rows || shape[1] != 3 {
            return Err(PyValueError::new_err(format!(
                "`{name}` must have shape [N, 3] (N = {n_rows})"
            )));
        }
        Ok(())
    }

    /// Build the SBT step-response tables at the times ``times[G]``.
    ///
    /// Returns ``(self_step_response[N, G], pair_row_offsets[N+1], pair_columns[P],
    /// pair_step_response[P, G])``.
    #[pyfunction]
    #[pyo3(signature = (segment_start, segment_end, segment_radius, diffusivity, conductivity,
                        cylinder_log10_fourier_min, cylinder_log10_fourier_step, cylinder_response,
                        times, gauss_points=6, point_source_ratio=10.0, max_panels=64, image=false,
                        screening_tolerance=1e-6,
                        image_sign=-1.0))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn build_response_tables<'py>(
        py: Python<'py>,
        segment_start: PyReadonlyArray2<'py, f64>,
        segment_end: PyReadonlyArray2<'py, f64>,
        segment_radius: PyReadonlyArray1<'py, f64>,
        diffusivity: f64,
        conductivity: f64,
        cylinder_log10_fourier_min: f64,
        cylinder_log10_fourier_step: f64,
        cylinder_response: PyReadonlyArray1<'py, f64>,
        times: PyReadonlyArray1<'py, f64>,
        gauss_points: usize,
        point_source_ratio: f64,
        max_panels: usize,
        image: bool,
        screening_tolerance: f64,
        image_sign: f64,
    ) -> PyResult<(
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray2<f64>>,
    )> {
        let n_segments = segment_radius.len();
        check_xyz(&segment_start, n_segments, "segment_start")?;
        check_xyz(&segment_end, n_segments, "segment_end")?;
        let time_grid = contiguous(&times, "times")?;
        let non_positive_time = time_grid.iter().any(|&time| time <= 0.0);
        if time_grid.is_empty() || non_positive_time || diffusivity <= 0.0 || conductivity <= 0.0 {
            return Err(PyValueError::new_err(
                "times, diffusivity and conductivity must be positive",
            ));
        }
        let n_times = time_grid.len();
        let segments = Segments::new(
            contiguous(&segment_start, "segment_start")?,
            contiguous(&segment_end, "segment_end")?,
            contiguous(&segment_radius, "segment_radius")?,
        );
        let cylinder = CylinderTable {
            log10_fourier_min: cylinder_log10_fourier_min,
            log10_fourier_step: cylinder_log10_fourier_step,
            response: contiguous(&cylinder_response, "cylinder_response")?,
        };
        let opts = KernelOptions {
            gauss_points,
            point_source_ratio,
            max_panels,
            image,
            image_sign,
            screening_tolerance,
        };
        let rock = Rock {
            diffusivity,
            conductivity,
        };
        let tables =
            py.allow_threads(|| greens::build_response_tables(segments, rock, cylinder, time_grid, opts));
        let n_pairs = tables.pair_columns.len();
        let self_step_response =
            Array2::from_shape_vec((n_segments, n_times), tables.self_step_response).expect("shape");
        let pair_step_response =
            Array2::from_shape_vec((n_pairs, n_times), tables.pair_step_response).expect("shape");
        Ok((
            self_step_response.into_pyarray(py),
            Array1::from_vec(tables.pair_row_offsets).into_pyarray(py),
            Array1::from_vec(tables.pair_columns).into_pyarray(py),
            pair_step_response.into_pyarray(py),
        ))
    }

    /// History term from table-grid coefficients ``heat_flux_grid[N, G]``.
    #[pyfunction]
    fn history<'py>(
        py: Python<'py>,
        self_step_response: PyReadonlyArray2<'py, f64>,
        pair_row_offsets: PyReadonlyArray1<'py, i64>,
        pair_columns: PyReadonlyArray1<'py, i64>,
        pair_step_response: PyReadonlyArray2<'py, f64>,
        heat_flux_grid: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (n_segments, n_times) = (self_step_response.shape()[0], self_step_response.shape()[1]);
        if heat_flux_grid.shape()[0] != n_segments
            || heat_flux_grid.shape()[1] != n_times
            || pair_row_offsets.len() != n_segments + 1
        {
            return Err(PyValueError::new_err(
                "heat_flux_grid must be [N, G] like self_step_response",
            ));
        }
        if pair_columns.len() > 0 && pair_step_response.shape()[1] != n_times {
            return Err(PyValueError::new_err(
                "pair_step_response must have the same number of times",
            ));
        }
        let (self_step_response, pair_row_offsets, pair_columns, pair_step_response, heat_flux_grid) = (
            contiguous(&self_step_response, "self_step_response")?,
            contiguous(&pair_row_offsets, "pair_row_offsets")?,
            contiguous(&pair_columns, "pair_columns")?,
            contiguous(&pair_step_response, "pair_step_response")?,
            contiguous(&heat_flux_grid, "heat_flux_grid")?,
        );
        let history_term = py.allow_threads(|| {
            convolution::history(
                n_segments,
                n_times,
                self_step_response,
                pair_row_offsets,
                pair_columns,
                pair_step_response,
                heat_flux_grid,
            )
        });
        Ok(Array1::from_vec(history_term).into_pyarray(py))
    }

    /// Rock temperature change [K] at ``points[M, 3]`` at ``evaluation_time``;
    /// ``heat_flux[N, K]`` starts at ``block_start_times[K]``.
    #[pyfunction]
    #[pyo3(signature = (points, segment_start, segment_end, segment_radius, diffusivity, conductivity,
                        block_start_times, heat_flux, evaluation_time,
                        gauss_points=6, point_source_ratio=10.0, max_panels=64, image=false,
                        image_sign=-1.0))]
    #[allow(clippy::too_many_arguments)]
    fn rock_temperature_change<'py>(
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
        segment_start: PyReadonlyArray2<'py, f64>,
        segment_end: PyReadonlyArray2<'py, f64>,
        segment_radius: PyReadonlyArray1<'py, f64>,
        diffusivity: f64,
        conductivity: f64,
        block_start_times: PyReadonlyArray1<'py, f64>,
        heat_flux: PyReadonlyArray2<'py, f64>,
        evaluation_time: f64,
        gauss_points: usize,
        point_source_ratio: f64,
        max_panels: usize,
        image: bool,
        image_sign: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let n_segments = segment_radius.len();
        check_xyz(&segment_start, n_segments, "segment_start")?;
        check_xyz(&segment_end, n_segments, "segment_end")?;
        if points.shape()[1] != 3 {
            return Err(PyValueError::new_err("`points` must have shape [M, 3]"));
        }
        let block_starts = contiguous(&block_start_times, "block_start_times")?;
        if heat_flux.shape()[0] != n_segments || heat_flux.shape()[1] != block_starts.len() {
            return Err(PyValueError::new_err(
                "heat_flux must be [N, K] with K = len(block_start_times)",
            ));
        }
        if block_starts.iter().any(|&time| time >= evaluation_time) {
            return Err(PyValueError::new_err(
                "every block must start before evaluation_time",
            ));
        }
        let segments = Segments::new(
            contiguous(&segment_start, "segment_start")?,
            contiguous(&segment_end, "segment_end")?,
            contiguous(&segment_radius, "segment_radius")?,
        );
        let points = contiguous(&points, "points")?;
        let heat_flux = contiguous(&heat_flux, "heat_flux")?;
        let opts = KernelOptions {
            gauss_points,
            point_source_ratio,
            max_panels,
            image,
            image_sign,
            screening_tolerance: 0.0,
        };
        let rock = Rock {
            diffusivity,
            conductivity,
        };
        let temperature_change = py.allow_threads(|| {
            convolution::rock_temperature_change(
                points,
                segments,
                rock,
                block_starts,
                heat_flux,
                evaluation_time,
                opts,
            )
        });
        Ok(Array1::from_vec(temperature_change).into_pyarray(py))
    }

    /// History term at ``current_time`` from blocks ``block_bounds[nb+1]``, ``heat_flux[nb, N]``
    /// (step responses on ``times``).
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn history_blocks<'py>(
        py: Python<'py>,
        times: PyReadonlyArray1<'py, f64>,
        self_step_response: PyReadonlyArray2<'py, f64>,
        pair_row_offsets: PyReadonlyArray1<'py, i64>,
        pair_columns: PyReadonlyArray1<'py, i64>,
        pair_step_response: PyReadonlyArray2<'py, f64>,
        block_bounds: PyReadonlyArray1<'py, f64>,
        heat_flux: PyReadonlyArray2<'py, f64>,
        current_time: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (n_segments, n_times) = (self_step_response.shape()[0], self_step_response.shape()[1]);
        let n_blocks = block_bounds.len().saturating_sub(1);
        if times.len() != n_times
            || n_times < 4
            || heat_flux.shape()[0] != n_blocks
            || heat_flux.shape()[1] != n_segments
            || pair_row_offsets.len() != n_segments + 1
        {
            return Err(PyValueError::new_err(
                "inconsistent shapes: times[G], self_step_response[N, G], block_bounds[nb+1], \
                 heat_flux[nb, N]",
            ));
        }
        let (
            times,
            self_step_response,
            pair_row_offsets,
            pair_columns,
            pair_step_response,
            block_bounds,
            heat_flux,
        ) = (
            contiguous(&times, "times")?,
            contiguous(&self_step_response, "self_step_response")?,
            contiguous(&pair_row_offsets, "pair_row_offsets")?,
            contiguous(&pair_columns, "pair_columns")?,
            contiguous(&pair_step_response, "pair_step_response")?,
            contiguous(&block_bounds, "block_bounds")?,
            contiguous(&heat_flux, "heat_flux")?,
        );
        if n_blocks == 0 || block_bounds[n_blocks] >= current_time {
            return Err(PyValueError::new_err(
                "need at least one block ending before current_time",
            ));
        }
        let history_term = py.allow_threads(|| {
            convolution::history_blocks(
                n_segments,
                times,
                self_step_response,
                pair_row_offsets,
                pair_columns,
                pair_step_response,
                block_bounds,
                heat_flux,
                current_time,
            )
        });
        Ok(Array1::from_vec(history_term).into_pyarray(py))
    }

    /// Merge history blocks in place (``block_bounds[capacity+1]``, ``heat_flux[capacity, N]``);
    /// returns the new block count.
    #[pyfunction]
    fn merge_blocks<'py>(
        mut block_bounds: PyReadwriteArray1<'py, f64>,
        mut heat_flux: PyReadwriteArray2<'py, f64>,
        n_blocks: usize,
        current_time: f64,
        merge_ratio: f64,
    ) -> PyResult<usize> {
        let n_segments = heat_flux.shape()[1];
        if n_blocks > heat_flux.shape()[0] || n_blocks + 1 > block_bounds.len() {
            return Err(PyValueError::new_err("n_blocks exceeds the buffers"));
        }
        let block_bounds = block_bounds
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("`block_bounds` must be C-contiguous"))?;
        let heat_flux = heat_flux
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("`heat_flux` must be C-contiguous"))?;
        Ok(convolution::merge_blocks(
            block_bounds,
            heat_flux,
            n_segments,
            n_blocks,
            current_time,
            merge_ratio,
        ))
    }

    /// Assemble and solve the wellbore energy + rock system (see `wellbore::solve_energy`).
    ///
    /// Python passes the arrays positionally, in this order; the names match the keys of the
    /// `system` and coefficient dictionaries in `WellboreFluidSolver` (fluid_dynamics.py).
    #[pyfunction]
    #[pyo3(signature = (node_unknown_index, cell_upstream_node, cell_downstream_node, rock_element_cell,
                        pair_annulus_cell, pair_tube_cell, mixing_node, mixing_offsets, mixing_inflow_nodes,
                        n_node_unknowns, n_unknowns, solid_temperature_offset, rock_face_heat_offset,
                        tube_wall_temperature_offset, rock_layers_store_heat, tube_wall_stores_heat,
                        fluid_storage_coefficient, cell_mass_flow, exchange_weight, cell_right_hand_side,
                        cell_length, temperature_enthalpy_slope, temperature_intercept, mixing_weights,
                        fluid_side_resistance, rock_side_resistance, solid_capacity_rate,
                        solid_temperature_old, annulus_conductance, tube_conductance, tube_wall_capacity_rate,
                        tube_wall_temperature_old,
                        response_matrix_indptr, response_matrix_indices, response_matrix_values,
                        initial_rock_temperature, history_term, inlet_temperature, inlet_enthalpy))]
    #[allow(clippy::too_many_arguments)]
    fn solve_energy<'py>(
        py: Python<'py>,
        node_unknown_index: PyReadonlyArray1<'py, i64>,
        cell_upstream_node: PyReadonlyArray1<'py, i64>,
        cell_downstream_node: PyReadonlyArray1<'py, i64>,
        rock_element_cell: PyReadonlyArray1<'py, i64>,
        pair_annulus_cell: PyReadonlyArray1<'py, i64>,
        pair_tube_cell: PyReadonlyArray1<'py, i64>,
        mixing_node: PyReadonlyArray1<'py, i64>,
        mixing_offsets: PyReadonlyArray1<'py, i64>,
        mixing_inflow_nodes: PyReadonlyArray1<'py, i64>,
        n_node_unknowns: usize,
        n_unknowns: usize,
        solid_temperature_offset: usize,
        rock_face_heat_offset: usize,
        tube_wall_temperature_offset: usize,
        rock_layers_store_heat: bool,
        tube_wall_stores_heat: bool,
        fluid_storage_coefficient: PyReadonlyArray1<'py, f64>,
        cell_mass_flow: PyReadonlyArray1<'py, f64>,
        exchange_weight: PyReadonlyArray1<'py, f64>,
        cell_right_hand_side: PyReadonlyArray1<'py, f64>,
        cell_length: PyReadonlyArray1<'py, f64>,
        temperature_enthalpy_slope: PyReadonlyArray1<'py, f64>,
        temperature_intercept: PyReadonlyArray1<'py, f64>,
        mixing_weights: PyReadonlyArray1<'py, f64>,
        fluid_side_resistance: PyReadonlyArray1<'py, f64>,
        rock_side_resistance: PyReadonlyArray1<'py, f64>,
        solid_capacity_rate: PyReadonlyArray1<'py, f64>,
        solid_temperature_old: PyReadonlyArray1<'py, f64>,
        annulus_conductance: PyReadonlyArray1<'py, f64>,
        tube_conductance: PyReadonlyArray1<'py, f64>,
        tube_wall_capacity_rate: PyReadonlyArray1<'py, f64>,
        tube_wall_temperature_old: PyReadonlyArray1<'py, f64>,
        response_matrix_indptr: PyReadonlyArray1<'py, i64>,
        response_matrix_indices: PyReadonlyArray1<'py, i64>,
        response_matrix_values: PyReadonlyArray1<'py, f64>,
        initial_rock_temperature: PyReadonlyArray1<'py, f64>,
        history_term: PyReadonlyArray1<'py, f64>,
        inlet_temperature: f64,
        inlet_enthalpy: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let system = wellbore::System {
            node_unknown_index: contiguous(&node_unknown_index, "node_unknown_index")?,
            cell_upstream_node: contiguous(&cell_upstream_node, "cell_upstream_node")?,
            cell_downstream_node: contiguous(&cell_downstream_node, "cell_downstream_node")?,
            rock_element_cell: contiguous(&rock_element_cell, "rock_element_cell")?,
            pair_annulus_cell: contiguous(&pair_annulus_cell, "pair_annulus_cell")?,
            pair_tube_cell: contiguous(&pair_tube_cell, "pair_tube_cell")?,
            mixing_node: contiguous(&mixing_node, "mixing_node")?,
            mixing_offsets: contiguous(&mixing_offsets, "mixing_offsets")?,
            mixing_inflow_nodes: contiguous(&mixing_inflow_nodes, "mixing_inflow_nodes")?,
            n_node_unknowns,
            n_unknowns,
            solid_temperature_offset,
            rock_face_heat_offset,
            tube_wall_temperature_offset,
            rock_layers_store_heat,
            tube_wall_stores_heat,
        };
        let coefficients = wellbore::Coefficients {
            fluid_storage_coefficient: contiguous(&fluid_storage_coefficient, "fluid_storage_coefficient")?,
            cell_mass_flow: contiguous(&cell_mass_flow, "cell_mass_flow")?,
            exchange_weight: contiguous(&exchange_weight, "exchange_weight")?,
            cell_right_hand_side: contiguous(&cell_right_hand_side, "cell_right_hand_side")?,
            cell_length: contiguous(&cell_length, "cell_length")?,
            temperature_enthalpy_slope: contiguous(
                &temperature_enthalpy_slope,
                "temperature_enthalpy_slope",
            )?,
            temperature_intercept: contiguous(&temperature_intercept, "temperature_intercept")?,
            mixing_weights: contiguous(&mixing_weights, "mixing_weights")?,
            fluid_side_resistance: contiguous(&fluid_side_resistance, "fluid_side_resistance")?,
            rock_side_resistance: contiguous(&rock_side_resistance, "rock_side_resistance")?,
            solid_capacity_rate: contiguous(&solid_capacity_rate, "solid_capacity_rate")?,
            solid_temperature_old: contiguous(&solid_temperature_old, "solid_temperature_old")?,
            annulus_conductance: contiguous(&annulus_conductance, "annulus_conductance")?,
            tube_conductance: contiguous(&tube_conductance, "tube_conductance")?,
            tube_wall_capacity_rate: contiguous(&tube_wall_capacity_rate, "tube_wall_capacity_rate")?,
            tube_wall_temperature_old: contiguous(&tube_wall_temperature_old, "tube_wall_temperature_old")?,
            response_matrix_indptr: contiguous(&response_matrix_indptr, "response_matrix_indptr")?,
            response_matrix_indices: contiguous(&response_matrix_indices, "response_matrix_indices")?,
            response_matrix_values: contiguous(&response_matrix_values, "response_matrix_values")?,
            initial_rock_temperature: contiguous(&initial_rock_temperature, "initial_rock_temperature")?,
            history_term: contiguous(&history_term, "history_term")?,
            inlet_temperature,
            inlet_enthalpy,
        };
        let n_rock_elements = system.rock_element_cell.len();
        if coefficients.fluid_storage_coefficient.len() != system.cell_upstream_node.len()
            || coefficients.fluid_side_resistance.len() != n_rock_elements
            || coefficients.response_matrix_indptr.len() != n_rock_elements + 1
            || coefficients.initial_rock_temperature.len() != n_rock_elements
        {
            return Err(PyValueError::new_err("inconsistent array sizes for solve_energy"));
        }
        let solution = py
            .allow_threads(|| wellbore::solve_energy(&system, &coefficients))
            .map_err(PyValueError::new_err)?;
        Ok(Array1::from_vec(solution).into_pyarray(py))
    }

    /// Complementary error function (exposed for cross-engine testing).
    #[pyfunction]
    fn erfc(x: f64) -> f64 {
        crate::special::erfc(x)
    }

    /// Engine metadata: name, worker threads, erfc implementation. The version is the
    /// version of clg-sam (`clg_sam.__version__`).
    #[pyfunction]
    fn engine_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
        let info = PyDict::new(py);
        info.set_item("name", "Rust")?;
        info.set_item("threads", rayon::current_num_threads())?;
        info.set_item(
            "erfc",
            if cfg!(feature = "pure-erfc") {
                "pure-rust"
            } else {
                "libm"
            },
        )?;
        Ok(info)
    }

    #[pymodule]
    #[pyo3(name = "_rust_engine")]
    fn clg_sam_rust_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(build_response_tables, m)?)?;
        m.add_function(wrap_pyfunction!(history, m)?)?;
        m.add_function(wrap_pyfunction!(history_blocks, m)?)?;
        m.add_function(wrap_pyfunction!(merge_blocks, m)?)?;
        m.add_function(wrap_pyfunction!(solve_energy, m)?)?;
        m.add_function(wrap_pyfunction!(rock_temperature_change, m)?)?;
        m.add_function(wrap_pyfunction!(erfc, m)?)?;
        m.add_function(wrap_pyfunction!(engine_info, m)?)?;
        Ok(())
    }
}
