//! Wellbore energy + rock system of one Picard iteration: sparse assembly and LU solve.
//!
//! Mirrors `solve_energy_numpy` in src/clg_sam/fluid_dynamics.py row by row (see its
//! docstring for the equations). Index arrays come from `WellboreFluidSolver._system`, the
//! per-iteration coefficients from `system_coefficients`; the sparse LU factorisation uses
//! faer (partial pivoting, fill-reducing ordering).

use faer::prelude::*;
use faer::sparse::{SparseColMat, Triplet};
use faer::Mat;

/// Time-invariant structure of the system (all indices 0-based).
pub struct System<'a> {
    /// Unknown index of every node's enthalpy (-1 for the inlet node, whose enthalpy is known).
    pub node_unknown_index: &'a [i64],
    pub cell_upstream_node: &'a [i64],
    pub cell_downstream_node: &'a [i64],
    /// Cell of every rock element.
    pub rock_element_cell: &'a [i64],
    /// Annulus cell and tube cell of every coaxial pair.
    pub pair_annulus_cell: &'a [i64],
    pub pair_tube_cell: &'a [i64],
    /// Mixing junctions: node, CSR offsets into `mixing_inflow_nodes`, inflow nodes.
    pub mixing_node: &'a [i64],
    pub mixing_offsets: &'a [i64],
    pub mixing_inflow_nodes: &'a [i64],
    pub n_node_unknowns: usize,
    pub n_unknowns: usize,
    pub solid_temperature_offset: usize,
    pub rock_face_heat_offset: usize,
    pub tube_wall_temperature_offset: usize,
    pub rock_layers_store_heat: bool,
    pub tube_wall_stores_heat: bool,
}

/// Coefficients of one iteration.
pub struct Coefficients<'a> {
    pub fluid_storage_coefficient: &'a [f64],
    pub cell_mass_flow: &'a [f64],
    pub exchange_weight: &'a [f64],
    pub cell_right_hand_side: &'a [f64],
    pub cell_length: &'a [f64],
    /// Linearised temperature per node: T = temperature_intercept + temperature_enthalpy_slope * h.
    pub temperature_enthalpy_slope: &'a [f64],
    pub temperature_intercept: &'a [f64],
    pub mixing_weights: &'a [f64],
    pub fluid_side_resistance: &'a [f64],
    pub rock_side_resistance: &'a [f64],
    pub solid_capacity_rate: &'a [f64],
    pub solid_temperature_old: &'a [f64],
    pub annulus_conductance: &'a [f64],
    pub tube_conductance: &'a [f64],
    pub tube_wall_capacity_rate: &'a [f64],
    pub tube_wall_temperature_old: &'a [f64],
    /// Current-pulse response matrix in CSR form.
    pub response_matrix_indptr: &'a [i64],
    pub response_matrix_indices: &'a [i64],
    pub response_matrix_values: &'a [f64],
    pub initial_rock_temperature: &'a [f64],
    pub history_term: &'a [f64],
    pub inlet_temperature: f64,
    pub inlet_enthalpy: f64,
}

struct Builder<'a> {
    system: &'a System<'a>,
    coefficients: &'a Coefficients<'a>,
    triplets: Vec<Triplet<usize, usize, f64>>,
    right_hand_side: Vec<f64>,
}

impl<'a> Builder<'a> {
    #[inline]
    fn add_entry(&mut self, row: usize, col: usize, value: f64) {
        self.triplets.push(Triplet::new(row, col, value));
    }
    /// weight * h(node) into `row` (the inlet enthalpy is known).
    #[inline]
    fn add_enthalpy_term(&mut self, row: usize, node: usize, weight: f64) {
        let unknown = self.system.node_unknown_index[node];
        if unknown < 0 {
            self.right_hand_side[row] -= weight * self.coefficients.inlet_enthalpy;
        } else {
            self.add_entry(row, unknown as usize, weight);
        }
    }
    /// weight * T(node) into `row`, with T = a + b h linearised (the inlet temperature is known).
    #[inline]
    fn add_temperature_term(&mut self, row: usize, node: usize, weight: f64) {
        let unknown = self.system.node_unknown_index[node];
        let coefficients = self.coefficients;
        if unknown < 0 {
            self.right_hand_side[row] -= weight * coefficients.inlet_temperature;
        } else {
            self.add_entry(
                row,
                unknown as usize,
                weight * coefficients.temperature_enthalpy_slope[node],
            );
            self.right_hand_side[row] -= weight * coefficients.temperature_intercept[node];
        }
    }
    /// coefficient * exchange temperature of `cell` into `row`.
    #[inline]
    fn add_exchange_temperature_term(&mut self, row: usize, cell: usize, coefficient: f64) {
        let downstream_weight = self.coefficients.exchange_weight[cell];
        let downstream_node = self.system.cell_downstream_node[cell] as usize;
        let upstream_node = self.system.cell_upstream_node[cell] as usize;
        self.add_temperature_term(row, downstream_node, coefficient * downstream_weight);
        self.add_temperature_term(row, upstream_node, coefficient * (1.0 - downstream_weight));
    }
}

/// Assemble and solve; returns the solution vector (layout as in `WellboreFluidSolver._system`).
pub fn solve_energy(system: &System, coefficients: &Coefficients) -> Result<Vec<f64>, String> {
    let n_unknowns = system.n_unknowns;
    let n_rock_elements = system.rock_element_cell.len();
    let mut builder = Builder {
        system,
        coefficients,
        triplets: Vec::with_capacity(12 * n_unknowns),
        right_hand_side: vec![0.0; n_unknowns],
    };
    let row_of_cell =
        |cell: usize| system.node_unknown_index[system.cell_downstream_node[cell] as usize] as usize;
    // storage + convection (exact in h)
    for cell in 0..system.cell_upstream_node.len() {
        let row = row_of_cell(cell);
        let downstream_node = system.cell_downstream_node[cell] as usize;
        let upstream_node = system.cell_upstream_node[cell] as usize;
        let mass_flow = coefficients.cell_mass_flow[cell];
        builder.add_enthalpy_term(
            row,
            downstream_node,
            coefficients.fluid_storage_coefficient[cell] + mass_flow,
        );
        builder.add_enthalpy_term(row, upstream_node, -mass_flow);
        builder.right_hand_side[row] += coefficients.cell_right_hand_side[cell];
    }
    // heat from the rock side into the fluid
    for element in 0..n_rock_elements {
        let cell = system.rock_element_cell[element] as usize;
        builder.add_entry(
            row_of_cell(cell),
            system.n_node_unknowns + element,
            -coefficients.cell_length[cell],
        );
    }
    // conjugate exchange between coaxial channels
    for pair in 0..system.pair_annulus_cell.len() {
        let annulus_cell = system.pair_annulus_cell[pair] as usize;
        let tube_cell = system.pair_tube_cell[pair] as usize;
        let (annulus_row, tube_row) = (row_of_cell(annulus_cell), row_of_cell(tube_cell));
        let annulus_conductance = coefficients.annulus_conductance[pair];
        let annulus_length = coefficients.cell_length[annulus_cell];
        let tube_length = coefficients.cell_length[tube_cell];
        if system.tube_wall_stores_heat {
            let tube_conductance = coefficients.tube_conductance[pair];
            let wall_capacity_rate = coefficients.tube_wall_capacity_rate[pair];
            let wall_unknown = system.tube_wall_temperature_offset + pair;
            builder.add_exchange_temperature_term(
                annulus_row,
                annulus_cell,
                annulus_conductance * annulus_length,
            );
            builder.add_entry(annulus_row, wall_unknown, -annulus_conductance * annulus_length);
            builder.add_exchange_temperature_term(tube_row, tube_cell, tube_conductance * tube_length);
            builder.add_entry(tube_row, wall_unknown, -tube_conductance * tube_length);
            builder.add_entry(
                wall_unknown,
                wall_unknown,
                wall_capacity_rate + annulus_conductance + tube_conductance,
            );
            builder.add_exchange_temperature_term(wall_unknown, annulus_cell, -annulus_conductance);
            builder.add_exchange_temperature_term(wall_unknown, tube_cell, -tube_conductance);
            builder.right_hand_side[wall_unknown] +=
                wall_capacity_rate * coefficients.tube_wall_temperature_old[pair];
        } else {
            builder.add_exchange_temperature_term(
                annulus_row,
                annulus_cell,
                annulus_conductance * annulus_length,
            );
            builder.add_exchange_temperature_term(
                annulus_row,
                tube_cell,
                -annulus_conductance * annulus_length,
            );
            builder.add_exchange_temperature_term(tube_row, tube_cell, annulus_conductance * tube_length);
            builder.add_exchange_temperature_term(tube_row, annulus_cell, -annulus_conductance * tube_length);
        }
    }
    // mixing junctions: exact enthalpy mixing
    for (junction, &node) in system.mixing_node.iter().enumerate() {
        let row = system.node_unknown_index[node as usize] as usize;
        let first = system.mixing_offsets[junction] as usize;
        let last = system.mixing_offsets[junction + 1] as usize;
        let mut weight_sum = 0.0;
        for k in first..last {
            let weight = coefficients.mixing_weights[k];
            builder.add_enthalpy_term(row, system.mixing_inflow_nodes[k] as usize, weight);
            weight_sum += weight;
        }
        builder.add_enthalpy_term(row, node as usize, -weight_sum);
    }
    // rock coupling rows
    let rock_face_rows = if system.rock_layers_store_heat {
        system.rock_face_heat_offset
    } else {
        system.n_node_unknowns
    };
    for element in 0..n_rock_elements {
        let fluid_heat_unknown = system.n_node_unknowns + element;
        let cell = system.rock_element_cell[element] as usize;
        // known rock-side temperature T0 - h (undisturbed rock minus the history of completed pulses)
        let rock_side_temperature =
            coefficients.initial_rock_temperature[element] - coefficients.history_term[element];
        builder.add_entry(
            fluid_heat_unknown,
            fluid_heat_unknown,
            coefficients.fluid_side_resistance[element],
        );
        builder.add_exchange_temperature_term(fluid_heat_unknown, cell, 1.0);
        let first = coefficients.response_matrix_indptr[element] as usize;
        let last = coefficients.response_matrix_indptr[element + 1] as usize;
        for k in first..last {
            builder.add_entry(
                rock_face_rows + element,
                rock_face_rows + coefficients.response_matrix_indices[k] as usize,
                coefficients.response_matrix_values[k],
            );
        }
        if system.rock_layers_store_heat {
            let solid_unknown = system.solid_temperature_offset + element;
            let rock_face_unknown = system.rock_face_heat_offset + element;
            let capacity_rate = coefficients.solid_capacity_rate[element];
            builder.add_entry(fluid_heat_unknown, solid_unknown, -1.0);
            builder.add_entry(solid_unknown, solid_unknown, capacity_rate);
            builder.add_entry(solid_unknown, fluid_heat_unknown, 1.0);
            builder.add_entry(solid_unknown, rock_face_unknown, -1.0);
            builder.right_hand_side[solid_unknown] +=
                capacity_rate * coefficients.solid_temperature_old[element];
            let rock_side_resistance = coefficients.rock_side_resistance[element];
            builder.add_entry(rock_face_unknown, rock_face_unknown, rock_side_resistance);
            builder.add_entry(rock_face_unknown, solid_unknown, 1.0);
            builder.right_hand_side[rock_face_unknown] += rock_side_temperature;
        } else {
            builder.right_hand_side[fluid_heat_unknown] += rock_side_temperature;
        }
    }
    let system_matrix =
        SparseColMat::<usize, f64>::try_new_from_triplets(n_unknowns, n_unknowns, &builder.triplets)
            .map_err(|error| format!("{error:?}"))?;
    let lu_factorization = system_matrix
        .sp_lu()
        .map_err(|error| format!("sparse LU failed: {error:?}"))?;
    let mut right_hand_side = Mat::<f64>::zeros(n_unknowns, 1);
    for i in 0..n_unknowns {
        right_hand_side[(i, 0)] = builder.right_hand_side[i];
    }
    let solution = lu_factorization.solve(&right_hand_side);
    Ok((0..n_unknowns).map(|i| solution[(i, 0)]).collect())
}
