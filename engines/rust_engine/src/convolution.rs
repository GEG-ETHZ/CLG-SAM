//! History and 3D-field superposition kernels.
//!
//! The wellbore model reduces the (optionally merged) heat-extraction history
//! to coefficients `Q[N, G]` on the step-response time grid (interpolation
//! weights, see docs/ENGINE_SPEC.md). The borehole-wall temperature drop
//! caused by all **completed** blocks at element `i` is then
//!
//! ```text
//! h_i = sum_g [ F_ii(t_g) Q_ig + sum_{p in row(i)} F_p(t_g) Q_{source(p), g} ]
//! ```
//!
//! The current step `A q` is treated implicitly by the wellbore solver.

use crate::greens::{mirror, point_segment_distance, KernelOptions, LineQuadrature, Rock, Segments};
use crate::special::{GaussLegendre, NEGLIGIBLE_ERFC_ARGUMENT};
use rayon::prelude::*;

/// Work (multiply-adds) below which a history evaluation runs single-threaded.
pub const SERIAL_WORK: usize = 1 << 18;

/// 4-point Lagrange interpolation in ln(t) on a grid uniform in ln(t) (first node `ln_first_time`,
/// spacing `ln_step`): returns the first node index and the four weights (same formula as
/// rock_sbt.interpolation_weights).
#[inline]
pub fn lagrange_ln(age: f64, ln_first_time: f64, ln_step: f64, n_times: usize) -> (usize, [f64; 4]) {
    let grid_position = (age.ln() - ln_first_time) / ln_step;
    let node = (grid_position.floor() as i64).clamp(1, n_times as i64 - 3);
    let offset = grid_position - node as f64;
    let weights = [
        -offset * (offset - 1.0) * (offset - 2.0) / 6.0,
        (offset + 1.0) * (offset - 1.0) * (offset - 2.0) / 2.0,
        -(offset + 1.0) * offset * (offset - 2.0) / 2.0,
        (offset + 1.0) * offset * (offset - 1.0) / 6.0,
    ];
    ((node - 1) as usize, weights)
}

/// History term from the block history: blocks `[block_bounds[k], block_bounds[k+1])` with heat
/// extraction `heat_flux[k * n_segments + j]` (block-major), evaluated at the end
/// `current_time` of the current step.
///
/// Step-change form: h_i = sum_k sum_j (q_jk - q_j,k-1) F_ij(current_time - block_bounds[k]), with F
/// interpolated from the tables (`times` uniform in ln t).
#[allow(clippy::too_many_arguments)]
pub fn history_blocks(
    n_segments: usize,
    times: &[f64],
    self_step_response: &[f64],
    pair_row_offsets: &[i64],
    pair_columns: &[i64],
    pair_step_response: &[f64],
    block_bounds: &[f64],
    heat_flux: &[f64],
    current_time: f64,
) -> Vec<f64> {
    let n_times = times.len();
    let n_blocks = block_bounds.len() - 1;
    let ln_first_time = times[0].ln();
    let ln_step = times[1].ln() - ln_first_time;
    let weights: Vec<(usize, [f64; 4])> = (0..=n_blocks)
        .map(|k| lagrange_ln(current_time - block_bounds[k], ln_first_time, ln_step, n_times))
        .collect();
    let mut heat_flux_grid = vec![0.0; n_segments * n_times];
    let fill = |(j, row): (usize, &mut [f64])| {
        let mut previous = 0.0;
        for (k, (first_node, node_weights)) in weights.iter().enumerate() {
            let block_heat_extraction = if k < n_blocks {
                heat_flux[k * n_segments + j]
            } else {
                0.0
            };
            let step_change = block_heat_extraction - previous;
            previous = block_heat_extraction;
            if step_change != 0.0 {
                for offset in 0..4 {
                    row[first_node + offset] += step_change * node_weights[offset];
                }
            }
        }
    };
    if n_segments * (n_blocks + 1) < SERIAL_WORK {
        heat_flux_grid.chunks_mut(n_times).enumerate().for_each(fill);
    } else {
        heat_flux_grid.par_chunks_mut(n_times).enumerate().for_each(fill);
    }
    history(
        n_segments,
        n_times,
        self_step_response,
        pair_row_offsets,
        pair_columns,
        pair_step_response,
        &heat_flux_grid,
    )
}

/// Merge adjacent history blocks in place, oldest first, while a merged block lasts at most
/// `merge_ratio` times its age (`current_time` minus its end); merged blocks get the duration-weighted
/// mean heat extraction, so the energy is conserved. `block_bounds[..n_blocks + 1]`,
/// `heat_flux[..n_blocks * n_segments]` (block-major). Returns the new number of blocks.
pub fn merge_blocks(
    block_bounds: &mut [f64],
    heat_flux: &mut [f64],
    n_segments: usize,
    n_blocks: usize,
    current_time: f64,
    merge_ratio: f64,
) -> usize {
    let mut n_blocks = n_blocks;
    let mut block = 0;
    while block + 1 < n_blocks {
        let (first_start, boundary, second_end) = (
            block_bounds[block],
            block_bounds[block + 1],
            block_bounds[block + 2],
        );
        if second_end - first_start <= merge_ratio * (current_time - second_end) {
            let (first_weight, second_weight) = (
                (boundary - first_start) / (second_end - first_start),
                (second_end - boundary) / (second_end - first_start),
            );
            for j in 0..n_segments {
                let (first, second) = (block * n_segments + j, (block + 1) * n_segments + j);
                heat_flux[first] = heat_flux[first] * first_weight + heat_flux[second] * second_weight;
            }
            let moved = (block + 2) * n_segments..n_blocks * n_segments;
            heat_flux.copy_within(moved, (block + 1) * n_segments);
            block_bounds.copy_within(block + 2..n_blocks + 1, block + 1);
            n_blocks -= 1;
        } else {
            block += 1;
        }
    }
    n_blocks
}

/// Dot product with eight independent accumulators (hides FMA latency, SIMD friendly).
#[inline(always)]
fn dot(left: &[f64], right: &[f64]) -> f64 {
    const LANES: usize = 8;
    let (left_chunks, left_rest) = left.as_chunks::<LANES>();
    let (right_chunks, right_rest) = right.as_chunks::<LANES>();
    let mut accumulators = [0.0f64; LANES];
    for (left_chunk, right_chunk) in left_chunks.iter().zip(right_chunks) {
        for lane in 0..LANES {
            accumulators[lane] += left_chunk[lane] * right_chunk[lane];
        }
    }
    let mut sum = ((accumulators[0] + accumulators[1]) + (accumulators[2] + accumulators[3]))
        + ((accumulators[4] + accumulators[5]) + (accumulators[6] + accumulators[7]));
    for (left_value, right_value) in left_rest.iter().zip(right_rest) {
        sum += left_value * right_value;
    }
    sum
}

/// History term `h[N]` from table-grid coefficients `heat_flux_grid[N, G]` (see module docs).
pub fn history(
    n_segments: usize,
    n_times: usize,
    self_step_response: &[f64],
    pair_row_offsets: &[i64],
    pair_columns: &[i64],
    pair_step_response: &[f64],
    heat_flux_grid: &[f64],
) -> Vec<f64> {
    let history_of_element = |i: usize| {
        let mut sum = dot(
            &self_step_response[i * n_times..(i + 1) * n_times],
            &heat_flux_grid[i * n_times..(i + 1) * n_times],
        );
        for pair in pair_row_offsets[i] as usize..pair_row_offsets[i + 1] as usize {
            let source = pair_columns[pair] as usize;
            sum += dot(
                &pair_step_response[pair * n_times..(pair + 1) * n_times],
                &heat_flux_grid[source * n_times..(source + 1) * n_times],
            );
        }
        sum
    };
    // tiny problems: thread start-up costs more than the work
    if (n_segments + pair_columns.len()) * n_times < SERIAL_WORK {
        (0..n_segments).map(history_of_element).collect()
    } else {
        (0..n_segments).into_par_iter().map(history_of_element).collect()
    }
}

/// Rock temperature change [K] at arbitrary observation points at time
/// `evaluation_time`, by direct space-time superposition of finite-line-source step
/// responses. `heat_flux[N, K]` holds the heat extraction from `block_start_times[k]` until
/// the next start (the last block until `evaluation_time`):
///
/// ```text
/// dT(x) = - sum_k sum_j (q_j[k] - q_j[k-1]) F_j(x, evaluation_time - block_start_times[k])
/// ```
///
/// A term erfc(r_q beta_k) with r_q beta_k >= `NEGLIGIBLE_ERFC_ARGUMENT` is zero
/// (beta_k = 1 / (2 sqrt(alpha (evaluation_time - block_start_times[k])))). Sources farther
/// than that from the point for the oldest block are skipped whole; with the blocks in
/// time order beta_k grows with k, so once the nearest quadrature point of a source is
/// negligible for block k, it is for every later block too and the loop over blocks stops.
#[allow(clippy::too_many_arguments)]
pub fn rock_temperature_change(
    points: &[f64],
    segments: Segments,
    rock: Rock,
    block_start_times: &[f64],
    heat_flux: &[f64],
    evaluation_time: f64,
    opts: KernelOptions,
) -> Vec<f64> {
    let n_points = points.len() / 3;
    let n_blocks = block_start_times.len();
    if n_blocks == 0 {
        return vec![0.0; n_points];
    }
    let gauss = GaussLegendre::new(opts.gauss_points);
    // the oldest block has the smallest beta: sources farther than this never reach the point
    let oldest_start = block_start_times.iter().copied().fold(f64::INFINITY, f64::min);
    let cutoff_distance =
        NEGLIGIBLE_ERFC_ARGUMENT * 2.0 * (rock.diffusivity * (evaluation_time - oldest_start)).sqrt();
    // blocks in time order: beta grows with k, so the loop over blocks may stop early
    let blocks_in_time_order = block_start_times.windows(2).all(|pair| pair[0] <= pair[1]);
    let inverse_diffusion_lengths: Vec<f64> = block_start_times
        .iter()
        .map(|&start_time| 1.0 / (2.0 * (rock.diffusivity * (evaluation_time - start_time)).sqrt()))
        .collect();
    (0..n_points)
        .into_par_iter()
        .map(|point_index| {
            let point = [
                points[3 * point_index],
                points[3 * point_index + 1],
                points[3 * point_index + 2],
            ];
            let mut quadrature = LineQuadrature::default();
            let mut temperature_change = 0.0;
            for j in 0..segments.n_segments {
                let (start, end) = (segments.start(j), segments.end(j));
                if point_segment_distance(point, start, end) > cutoff_distance {
                    continue;
                }
                let source_radius = segments.radius[j];
                quadrature.clear();
                let conductivity = rock.conductivity;
                quadrature.push_segment(point, start, end, source_radius, 1.0, conductivity, &gauss, &opts);
                if opts.image {
                    quadrature.push_segment(
                        point,
                        mirror(start),
                        mirror(end),
                        source_radius,
                        opts.image_sign,
                        rock.conductivity,
                        &gauss,
                        &opts,
                    );
                }
                let source_heat_extraction = &heat_flux[j * n_blocks..(j + 1) * n_blocks];
                let nearest_distance = quadrature.min_distance();
                let mut previous = 0.0;
                for k in 0..n_blocks {
                    // `previous` is read only by later blocks, which are negligible as well
                    if blocks_in_time_order
                        && nearest_distance * inverse_diffusion_lengths[k] >= NEGLIGIBLE_ERFC_ARGUMENT
                    {
                        break;
                    }
                    let step_change = source_heat_extraction[k] - previous;
                    previous = source_heat_extraction[k];
                    if step_change != 0.0 {
                        temperature_change -=
                            step_change * quadrature.eval_skipping_negligible(inverse_diffusion_lengths[k]);
                    }
                }
            }
            temperature_change
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_naive() {
        for size in 1..40 {
            let left: Vec<f64> = (0..size).map(|i| (i as f64 * 0.37).sin()).collect();
            let right: Vec<f64> = (0..size).map(|i| (i as f64 * 1.3).cos()).collect();
            let naive: f64 = left.iter().zip(&right).map(|(x, y)| x * y).sum();
            assert!((dot(&left, &right) - naive).abs() < 1e-12, "size={size}");
        }
    }

    #[test]
    fn merging_conserves_energy() {
        let n_segments = 2;
        let mut block_bounds: Vec<f64> = (0..=50).map(|k| k as f64).collect();
        let mut heat_flux: Vec<f64> = (0..50 * n_segments).map(|i| (i as f64 * 0.3).sin()).collect();
        let energy_before: f64 = (0..50).map(|k| heat_flux[k * n_segments]).sum();
        let n_blocks = merge_blocks(&mut block_bounds, &mut heat_flux, n_segments, 50, 50.0, 0.2);
        assert!(n_blocks < 50);
        let energy_after: f64 = (0..n_blocks)
            .map(|k| heat_flux[k * n_segments] * (block_bounds[k + 1] - block_bounds[k]))
            .sum();
        assert!((energy_before - energy_after).abs() < 1e-12);
        assert_eq!(block_bounds[n_blocks], 50.0);
    }

    #[test]
    fn history_sums_self_and_pairs() {
        // two elements, element 0 receives from element 1
        let n_times = 3;
        let self_step_response = vec![1.0, 2.0, 3.0, 0.5, 0.5, 0.5];
        let pair_step_response = vec![10.0, 0.0, 1.0];
        let heat_flux_grid = vec![1.0, 1.0, 1.0, 2.0, 0.0, 1.0];
        let history_term = history(
            2,
            n_times,
            &self_step_response,
            &[0, 1, 1],
            &[1],
            &pair_step_response,
            &heat_flux_grid,
        );
        assert!((history_term[0] - (6.0 + 21.0)).abs() < 1e-12);
        assert!((history_term[1] - 1.5).abs() < 1e-12);
    }
}
