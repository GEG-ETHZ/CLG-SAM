//! Slender-Body-Theory (SBT) Green's functions for heat conduction in an
//! infinite (optionally semi-infinite, isothermal surface) homogeneous rock.
//!
//! Conventions (shared with the NumPy reference engine, see docs/ENGINE_SPEC.md):
//!
//! * Each heat-exchanging element `j` is a straight segment `a_j -> b_j` with
//!   borehole radius `r_j` and length `L_j`. Coordinates are in metres with the
//!   z axis pointing **up** and the ground surface at z = 0.
//! * `q_j` is the heat **extraction** rate per unit length [W/m] (positive when
//!   heat flows from the rock into the well).
//! * `F_ij(t)` is the step response [m K / W]: the drop of borehole-wall
//!   temperature at the midpoint of element `i` caused by a unit step of `q_j`
//!   switched on at t = 0.
//!
//! Self response (i == j), Beckers et al. (2015) Eq. 2.14 with the cylinder
//! source evaluated from a pre-tabulated dimensionless function g_cyl(Fo):
//!
//! ```text
//! F_ii(t) = g_cyl(alpha t / r_i^2) / k  -  1/(2 pi k) * I( L_i / (4 sqrt(alpha t)) )
//! I(w0)   = int_{w0}^{inf} erfc(w) / w dw          (finite-length correction)
//! ```
//!
//! Neighbour response (i != j), far-field point sources integrated over the
//! source segment (Beckers et al. 2015, Table 2, "FLS"):
//!
//! ```text
//! F_ij(t) = 1/(4 pi k) * int_0^{L_j} erfc( rho(s) / (2 sqrt(alpha t)) ) / rho(s) ds
//! rho(s)  = sqrt( |x_i - y_j(s)|^2 + r_i^2 )
//! ```
//!
//! Here alpha is the thermal diffusivity (`Rock::diffusivity`), k the thermal conductivity
//! (`Rock::conductivity`), and beta = 1 / (2 sqrt(alpha t)) the inverse diffusion length.
//!
//! With `image = true` the mirror segment (z -> -z) is added with the sign
//! `image_sign`: -1 enforces T = T_surface at z = 0 (isothermal surface,
//! Cimmino & Bernier 2014), +1 a zero heat flux through z = 0 (insulated).
//!
//! The self table may hold the cylinder source (default) or the infinite
//! line source E1(1 / (4 Fo)) / (4 pi): both enter as g(Fo) / k.

use crate::special::{erfc, GaussLegendre, NEGLIGIBLE_ERFC_ARGUMENT};
use rayon::prelude::*;

pub const PI: f64 = std::f64::consts::PI;

/// Homogeneous rock properties.
#[derive(Clone, Copy, Debug)]
pub struct Rock {
    /// Thermal diffusivity [m^2/s].
    pub diffusivity: f64,
    /// Thermal conductivity [W/m/K].
    pub conductivity: f64,
}

/// Numerical options for the Green's function quadratures.
///
/// The field names are also the keyword arguments of the Python functions
/// `build_response_tables` and `rock_temperature_change`.
#[derive(Clone, Copy, Debug)]
pub struct KernelOptions {
    /// Gauss-Legendre points per panel for the segment integrals.
    pub gauss_points: usize,
    /// Use the single point-source approximation when the centre distance
    /// exceeds `point_source_ratio * L_j` (Beckers' SoverL limit).
    pub point_source_ratio: f64,
    /// Maximum number of panels per segment integral.
    pub max_panels: usize,
    /// Include the image source of the ground surface at z = 0.
    pub image: bool,
    /// Sign of the image source: -1 isothermal surface, +1 insulated surface.
    pub image_sign: f64,
    /// Neighbour pairs with F_ij(t_max) < screening_tolerance * F_ii(t_max) are dropped.
    pub screening_tolerance: f64,
}

/// Borrowed view of the element geometry (row-major `[N, 3]` arrays).
#[derive(Clone, Copy)]
pub struct Segments<'a> {
    pub start: &'a [f64],
    pub end: &'a [f64],
    pub radius: &'a [f64],
    pub n_segments: usize,
}

impl<'a> Segments<'a> {
    pub fn new(start: &'a [f64], end: &'a [f64], radius: &'a [f64]) -> Self {
        let n_segments = radius.len();
        assert_eq!(start.len(), 3 * n_segments, "segment_start must be [N,3]");
        assert_eq!(end.len(), 3 * n_segments, "segment_end must be [N,3]");
        Segments {
            start,
            end,
            radius,
            n_segments,
        }
    }
    #[inline(always)]
    pub fn start(&self, i: usize) -> [f64; 3] {
        [self.start[3 * i], self.start[3 * i + 1], self.start[3 * i + 2]]
    }
    #[inline(always)]
    pub fn end(&self, i: usize) -> [f64; 3] {
        [self.end[3 * i], self.end[3 * i + 1], self.end[3 * i + 2]]
    }
    #[inline(always)]
    pub fn midpoint(&self, i: usize) -> [f64; 3] {
        let (start, end) = (self.start(i), self.end(i));
        [
            0.5 * (start[0] + end[0]),
            0.5 * (start[1] + end[1]),
            0.5 * (start[2] + end[2]),
        ]
    }
    #[inline(always)]
    pub fn length(&self, i: usize) -> f64 {
        distance(self.start(i), self.end(i))
    }
}

/// Distance between two points.
#[inline(always)]
pub fn distance(first: [f64; 3], second: [f64; 3]) -> f64 {
    let (dx, dy, dz) = (first[0] - second[0], first[1] - second[1], first[2] - second[2]);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Mirror image of a point in the ground surface z = 0.
#[inline(always)]
pub fn mirror(point: [f64; 3]) -> [f64; 3] {
    [point[0], point[1], -point[2]]
}

/// Shortest distance from `point` to the segment `start -> end`.
#[inline]
pub fn point_segment_distance(point: [f64; 3], start: [f64; 3], end: [f64; 3]) -> f64 {
    let direction = [end[0] - start[0], end[1] - start[1], end[2] - start[2]];
    let offset = [point[0] - start[0], point[1] - start[1], point[2] - start[2]];
    let length_squared =
        direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2];
    let mut fraction = if length_squared > 0.0 {
        (offset[0] * direction[0] + offset[1] * direction[1] + offset[2] * direction[2]) / length_squared
    } else {
        0.0
    };
    fraction = fraction.clamp(0.0, 1.0);
    distance(
        point,
        [
            start[0] + fraction * direction[0],
            start[1] + fraction * direction[1],
            start[2] + fraction * direction[2],
        ],
    )
}

/// Tabulated dimensionless infinite-cylinder-source response
/// g_cyl(Fo) = 2/pi^3 int_0^inf (1 - exp(-u^2 Fo)) / (u^3 (J1(u)^2 + Y1(u)^2)) du
/// on a uniform log10(Fo) grid (generated on the Python side with SciPy).
#[derive(Clone, Copy)]
pub struct CylinderTable<'a> {
    pub log10_fourier_min: f64,
    pub log10_fourier_step: f64,
    pub response: &'a [f64],
}

impl<'a> CylinderTable<'a> {
    /// g_cyl at the Fourier number `fourier`.
    #[inline]
    pub fn eval(&self, fourier: f64) -> f64 {
        let n_points = self.response.len();
        let log10_fourier = fourier.log10();
        let grid_position = (log10_fourier - self.log10_fourier_min) / self.log10_fourier_step;
        if grid_position <= 0.0 {
            // short-time plane-wall limit: g ~ sqrt(Fo)
            self.response[0] * (fourier / 10f64.powf(self.log10_fourier_min)).sqrt()
        } else if grid_position >= (n_points - 1) as f64 {
            // long-time line-source limit: dg/dln(Fo) = 1/(4 pi)
            let log10_fourier_last = self.log10_fourier_min + (n_points - 1) as f64 * self.log10_fourier_step;
            self.response[n_points - 1]
                + (log10_fourier - log10_fourier_last) * std::f64::consts::LN_10 / (4.0 * PI)
        } else {
            let index = grid_position.floor() as usize;
            let fraction = grid_position - index as f64;
            self.response[index] * (1.0 - fraction) + self.response[index + 1] * fraction
        }
    }
}

/// Finite-length correction of the self response [m K / W] (<= 0).
#[inline]
pub fn finite_length_correction(length: f64, rock: Rock, time: f64, gauss: &GaussLegendre) -> f64 {
    let lower_limit = length / (4.0 * (rock.diffusivity * time).sqrt());
    if lower_limit >= NEGLIGIBLE_ERFC_ARGUMENT {
        return 0.0;
    }
    // I(w0) = int_{ln w0}^{ln 6} erfc(e^y) dy, composite Gauss-Legendre in y
    let log_lower = lower_limit.ln();
    let log_upper = NEGLIGIBLE_ERFC_ARGUMENT.ln();
    let n_panels = ((log_upper - log_lower).ceil() as usize).max(1);
    let panel_width = (log_upper - log_lower) / n_panels as f64;
    let mut integral = 0.0;
    for panel in 0..n_panels {
        let panel_start = log_lower + panel as f64 * panel_width;
        for (node, weight) in gauss.nodes.iter().zip(&gauss.weights) {
            let log_argument = panel_start + 0.5 * panel_width * (node + 1.0);
            integral += weight * 0.5 * panel_width * erfc(log_argument.exp());
        }
    }
    -integral / (2.0 * PI * rock.conductivity)
}

/// Quadrature of one segment integral seen from one receiver point, reduced
/// to the form  F(t) = sum_q c_q * erfc(r_q * beta),  beta = 1/(2 sqrt(alpha t)).
#[derive(Default, Clone, Debug)]
pub struct LineQuadrature {
    /// Regularised distance r_q of every quadrature point.
    pub distances: Vec<f64>,
    /// Coefficient c_q of every quadrature point.
    pub coefficients: Vec<f64>,
}

impl LineQuadrature {
    pub fn clear(&mut self) {
        self.distances.clear();
        self.coefficients.clear();
    }

    /// Append the quadrature of segment `start -> end` seen from `receiver` with radial
    /// regularisation `regularisation_radius`, scaled by `sign / (4 pi conductivity)`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_segment(
        &mut self,
        receiver: [f64; 3],
        start: [f64; 3],
        end: [f64; 3],
        regularisation_radius: f64,
        sign: f64,
        conductivity: f64,
        gauss: &GaussLegendre,
        opts: &KernelOptions,
    ) {
        let length = distance(start, end);
        let scale = sign / (4.0 * PI * conductivity);
        let midpoint = [
            0.5 * (start[0] + end[0]),
            0.5 * (start[1] + end[1]),
            0.5 * (start[2] + end[2]),
        ];
        let radius_squared = regularisation_radius * regularisation_radius;
        let centre_distance = (distance(receiver, midpoint).powi(2) + radius_squared).sqrt();
        if centre_distance > opts.point_source_ratio * length {
            self.distances.push(centre_distance);
            self.coefficients.push(scale * length / centre_distance);
            return;
        }
        let min_distance = (point_segment_distance(receiver, start, end).powi(2) + radius_squared).sqrt();
        let n_panels = ((length / min_distance).ceil() as usize).clamp(1, opts.max_panels);
        let panel_width = length / n_panels as f64;
        let direction = [
            (end[0] - start[0]) / length,
            (end[1] - start[1]) / length,
            (end[2] - start[2]) / length,
        ];
        for panel in 0..n_panels {
            for (node, weight) in gauss.nodes.iter().zip(&gauss.weights) {
                let arc_position = (panel as f64 + 0.5 * (node + 1.0)) * panel_width;
                let source_point = [
                    start[0] + direction[0] * arc_position,
                    start[1] + direction[1] * arc_position,
                    start[2] + direction[2] * arc_position,
                ];
                let point_distance = (distance(receiver, source_point).powi(2) + radius_squared).sqrt();
                self.distances.push(point_distance);
                self.coefficients
                    .push(scale * weight * 0.5 * panel_width / point_distance);
            }
        }
    }

    /// Step response F(t) for `inverse_diffusion_length` = beta = 1 / (2 sqrt(alpha t)).
    #[inline]
    pub fn eval(&self, inverse_diffusion_length: f64) -> f64 {
        let mut sum = 0.0;
        for (point_distance, coefficient) in self.distances.iter().zip(&self.coefficients) {
            sum += coefficient * erfc(point_distance * inverse_diffusion_length);
        }
        sum
    }

    /// Step response F(t) like [`Self::eval`], with every term whose argument
    /// `r_q * beta` reaches `NEGLIGIBLE_ERFC_ARGUMENT` taken as zero (its erfc is below
    /// 2.2e-17). Used by the 3D rock-temperature field only.
    #[inline]
    pub fn eval_skipping_negligible(&self, inverse_diffusion_length: f64) -> f64 {
        let mut sum = 0.0;
        for (point_distance, coefficient) in self.distances.iter().zip(&self.coefficients) {
            let argument = point_distance * inverse_diffusion_length;
            if argument < NEGLIGIBLE_ERFC_ARGUMENT {
                sum += coefficient * erfc(argument);
            }
        }
        sum
    }

    /// Smallest distance `r_q` of all quadrature points (infinity when empty).
    pub fn min_distance(&self) -> f64 {
        self.distances.iter().copied().fold(f64::INFINITY, f64::min)
    }
}

/// Precomputed SBT step-response tables on a time grid `times[G]`.
///
/// `self_step_response[i, g] = F_ii(times[g])`, `pair_step_response[p, g] = F_ij(times[g])`;
/// neighbour pairs are kept in CSR form by receiving element.
pub struct ResponseTables {
    pub n_segments: usize,
    pub n_times: usize,
    /// `[N, G]` row-major self step responses.
    pub self_step_response: Vec<f64>,
    /// CSR row offsets of the neighbour pairs of every receiving element `[N + 1]`.
    pub pair_row_offsets: Vec<i64>,
    /// Source element of every neighbour pair `[P]`.
    pub pair_columns: Vec<i64>,
    /// `[P, G]` row-major neighbour step responses.
    pub pair_step_response: Vec<f64>,
}

/// Build the self + neighbour step-response tables at the times `times`.
pub fn build_response_tables(
    segments: Segments,
    rock: Rock,
    cylinder: CylinderTable,
    times: &[f64],
    opts: KernelOptions,
) -> ResponseTables {
    let n_segments = segments.n_segments;
    let n_times = times.len();
    let gauss = GaussLegendre::new(opts.gauss_points);
    let gauss_self = GaussLegendre::new(8);
    let max_time = times[n_times - 1];
    let inverse_diffusion_length = |time: f64| 1.0 / (2.0 * (rock.diffusivity * time).sqrt());

    // ---- self responses ------------------------------------------------
    let mut self_step_response = vec![0.0; n_segments * n_times];
    self_step_response
        .par_chunks_mut(n_times)
        .enumerate()
        .for_each(|(i, row)| {
            let (radius, length) = (segments.radius[i], segments.length(i));
            let mut image_quadrature = LineQuadrature::default();
            if opts.image {
                image_quadrature.push_segment(
                    segments.midpoint(i),
                    mirror(segments.start(i)),
                    mirror(segments.end(i)),
                    radius,
                    opts.image_sign,
                    rock.conductivity,
                    &gauss,
                    &opts,
                );
            }
            for (value, &time) in row.iter_mut().zip(times) {
                *value = cylinder.eval(rock.diffusivity * time / (radius * radius)) / rock.conductivity
                    + finite_length_correction(length, rock, time, &gauss_self)
                    + image_quadrature.eval(inverse_diffusion_length(time));
            }
        });
    // direct self response at max_time (reference level for pair screening)
    let self_step_at_max_time: Vec<f64> = (0..n_segments)
        .map(|i| {
            let radius = segments.radius[i];
            cylinder.eval(rock.diffusivity * max_time / (radius * radius)) / rock.conductivity
                + finite_length_correction(segments.length(i), rock, max_time, &gauss_self)
        })
        .collect();

    // ---- neighbour screening (CSR rows) ----------------------------------
    let beta_at_max_time = inverse_diffusion_length(max_time);
    let neighbour_rows: Vec<Vec<i64>> = (0..n_segments)
        .into_par_iter()
        .map(|i| {
            let receiver = segments.midpoint(i);
            let receiver_radius = segments.radius[i];
            let threshold = opts.screening_tolerance * self_step_at_max_time[i];
            let mut quadrature = LineQuadrature::default();
            let mut neighbours = Vec::new();
            for j in 0..n_segments {
                if j == i {
                    continue;
                }
                let (start, end) = (segments.start(j), segments.end(j));
                let source_length = distance(start, end);
                // cheap upper bound: whole segment at its closest distance
                let closest = point_segment_distance(receiver, start, end);
                let min_distance = (closest.powi(2) + receiver_radius * receiver_radius).sqrt();
                let upper_bound = source_length * erfc(min_distance * beta_at_max_time)
                    / (4.0 * PI * rock.conductivity * min_distance);
                if upper_bound < threshold {
                    continue;
                }
                quadrature.clear();
                let conductivity = rock.conductivity;
                quadrature.push_segment(
                    receiver,
                    start,
                    end,
                    receiver_radius,
                    1.0,
                    conductivity,
                    &gauss,
                    &opts,
                );
                if quadrature.eval(beta_at_max_time) >= threshold {
                    neighbours.push(j as i64);
                }
            }
            neighbours
        })
        .collect();
    let mut pair_row_offsets = Vec::with_capacity(n_segments + 1);
    pair_row_offsets.push(0i64);
    let mut pair_columns = Vec::new();
    let mut pair_receiver = Vec::new();
    for (i, neighbours) in neighbour_rows.iter().enumerate() {
        pair_columns.extend_from_slice(neighbours);
        pair_receiver.extend(std::iter::repeat_n(i, neighbours.len()));
        pair_row_offsets.push(pair_columns.len() as i64);
    }

    // ---- neighbour step responses -----------------------------------------
    let n_pairs = pair_columns.len();
    let mut pair_step_response = vec![0.0; n_pairs * n_times];
    pair_step_response
        .par_chunks_mut(n_times.max(1))
        .enumerate()
        .for_each(|(pair, row)| {
            let i = pair_receiver[pair];
            let j = pair_columns[pair] as usize;
            let receiver = segments.midpoint(i);
            let receiver_radius = segments.radius[i];
            let mut quadrature = LineQuadrature::default();
            quadrature.push_segment(
                receiver,
                segments.start(j),
                segments.end(j),
                receiver_radius,
                1.0,
                rock.conductivity,
                &gauss,
                &opts,
            );
            if opts.image {
                quadrature.push_segment(
                    receiver,
                    mirror(segments.start(j)),
                    mirror(segments.end(j)),
                    receiver_radius,
                    opts.image_sign,
                    rock.conductivity,
                    &gauss,
                    &opts,
                );
            }
            for (value, &time) in row.iter_mut().zip(times) {
                *value = quadrature.eval(inverse_diffusion_length(time));
            }
        });

    ResponseTables {
        n_segments,
        n_times,
        self_step_response,
        pair_row_offsets,
        pair_columns,
        pair_step_response,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts() -> KernelOptions {
        KernelOptions {
            gauss_points: 6,
            point_source_ratio: 10.0,
            max_panels: 64,
            image: false,
            image_sign: -1.0,
            screening_tolerance: 0.0,
        }
    }

    #[test]
    fn collinear_neighbour_matches_closed_form() {
        // Steady limit (t -> inf): F = 1/(4 pi k) * ln((s2 + sqrt(s2^2+r^2)) / (s1 + sqrt(s1^2+r^2)))
        let conductivity = 2.5;
        let gauss = GaussLegendre::new(6);
        let mut quadrature = LineQuadrature::default();
        let (radius, length) = (0.1, 50.0);
        quadrature.push_segment(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -25.0],
            [0.0, 0.0, -75.0],
            radius,
            1.0,
            conductivity,
            &gauss,
            &opts(),
        );
        let numerical = quadrature.eval(0.0);
        let (near_distance, far_distance) = (25.0f64, 25.0 + length);
        let exact = ((far_distance + (far_distance * far_distance + radius * radius).sqrt())
            / (near_distance + (near_distance * near_distance + radius * radius).sqrt()))
        .ln()
            / (4.0 * PI * conductivity);
        assert!(
            ((numerical - exact) / exact).abs() < 1e-8,
            "numerical={numerical} exact={exact}"
        );
    }

    #[test]
    fn finite_length_correction_vanishes_at_short_times() {
        let gauss = GaussLegendre::new(8);
        let rock = Rock {
            diffusivity: 1e-6,
            conductivity: 2.0,
        };
        assert_eq!(finite_length_correction(50.0, rock, 3600.0, &gauss), 0.0);
        assert!(finite_length_correction(50.0, rock, 3.15e9, &gauss) < 0.0);
    }
}
