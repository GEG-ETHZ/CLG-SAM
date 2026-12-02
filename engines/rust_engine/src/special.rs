//! Special functions and quadrature rules shared by the Green's function kernels.
//!
//! * `erfc` — complementary error function. By default this is the platform C
//!   math library implementation (glibc / macOS libm / UCRT), accurate to
//!   ~1 ulp. The feature `pure-erfc` switches to a dependency-free
//!   series/continued-fraction version.
//! * `GaussLegendre` — n-point rule on [-1, 1] by the Golub–Welsch eigenvalue
//!   method (identical algorithm in the NumPy reference).

#[cfg(not(feature = "pure-erfc"))]
mod sys {
    extern "C" {
        pub fn erfc(x: f64) -> f64;
    }
}

/// Complementary error function erfc(x) = 1 - erf(x).
#[inline(always)]
#[cfg(not(feature = "pure-erfc"))]
pub fn erfc(x: f64) -> f64 {
    // SAFETY: `erfc` from the C math library is a pure function of its
    // argument with no preconditions, global state or aliasing.
    unsafe { sys::erfc(x) }
}

#[inline(always)]
#[cfg(feature = "pure-erfc")]
pub fn erfc(x: f64) -> f64 {
    erfc_pure(x)
}

/// Pure-Rust erfc: positive-term series for |x| < 2, Lentz continued
/// fraction otherwise. Relative accuracy ~1e-12 over the range used here.
pub fn erfc_pure(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc_pure(-x);
    }
    const FRAC_2_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;
    if x < 2.0 {
        // erf(x) = 2/sqrt(pi) e^{-x^2} sum_n 2^n x^{2n+1} / (1*3*...*(2n+1))
        let x_squared = x * x;
        let mut term = x;
        let mut sum = x;
        let mut term_index = 0.0;
        while term > 1e-17 * sum {
            term_index += 1.0;
            term *= 2.0 * x_squared / (2.0 * term_index + 1.0);
            sum += term;
        }
        1.0 - FRAC_2_SQRT_PI * (-x_squared).exp() * sum
    } else {
        // erfc(x) = e^{-x^2}/sqrt(pi) * 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + ...))))
        // modified Lentz algorithm: value = continued fraction, c and d its running ratios
        let tiny = 1e-300;
        let mut value = x;
        let mut lentz_c = x;
        let mut lentz_d = 0.0;
        for k in 1..500 {
            let partial_numerator = 0.5 * k as f64;
            lentz_d = x + partial_numerator * lentz_d;
            if lentz_d.abs() < tiny {
                lentz_d = tiny;
            }
            lentz_c = x + partial_numerator / lentz_c;
            if lentz_c.abs() < tiny {
                lentz_c = tiny;
            }
            lentz_d = 1.0 / lentz_d;
            let correction = lentz_c * lentz_d;
            value *= correction;
            if (correction - 1.0).abs() < 1e-16 {
                break;
            }
        }
        (-x * x).exp() / (std::f64::consts::PI.sqrt() * value)
    }
}

/// Gauss–Legendre nodes and weights on [-1, 1] by the Golub–Welsch method.
///
/// The nodes are the eigenvalues of the symmetric tridiagonal Jacobi matrix of
/// the Legendre three-term recurrence (zero diagonal, off-diagonal
/// `b_k = k / sqrt(4 k^2 - 1)`), and each weight is `2 v_0^2`, where `v_0` is
/// the first component of the normalised eigenvector (Golub & Welsch 1969).
/// The small dense eigenproblem is solved with cyclic Jacobi rotations
/// (Golub & Van Loan, *Matrix Computations*, Alg. 8.5.2). The same algorithm
/// is used by the NumPy reference.
#[derive(Clone, Debug)]
pub struct GaussLegendre {
    pub nodes: Vec<f64>,
    pub weights: Vec<f64>,
}

impl GaussLegendre {
    pub fn new(order: usize) -> Self {
        let n = order;
        assert!(n >= 1, "Gauss-Legendre order must be >= 1");
        // Jacobi matrix (row-major n x n) and eigenvector accumulator
        let mut matrix = vec![0.0f64; n * n];
        let mut eigenvectors = vec![0.0f64; n * n];
        for i in 0..n {
            eigenvectors[i * n + i] = 1.0;
        }
        for k in 1..n {
            let k_float = k as f64;
            let off_diagonal = k_float / (4.0 * k_float * k_float - 1.0).sqrt();
            matrix[(k - 1) * n + k] = off_diagonal;
            matrix[k * n + k - 1] = off_diagonal;
        }
        for _sweep in 0..100 {
            let mut off_diagonal_norm = 0.0;
            for i in 0..n {
                for j in (i + 1)..n {
                    off_diagonal_norm += matrix[i * n + j] * matrix[i * n + j];
                }
            }
            if off_diagonal_norm < 1e-32 {
                break;
            }
            for p in 0..n {
                for q in (p + 1)..n {
                    let pivot = matrix[p * n + q];
                    if pivot == 0.0 {
                        continue;
                    }
                    // symmetric 2x2 Schur decomposition: zero matrix[p][q]
                    let cot_two_angle = (matrix[q * n + q] - matrix[p * n + p]) / (2.0 * pivot);
                    let tangent = if cot_two_angle >= 0.0 {
                        1.0 / (cot_two_angle + (1.0 + cot_two_angle * cot_two_angle).sqrt())
                    } else {
                        -1.0 / (-cot_two_angle + (1.0 + cot_two_angle * cot_two_angle).sqrt())
                    };
                    let cosine = 1.0 / (1.0 + tangent * tangent).sqrt();
                    let sine = tangent * cosine;
                    // A <- A J  (columns p, q)
                    for k in 0..n {
                        let (column_p, column_q) = (matrix[k * n + p], matrix[k * n + q]);
                        matrix[k * n + p] = cosine * column_p - sine * column_q;
                        matrix[k * n + q] = sine * column_p + cosine * column_q;
                    }
                    // A <- J^T A  (rows p, q)
                    for k in 0..n {
                        let (row_p, row_q) = (matrix[p * n + k], matrix[q * n + k]);
                        matrix[p * n + k] = cosine * row_p - sine * row_q;
                        matrix[q * n + k] = sine * row_p + cosine * row_q;
                    }
                    // V <- V J
                    for k in 0..n {
                        let (vector_p, vector_q) = (eigenvectors[k * n + p], eigenvectors[k * n + q]);
                        eigenvectors[k * n + p] = cosine * vector_p - sine * vector_q;
                        eigenvectors[k * n + q] = sine * vector_p + cosine * vector_q;
                    }
                }
            }
        }
        let mut node_weight_pairs: Vec<(f64, f64)> = (0..n)
            .map(|k| (matrix[k * n + k], 2.0 * eigenvectors[k] * eigenvectors[k]))
            .collect();
        node_weight_pairs.sort_by(|first, second| first.0.total_cmp(&second.0));
        GaussLegendre {
            nodes: node_weight_pairs.iter().map(|pair| pair.0).collect(),
            weights: node_weight_pairs.iter().map(|pair| pair.1).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erfc_pure_matches_libm() {
        let mut x = -3.0;
        while x < 12.0 {
            let libm_value = erfc(x);
            let pure_value = erfc_pure(x);
            let relative_error = ((libm_value - pure_value) / libm_value.max(1e-300)).abs();
            assert!(
                relative_error < 1e-12,
                "x={x} libm={libm_value} pure={pure_value} rel={relative_error}"
            );
            x += 0.0137;
        }
    }

    #[test]
    #[allow(clippy::excessive_precision)] // reference values as tabulated, all digits kept
    fn gauss_legendre_matches_tabulated_nodes() {
        let gauss = GaussLegendre::new(6);
        let expected_nodes = [0.2386191860831969, 0.6612093864662645, 0.9324695142031521];
        let expected_weights = [0.4679139345726910, 0.3607615730481386, 0.1713244923791704];
        for i in 0..3 {
            assert!(
                (gauss.nodes[3 + i] - expected_nodes[i]).abs() < 1e-14
                    && (gauss.nodes[2 - i] + expected_nodes[i]).abs() < 1e-14
            );
            assert!(
                (gauss.weights[3 + i] - expected_weights[i]).abs() < 1e-14
                    && (gauss.weights[2 - i] - expected_weights[i]).abs() < 1e-14
            );
        }
        let one_point = GaussLegendre::new(1);
        assert_eq!((one_point.nodes[0], one_point.weights[0]), (0.0, 2.0));
    }

    #[test]
    fn gauss_legendre_integrates_polynomials_exactly() {
        let gauss = GaussLegendre::new(6);
        // exact for degree <= 11: int_{-1}^{1} x^10 dx = 2/11
        let integral: f64 = gauss
            .nodes
            .iter()
            .zip(&gauss.weights)
            .map(|(x, w)| w * x.powi(10))
            .sum();
        assert!((integral - 2.0 / 11.0).abs() < 1e-14);
        let weight_sum: f64 = gauss.weights.iter().sum();
        assert!((weight_sum - 2.0).abs() < 1e-14);
    }
}
