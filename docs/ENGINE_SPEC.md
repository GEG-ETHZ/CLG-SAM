# Engine specification

The Rust engine (`engines/rust_engine`) and the NumPy reference (`src/clg_sam/backends/numpy_backend.py`, and `solve_energy_numpy` in `src/clg_sam/fluid_dynamics.py` for the wellbore system) both implement the algorithm below, step for step. The quadrature panels, the point-source switch and the screening are identical, so the two agree to round-off (about 1e-13 relative). Any difference larger than that is a bug.

## Conventions

| quantity | meaning | units |
|---|---|---|
| element `j` | straight segment `a_j → b_j`, length `L_j`, rock-face radius `r_j`, midpoint `x_j` | m |
| `z` | elevation, axis points up, ground surface at `z = 0` | m |
| `q_j^k` | heat **extraction** per unit length on element `j` during step `k`. It is positive when heat flows from the rock into the fluid and negative while hot fluid charges the rock | W/m |
| `F_ij(t)` | step response: the drop in borehole-wall temperature at `x_i` for a unit step of `q_j` switched on at `t = 0` | m K/W |
| `α`, `k` | rock diffusivity and conductivity | m²/s, W/m/K |
| `β(t)` | `1 / (2 √(α t))` | 1/m |

`erfc` is SciPy's `scipy.special.erfc` in the NumPy reference and the pure-Rust `erfc` of the [`libm`](https://crates.io/crates/libm) crate (a port of the FreeBSD/fdlibm code, about 1 ulp) in the Rust engine. The Rust engine does not call the C library of the operating system for `erfc`, so `erfc` gives the same values on Linux, macOS and Windows. Other math functions (`ln`, `exp`, `powf`) and the sparse solver still come from the platform or vary by CPU, so results can still differ between platforms in the last digits. `engine_info()["erfc"]` reports `"libm-crate"`.

## Green's functions

**Self response** (Beckers et al. 2015, Eq. 2.14). It is the infinite cylindrical surface source plus the finite-length correction (two semi-infinite line sources removed):

```
F_ii(t) = g_cyl(α t / r_i²) / k  −  1/(2πk) · I(w0)

I(w0)   = ∫_{w0}^{∞} erfc(w)/w dw,   w0 = L_i / (4 √(α t))
```

- `g_cyl(Fo) = 2/π³ ∫₀^∞ (1 − e^{−u²Fo}) / (u³ (J₁²(u) + Y₁²(u))) du` is tabulated once, in Python with SciPy, on a uniform `log10 Fo` grid from 1e-6 to 1e10 with 801 points. The engines interpolate it linearly in `log10 Fo`.
  - Below the table they use `g ∝ √Fo` (plane wall).
  - Above the table they continue with slope `1/(4π)` per `ln Fo` (line source).
- With `self_response = "line"` the table holds the infinite line source at the wall, `g_ils(Fo) = E₁(1/(4 Fo)) / (4π)` (SciPy `exp1`, same grid); the engines are unchanged.
- `I(w0)` uses the substitution `w = e^y` and is integrated over `[ln w0, ln 6]` with composite 8-point Gauss–Legendre. There are `⌈ln 6 − ln w0⌉` panels. If `w0 ≥ 6`, then `I = 0`.

**Neighbour response** (`i ≠ j`). It is the far-field point-source kernel integrated along the source element (Beckers 2015, Table 2, "FLS"):

```
F_ij(t) = 1/(4πk) ∫₀^{L_j} erfc(ρ(s) β(t)) / ρ(s) ds,     ρ(s) = √(|x_i − y_j(s)|² + r_i²)
```

The quadrature is reduced once per pair to the form `F(t) = Σ_q c_q erfc(r_q β(t))`:

1. Let `d_c = √(|x_i − x_j|² + r_i²)`. If `d_c > point_source_ratio · L_j`, use a single point source: `r = d_c`, `c = L_j / (4πk d_c)`.
2. Otherwise, let `d_min = √(dist(x_i, segment j)² + r_i²)`. Use `n_pan = clamp(⌈L_j / d_min⌉, 1, max_panels)` equal panels, each with `gauss_points`-point Gauss–Legendre: `r_q = ρ(s_q)` and `c_q = w_q / (4πk r_q)`.

**Image source** (`surface` = `"isothermal"` or `"insulated"`). Each element `j`, including the element itself, also contributes its mirror `(x, y, z) → (x, y, −z)` with coefficient sign `image_sign`: −1 keeps the ground surface `z = 0` at its undisturbed temperature, +1 makes it insulated (zero heat flux). `surface = "none"` uses no image (infinite medium).

**Gauss–Legendre nodes and weights** come from the Golub–Welsch method. The nodes are the eigenvalues of the symmetric tridiagonal Jacobi matrix of the Legendre recurrence, which has a zero diagonal and off-diagonal entries `b_k = k / √(4k² − 1)`. Each weight is `2 v₀²`, where `v₀` is the first component of the normalised eigenvector. The eigenproblem is solved with cyclic Jacobi rotations (Golub & Van Loan, Alg. 8.5.2) until the off-diagonal norm² is below 1e-32, and the nodes are then sorted in ascending order.

## Response tables (time grid `t_g`, `G` points)

1. **Time grid.** The Python side builds `t_g` uniform in `ln t` with `time_points_per_decade` points per decade (default 32), from half the shortest time step to twice the simulated time, plus one spare point at each end (`rock_sbt.time_grid`).
2. **Self.** `F_ii(t_g)` is the cylinder term, plus the finite-length correction, plus the image quadrature.
3. **Screening.** Let `t_max = t_G`. A pair `(i, j)` is kept if `F_ij^direct(t_max) ≥ screening_tolerance · F_ii^direct(t_max)`. Here "direct" means no image and, for the self term, cylinder plus correction only. A cheap upper bound `L_j erfc(d_min β) / (4πk d_min)` rejects most pairs first. `F` grows monotonically with `t`, so screening at `t_max` is conservative.
4. **Storage.** Step responses (not pulses) are stored: self `[N, G]`, neighbour pairs in CSR form by receiving element (`pair_row_offsets[N+1]`, `pair_columns[P]`, both 0-based `int64`) with `[P, G]` values. Both are row-major (time-contiguous).

## Interpolation (identical in both engines)

`F(τ)` at any time is a 4-point Lagrange interpolation in `u = ln τ` on the uniform grid:

```
u = (ln τ − ln t_0) / h,   i = clamp(⌊u⌋, 1, G − 3),   s = u − i
w = [ −s(s−1)(s−2)/6,  (s+1)(s−1)(s−2)/2,  −(s+1)s(s−2)/2,  (s+1)s(s−1)/6 ]   on nodes i−1 … i+2
```

With 32 points per decade the interpolation error is below about 1e-7 of `F_ii` for neighbour responses; the self response is limited at about 3e-5 by the linear interpolation of the cylinder table.

## History (any step lengths, optional merging)

The completed history is a list of blocks `[t_b, t_{b+1})` with constant extraction `q_b`. Without merging, every time step is one block. At the end `t` of the current step, the wall-temperature drop of past blocks is written in step-change form,

```
h_i = Σ_k Σ_j (q_j,k − q_j,k−1) F_ij(t − t_k)          (q_j,−1 = 0, and q = 0 after the last block)
```

The engine receives the block boundaries `block_bounds[n_blocks + 1]`, the block extraction `block_heat_flux[n_blocks, N]` (block-major) and the current time `current_time`. It turns them into grid coefficients with the interpolation weights, `Q_jg = Σ_k (q_j,k − q_j,k−1) w_kg` (the weights of each boundary are computed once and shared by all elements), and computes

```
h_i = Σ_g [ F_ii(t_g) Q_ig + Σ_{p ∈ row(i)} F_p(t_g) Q_col(p),g ]
```

The work per step is `O(N · n_blocks + (N + P) · G)`. With merging, `n_blocks` grows only logarithmically, so the work hardly grows with the number of steps. The current step is the sparse matrix `A_ij = F_ij(Δt_now)` (`response_matrix`; interpolated, rebuilt when the step length changes). The wellbore solver treats it implicitly, with `T0` the undisturbed rock temperature (`initial_rock_temperature`) and `h` the history term (`history_term()`):

```
T_b,i = T0(z_i) − h_i − (A q)_i
```

**Merging (load aggregation, `merge_pulses = true`).** After every step, adjacent blocks are merged from the oldest end while the merged block is at most `merge_ratio` times its age:

```
merge blocks b, b+1  if  t_{b+2} − t_b ≤ merge_ratio · (t_now − t_{b+2}),     q = duration-weighted mean
```

The time integral of `q` (the energy) is conserved exactly, and the number of blocks grows only logarithmically with time. The merge works in place on the block buffers (`merge_blocks(block_bounds, block_heat_flux, n_blocks, current_time, merge_ratio) → n_blocks`). The rule follows the time-domain pulse combination of Beckers et al. (2015) and the multiple-load-aggregation schemes for ground heat exchangers (Bernier et al. 2004; Claesson & Javed 2012).

## 3D rock-temperature field

The temperature change at arbitrary points at time `t` is a direct space–time superposition of step increments of the block history `block_heat_flux[N, K]` whose blocks start at `block_start_times[K]`:

```
ΔT(x) = − Σ_k Σ_j (q_j[k] − q_j[k−1]) F_j(x, t − t_start[k])
```

- The source quadrature is the same as above, with radial regularisation `r_j`.
- The image term is optional.
- Negligible terms are skipped. With `β_k = 1 / (2 √(α (t − t_start[k])))`, a term `c_q erfc(r_q β_k)` with `r_q β_k ≥ 6` (`NEGLIGIBLE_ERFC_ARGUMENT`; `erfc(6) = 2.15e-17`) is taken as zero and `erfc` is not evaluated. Both engines apply the same rule, so they agree to round-off; against the plain sum each skipped term is below `2.2e-17 |c_q Δq|`.
  - A source element whose distance from the point exceeds `12 √(α (t − min_k t_start[k]))` (the oldest block) is skipped whole.
  - The blocks are in time order, so `β_k` grows with `k`. Once `min_q r_q · β_k ≥ 6` for a source, every later block is negligible too, and the Rust engine stops the loop over blocks for that source (the result is the same as skipping term by term).
- With merging enabled, the stored per-step history is merged with the same rule before the evaluation.

The loops are parallel over points, with rayon work stealing.

## Wellbore energy + rock system

Each Picard iteration solves one sparse linear system: the energy rows of every non-inlet node and the rock coupling rows. Their equations are listed in `solve_energy_numpy` (`src/clg_sam/fluid_dynamics.py`) and in docs/METHODOLOGY.md §5.

Python computes the physical coefficients, with the same arrays for both engines. They travel in two dictionaries built in `src/clg_sam/fluid_dynamics.py`: `system` (index arrays, built once per run by `_system()`) and `coefficients` (built every iteration by `system_coefficients()`). `backends/rust_backend.py` passes them to the Rust function `solve_energy` **positionally, in a fixed order**; the dictionary keys and the Rust parameters have the same names, and the NumPy reference reads the same keys. In that order:

- `system`: `node_unknown_index`, `cell_upstream_node`, `cell_downstream_node`, `rock_element_cell`, `pair_annulus_cell`, `pair_tube_cell`, `mixing_node`, `mixing_offsets`, `mixing_inflow_nodes`, `n_node_unknowns`, `n_unknowns`, `solid_temperature_offset`, `rock_face_heat_offset`, `tube_wall_temperature_offset`, `rock_layers_store_heat`, `tube_wall_stores_heat`;
- per cell: storage `ρAL/Δt` (`fluid_storage_coefficient`), mass flow (`cell_mass_flow`), exchange weight `θ_c` (`exchange_weight`), right-hand side (`cell_right_hand_side`) and length (`cell_length`);
- per node: the linearisation `T = a + b h` (`temperature_enthalpy_slope` = b, `temperature_intercept` = a); mixing weights (`mixing_weights`);
- per rock element: resistances `R_1` and `R_2` (`fluid_side_resistance`, `rock_side_resistance`), the solid capacity `C/Δt` (`solid_capacity_rate`) and `T_s^old` (`solid_temperature_old`);
- per coaxial pair: conductances (`annulus_conductance`, `tube_conductance`), the tube-wall capacity `C/Δt` (`tube_wall_capacity_rate`) and `T_w^old` (`tube_wall_temperature_old`);
- the sparse current-pulse matrix `A` in CSR form (`response_matrix_indptr`, `response_matrix_indices`, `response_matrix_values`), `T0` (`initial_rock_temperature`) and the history term (`history_term`);
- the inlet: `inlet_temperature`, `inlet_enthalpy`.

The engine then:
1. assembles the triplets row by row (`add_enthalpy_term`, `add_temperature_term`, and `add_exchange_temperature_term` for the θ-weighted exchange temperature; NumPy: `add_enthalpy_terms`, `add_temperature_terms`, `add_exchange_temperature_terms`);
2. sums duplicates into a compressed-column matrix;
3. solves it with a sparse LU factorisation (Rust: faer, with partial pivoting and a fill-reducing ordering; NumPy: SciPy/SuperLU).

The unknowns are ordered as: enthalpy of every non-inlet node, `q_f` of every rock element, then, with layer heat storage, `T_s` and `q_r` of every rock element and `T_w` of every coaxial pair. The offsets of these blocks are `solid_temperature_offset`, `rock_face_heat_offset` and `tube_wall_temperature_offset`.
