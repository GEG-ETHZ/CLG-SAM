# Validation and benchmark

This page shows how CLG-SAM compares with NREL's SBT code and how fast its engines are. The theory behind both comparisons is in [METHODOLOGY.md §8–9](METHODOLOGY.md#8-verification).

## Validation against NREL SBT v1

Script: [validation/compare_with_nrel_sbt.py](../validation/compare_with_nrel_sbt.py).

NREL's reference `SBT.py` is **not distributed** with this repository. To run the validation, download it from [github.com/NREL/SBT](https://github.com/NREL/SBT). Then either place it at the default location, `SupplementaryMaterial/github-NatLabRockies-SBT/SBT.py`, or pass its path as the first argument:

```bash
uv run just validate path/to/SBT.py --plot results/validation_nrel_sbt.png
# or: uv run python validation/compare_with_nrel_sbt.py path/to/SBT.py --plot results/validation_nrel_sbt.png
```

If the file is missing, the script prints these instructions and exits with status 2. It patches a few NumPy-1 idioms of the reference script in memory only; the file on disk is never modified.

The comparison uses NREL's reference `SBT.py` with its own example geometries, constant properties and the same hourly grid over 30 days. To make the closures match, CLG-SAM runs with Dittus–Boelter, an open hole and no image source.

| case | max \|ΔT_out\| after day 1 | T_out at 30 d: NREL / CLG-SAM |
|---|---|---|
| coaxial CXA, 2 km | 0.18 K | 31.06 / 31.21 °C |
| U-loop, 3 laterals | 1.96 K (early transient) | 93.52 / 94.14 °C |

The remaining U-loop offset (0.7 %) comes from the fluid discretisation, not the rock kernels:
- Doubling the kernel quadrature and disabling screening changes nothing.
- Refining CLG-SAM's cells from 100 m down to 12.5 m converges to **94.24 ± 0.01 °C**.
- An upwind variant of the scheme converges toward that same value from below.
- SBT v1 differences the fluid with first-order upwinding on its native 100 m elements, which explains the lower 93.52 °C.

The figure `results/validation_nrel_sbt.png` is written when you pass `--plot`. To compare on one of your own input files instead, use `--case my_case.yaml`.

## Engine benchmark

```bash
uv run just benchmark
# or: uv run clg-sam benchmark
```

The benchmark runs two cycles of:
1. water charging at 160 °C for 3 days;
2. a 12 h shut-in soak;
3. sCO₂ extraction at 35 °C for 3 days.

That is 624 steps of 30 min each, run on both topologies with the Rust engine. A 5-year stress test of the engine follows. Every result is checked against the NumPy/SciPy reference implementation.

The full report goes to `results/benchmark_report.md` and the figures to `results/`. These outputs are generated locally and are not version-controlled.

The Rust engine uses all CPUs by default. Set `RAYON_NUM_THREADS` to limit it; the benchmark's `--threads` option does this.

The numbers below were measured on an Apple-silicon Mac with 16 logical CPUs, using all 16 threads.

### Coupled simulations (wall time per run)

| case | wall | rock model (tables + history) | CoolProp | assembly + sparse solves | energy-balance residual |
|---|---|---|---|---|---|
| U-loop, 3 laterals, 130 cells | 1.14 s | 85 ms | 0.28 s | 0.21 s | 1.3e-6 |
| Coaxial, vertical + 1 km horizontal, 120 cells | 1.03 s | 41 ms | 0.25 s | 0.18 s | 2.6e-5 |

The Rust engine matches the NumPy/SciPy reference:
- response tables to about 1e-15;
- history term to about 4e-15;
- 3D rock field to about 2e-13 K, against disturbances of up to 90 K.

At these problem sizes the rock model takes about 7 % of the wall time. The wellbore assembly and sparse solve run in the Rust engine, 2.8 times faster than the NumPy/SciPy reference. Most of the remaining time is CoolProp and the Python Picard loop.

On the template U-loop case (21 days, 504 hourly steps), the isolated engine kernels run faster than the NumPy reference by:
- about 130× for the response tables;
- about 20× for the 3D rock field.

The history kernel itself is a short dot product per element pair (about 2 µs per step here) in both engines.

Use `viz.plot_runtime` to measure this on your own case.

### Engine stress test (130 elements, 1826 daily steps, seasonal bi-directional flux)

| variant | table build | history march (1825 steps, no merging) | 3D field (1029 pts × 5 yr) |
|---|---|---|---|
| screened (750 interacting pairs, 1 MB) | 1.1 ms | 0.76 s | 119 ms |
| dense (all 16 770 pairs, 17 MB) | 3.6 ms | 1.0 s | – |

The tables are stored on a logarithmic time grid, so their size does not grow with the number of steps. With pulse merging, the same 5-year march keeps 86 blocks instead of 1825 and takes 0.08 s.
