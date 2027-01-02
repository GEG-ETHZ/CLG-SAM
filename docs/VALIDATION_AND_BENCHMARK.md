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

The benchmark runs two storage cycles with water at 150 bar inlet pressure:
1. charging at 160 °C for 3 days;
2. a 12 h shut-in soak;
3. extraction with 35 °C injection for 3 days.

That is 624 steps of 30 min each, run on both topologies with the Rust engine. The flow is 25 kg/s in the U-loop and 15 kg/s in the coaxial well. The water stays liquid everywhere and every step converges, so the timings are not affected by states that the single-phase model does not cover. The U-loop keeps equal segments of up to 100 m (no shorter ones at the junctions), so that timings can be compared between versions. A 5-year stress test of the engine follows. Every result is checked against the NumPy/SciPy reference implementation.

The full report goes to `results/benchmark_report.md` and the figures to `results/`. These outputs are generated locally and are not version-controlled.

The Rust engine uses all CPUs by default. Set `RAYON_NUM_THREADS` to limit it; the benchmark's `--threads` option does this.

The numbers below were measured on an Apple-silicon Mac with 16 logical CPUs, using all 16 threads.

### Coupled simulations (wall time per run)

| case | wall | rock model (tables + history) | CoolProp | assembly + sparse solves | energy-balance residual |
|---|---|---|---|---|---|
| U-loop, 3 laterals, 130 cells | 0.91 s | 83 ms | 0.21 s | 0.16 s | 3.8e-8 |
| Coaxial, vertical + 1 km horizontal, 120 cells | 0.76 s | 40 ms | 0.18 s | 0.12 s | 2.6e-7 |

The Rust engine matches the NumPy/SciPy reference:
- response tables to better than 1e-15;
- history term to about 2e-15 (1e-14 in the stress test below);
- 3D rock field to about 3e-13 K, against disturbances of up to 87 K in the rock (near the injector toe of the U-loop, where the equal segments exaggerate them, [METHODOLOGY.md §2](METHODOLOGY.md#2-geometry-and-discretisation)). The report prints 156 K, because its comparison also uses grid points inside the boreholes.

At these problem sizes the rock model takes 5–9 % of the wall time. The wellbore assembly and sparse solve run in the Rust engine, about 3 (U-loop) to 3.5 times (coaxial) faster than the NumPy/SciPy reference (`--engines Rust,NumPy`). Most of the remaining time is CoolProp and the Python Picard loop.

On the template U-loop case (21 days, 504 hourly steps), the isolated engine kernels run faster than the NumPy reference by:
- about 100× for the response tables;
- about 6× for the history term, evaluated with the complete history of 504 blocks (0.19 ms instead of 1.1 ms per step);
- about 35× for the 3D rock field (400 points).

Use `viz.plot_runtime` to measure this on your own case.

### Engine stress test (130 elements, 1826 daily steps, seasonal bi-directional flux)

| variant | table build | history march (1825 steps, no merging) | 3D field (1029 pts × 5 yr) |
|---|---|---|---|
| screened (750 interacting pairs, 1 MB) | 1.1 ms | 0.76 s | 119 ms |
| dense (all 16 770 pairs, 17 MB) | 3.6 ms | 1.0 s | – |

The tables are stored on a logarithmic time grid, so their size does not grow with the number of steps. With pulse merging, the same 5-year march keeps 86 blocks instead of 1825 and takes 0.08 s.
