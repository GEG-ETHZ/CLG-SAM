# Methodology and user guide

This document explains what CLG-SAM computes and how: the equations, the methods, the numerical choices, and how to set up and run a simulation. Each topic also says how NREL's SBT code handles it, because that code is the established reference for the same theory.

Related documents:
- [INPUT_FILE.md](INPUT_FILE.md): every input key;
- [POSTPROCESSING.md](POSTPROCESSING.md): figures and output files;
- [ENGINE_SPEC.md](ENGINE_SPEC.md): the exact engine algorithm (quadrature rules, data layout).

## Contents

1. [What CLG-SAM models](#1-what-clg-sam-models)
2. [Geometry and discretisation](#2-geometry-and-discretisation)
3. [Rock model: semi-analytical Slender-Body Theory](#3-rock-model-semi-analytical-slender-body-theory)
4. [Wellbore model](#4-wellbore-model)
5. [Coupling of the wellbore and the rock](#5-coupling-of-the-wellbore-and-the-rock)
6. [Numerical methods](#6-numerical-methods)
7. [Running simulations](#7-running-simulations)
8. [Verification](#8-verification)
9. [Benchmarking](#9-benchmarking)
10. [Planned improvements](#10-planned-improvements)
11. [References](#11-references)

---

## 1. What CLG-SAM models

CLG-SAM simulates closed-loop geothermal systems (AGS): U-loops with any number of laterals, and coaxial (pipe-in-pipe) wells, with water or CO2. It is written for transient operation: heat storage and production, shut-ins, and changing schedules. It is an independent implementation, written from scratch, and has two coupled parts:

| part | what it computes | method | code |
|---|---|---|---|
| **wellbore model** | fluid pressure, enthalpy and temperature along every well, lateral and coaxial channel; wellhead conditions; fluid travel time | 1D finite-volume model: quasi-steady momentum, transient energy, real-fluid properties, optional heat storage in casing and cement | `fluid_dynamics.py`, `properties.py`, `geometry.py` |
| **rock model** | the borehole-wall temperature that results from the heat exchanged so far; the rock temperature anywhere | semi-analytical Slender-Body Theory (SBT): superposition of analytical heat-source solutions | `rock_sbt.py`, `backends/` (Rust engine and NumPy reference) |

The two parts exchange information in every time step. The wellbore model gives the heat flow into the rock, the rock model returns the wall temperature, and both are solved together until they agree (§5).

```
          heat flow q per metre of well  ──▶
wellbore model                                 rock model (SBT)
          ◀──  borehole-wall temperature T_b
```

**Main assumptions**

- The rock is homogeneous and isotropic, with constant properties, and transfers heat by conduction only (no groundwater flow). The undisturbed temperature is the geotherm $T_0(z) = T_\text{surface} + G\,\text{depth}$.
- The fluid flows in closed pipes as a single phase. Flow is one-dimensional along each channel, with properties averaged over the cross-section.
- The wells are slender: radius ≪ length. This is what allows the rock to be described by line and cylinder sources (§3).

**Compared with NREL's SBT.** NREL's `SBT.py` (Beckers et al. 2022) is a separate program built on the same rock theory, with its own wellbore model. It comes in two versions, v1 and v2 (§9.1). CLG-SAM uses it only as an independent reference (§9); none of its code is part of CLG-SAM. The main differences:

| | CLG-SAM | NREL SBT v1 | NREL SBT v2 |
|---|---|---|---|
| fluid properties | real fluid, varying with p and h (CoolProp) | constant | varying with T and p (tables) |
| pressure | computed (gravity, friction, acceleration) | not computed | computed (gravity, friction) |
| heat stored in the fluid | yes | yes | no (quasi-steady fluid) |
| operation | periods, operation file, step-by-step control, shut-in | variable flow and injection temperature | constant flow and injection temperature |
| casing, cement, insulation | resistances, optionally storing heat | open hole (coaxial: tube insulation) | open hole |
| ground surface | isothermal, insulated or none | none (infinite medium) | none |
| rock field anywhere | yes (sections, 3D, ParaView) | no | no |
| input | YAML / JSON file or Python | settings edited in the script | settings edited in the script |

---

## 2. Geometry and discretisation

**Trajectories.** Each well is a polyline in 3D (z up, ground surface at z = 0). Paths are given as vertical wells, point lists, CSV files, or directional surveys. Surveys are converted with the **minimum-curvature method** (Sawaryn & Thorogood 2005). Every path is resampled so that no segment is longer than `max_segment_length_m` (default 100 m).

**Shorter segments at the junctions.** The heat flux is uniform along a segment, and the wall temperature is matched at its midpoint only. At the two toes of a U-loop, where the injector or the producer meets the laterals, several segments draw heat from the same few metres of rock. With 100 m segments each of them draws its full heat flux there, and the rock close to the junction becomes far too cold (or too hot while charging): the model takes out more heat than the rock there can give. The segments next to a toe are therefore `junction_segment_length_m` long (default 2 m) and then double in length, 2, 4, 8, 16, ... m, until they reach the normal length. The heat flux can then fall towards the junction, as it does in reality. All points of the given paths are kept; next to a short segment between two given points, the lengths start again from twice that length. The first segment is never shorter than 10 borehole radii, the limit of slender-body theory.

In the 10-year example (`examples/uloop_circulation_10yr.yaml`, 30 °C injection), after 10 years:

| segments | number | outlet | heat extracted | coldest rock 0.5 / 1 m from the injector toe (any direction, outside the boreholes) | rock 5 m below the toe |
|---|---|---|---|---|---|
| uniform, up to 100 m (`junction_segment_length_m: 100`) | 160 | 73.54 °C | 237.3 GWh | −86 / −67 °C | 82.6 °C |
| uniform, 25 m | 592 | 73.41 °C | 236.5 GWh | −15 / −1 °C | 101.5 °C |
| first segment 10 m | 186 | 73.42 °C | 236.5 GWh | 9 / 20 °C | 105.5 °C |
| first segment 5 m | 192 | 73.42 °C | 236.5 GWh | 24 / 33 °C | 106.8 °C |
| **first segment 2 m (default)** | 206 | 73.42 °C | 236.5 GWh | 37 / 42 °C | 107.4 °C |
| first segment 1.5 m | 210 | 73.42 °C | 236.5 GWh | 40 / 43 °C | 107.4 °C |

The outlet temperature and the energy are converged to 0.02 °C and 0.1 %. After 10 years the rock temperature is converged from about 1 m outwards, not closer. Neighbouring laterals of this example are less than a borehole diameter apart over their first 0.5 m: there the boreholes physically overlap, and separate line sources cannot describe the rock between them. The field within about 0.5 m of the junction can therefore still pass the injection temperature, most in the first day after a start or a switch, when the heat flux is highest:

- In the 10-year example (30 °C injection) the coldest rock at 0.5 m falls to 14 °C and is above 30 °C after a week; at 0.2 m it falls to −20 °C and stays below 30 °C for about four months.
- In the production periods of the seasonal-storage example (30 °C injection) it falls to 11 °C at 0.5 m and −10 °C at 0.2 m, and is still slightly below 30 °C at the end of the three months. At 1 m it stays above 34 °C.
- While that example is charged at 130 °C, the hottest rock at 0.2 m reaches 140 °C and stays above 130 °C for up to 12 days. At 0.5 m it stays below 130 °C.

This is local: the outlet temperature is not sensitive to it.

Corners and bends without a junction need no shorter segments. In a U-loop with one lateral, where only two wells meet, they change the outlet by 0.01 K; they are used there too, so that all U-loops are treated alike. In the coaxial examples, shorter segments at the bends change the rock temperature there by less than 1 K and the outlet by 0.002 K, so coaxial wells keep equal segments.

**Flow network.** The loop is a graph of **nodes** and **cells**. A cell is the fluid volume between two nodes; it has a flow area, a hydraulic diameter, a length and an elevation change. Cells are grouped into **branches** (injector, laterals, producer, annulus, tube):

- **U-loop / multilateral:** the injector, any number of laterals and the producer are separate branches. The laterals start at the injector toe and end at the producer toe, where they are mixed.
- **Coaxial:** every depth interval has two cells, the annulus and the inner tube, which exchange heat with each other through the tube wall. Flow goes down the annulus and up the tube (`CXA`) or the reverse (`CXC`). The physics is explained in §4.9.

**Rock elements.** Every cell that touches the rock is one **rock element**: all U-loop cells, and the outer channel of a coaxial well. A rock element is a straight segment with the borehole radius (the rock-face radius, after casing and cement). These segments are the "slender bodies" of the rock model.

**Radial build-up.** Between the fluid and the rock face there is a series of thermal resistances per metre of well:

$$R = \frac{1}{2\pi r_\text{film} h} + \sum_\text{layers} \frac{\ln(r_\text{out}/r_\text{in})}{2\pi k_\text{layer}}$$

The first term is convection at the inner wall (§4.4); the sum covers casing, cement, insulation and any other layer. Layers given a density and a heat capacity also store heat (§4.5).

In a U-loop, `vertical_section` applies to the injector and the producer, and `lateral_section` to the laterals. `producer_section` gives the producer its own build-up, for example insulated tubing, and `depth_range_m: [top, bottom]` limits it to a depth interval (cells whose midpoint lies inside; elsewhere the producer keeps `vertical_section`).

Insulation pays off only where the produced fluid is hotter than the surrounding rock, i.e. in the upper part of the producer; deeper down it blocks a heat gain. Two examples:
- 2 km deep U-loop, 3 km lateral, 3 kg/s water (constant properties) injected at 30 °C, which arrives at 79 °C at the bottom of the producer: a 20 mm insulation layer (k = 0.02 W/m/K) over the whole producer raises the outlet temperature from 55 °C to 76 °C after 5 days.
- The 10-year example (`examples/uloop_circulation_10yr.yaml`) changed to 8 km deep wells 3 km apart, one straight lateral and 30 kg/s water injected at 60.65 °C and 100 bar for 25 years: a 10 mm insulation layer (k = 0.02 W/m/K) inside the casing of the producer's upper 2500 m raises the energy produced by 4.5 % (1159 → 1211 GWh); over the whole producer it lowers it by 15 % (990 GWh), because below about 2.5 km the rock is hotter than the produced fluid.

### 2.1 Where the wellbore diameter enters

The diameter affects the result in several places, so it can be optimised directly:

| where | effect of a larger diameter |
|---|---|
| flow area and velocity | lower velocity, lower friction loss, longer fluid travel time |
| friction (Reynolds number, relative roughness) | lower pressure drop |
| film coefficient (Reynolds number, hydraulic diameter) | changes the film resistance |
| layer resistances, $\ln(r_\text{out}/r_\text{in})$ | changes the conduction resistance |
| rock-face radius in the SBT self response (`self_response: "cylinder"`) | more heat-exchange surface, and more heat absorbed close to the well at short times |
| fluid volume (heat stored in the fluid) | slower start-up response |

For optimisation studies that include the diameter, use the default `self_response: "cylinder"`. It is the only option in which the borehole radius enters the rock's own response at all times, which matters most at short times and in cyclic operation (§3.3).

**Compared with NREL's SBT.** NREL builds its elements directly from the user's coordinate lists: one element per pair of consecutive points, with no resampling and no shorter elements at the junctions (for the same elements in CLG-SAM: `junction_segment_length_m` equal to `max_segment_length_m`). All laterals must have the same number of points. Its U-loop wells are open holes; in a coaxial well the tube wall has a thickness and an insulation conductivity.

---

## 3. Rock model: semi-analytical Slender-Body Theory

### 3.1 Idea and origin

The rock is never meshed. Because the heat equation in homogeneous rock is **linear**, the temperature response to any heat-extraction history is the **sum** of responses to simple building blocks. These blocks are known analytical solutions of the heat equation for a heat source shaped like a cylinder, a line, or a line segment.

**Where Slender-Body Theory comes from.** Slender-body theory (SBT) is a general asymptotic approach for bodies that are long in one dimension and thin in the other two. It is usually built from **matched asymptotic expansions** of an inner solution (close to the body) and an outer solution (far from it). It originated in fluid dynamics:
- Munk (1924) used slender-body approximations for the aerodynamic forces on airship hulls, and von Kármán (1927) represented such bodies by sources and dipoles on their axis;
- in Stokes flow it was developed by Cox (1970), Batchelor (1970) and Keller & Rubinow (1976), among others.

**Beckers, Koch & Tester (2015)** did not introduce SBT. They **derived SBT for transient heat conduction** from slender bodies into a conductive medium and gave its numerical implementation. That is the formulation CLG-SAM follows:
- **inner solution, near the well** (a few radii): heat flows radially and the well looks infinitely long, so a **2D cylinder solution** is used and the radius matters;
- **outer solution, far from the well**: the well is a **line of transient point sources in 3D** (Green's functions). This captures axial conduction, the ends of the wells, curvature, and the heat exchange between neighbouring wells and laterals;
- matching the two gives the element responses of §3.3–§3.4. CLG-SAM uses their self-response equation (their Eq. 2.14) and their source models (their Table 2).

Two things in CLG-SAM are our own implementation choices:
- how the pulses are tabulated and superposed in time, with any step lengths (§3.7);
- the merging of old pulses (§3.8). It corresponds to the time-domain combination of heat pulses in their "fast multipole" step.

### 3.2 Step response and superposition

For two rock elements $i$ and $j$, the **step response** $F_{ij}(t)$ [m K/W] is the drop of the wall temperature at the midpoint of element $i$, a time $t$ after element $j$ starts extracting 1 W per metre of well.

The heat extraction $q_j$ [W/m] is constant within each time step (positive when heat flows from the rock into the fluid, negative while hot fluid charges the rock). The history is therefore a staircase, and superposition gives the wall temperature at time $t$:

$$T_{b,i}(t) = T_{0,i} - \sum_{k} \sum_{j} \left(q_j^{k} - q_j^{k-1}\right) F_{ij}(t - t_k)$$

where $t_k$ is the start of step $k$ and $q_j^{-1} = 0$. Charging and discharging in cyclic thermal storage are handled by the same sum, with negative and positive $q$. This is why heat stored on one day is recovered, with the right losses, on the next.

### 3.3 Self response: how a segment changes its own wall temperature (`self_response`)

Each segment exchanges heat with the rock, and that heat changes the temperature at the segment's own borehole wall. That effect is the **self response** $F_{ii}$. It is the largest term in the sum, and the radius matters for it.

**`self_response: "cylinder"` (default).** The segment is treated as a **cylinder with its real radius** $r_i$, and heat leaves through its surface (Carslaw & Jaeger 1959). A **finite-length correction** removes the heat that, in reality, also escapes past the two ends of a segment of length $L_i$ (Beckers et al. 2015, Eq. 2.14):

$$F_{ii}(t) = \frac{g_\text{cyl}(\alpha t / r_i^2)}{k} - \frac{1}{2\pi k} \int_{w_0}^{\infty} \frac{\operatorname{erfc}(w)}{w}\,dw, \qquad w_0 = \frac{L_i}{4\sqrt{\alpha t}}$$

$$g_\text{cyl}(Fo) = \frac{2}{\pi^3} \int_0^\infty \frac{1 - e^{-u^2 Fo}}{u^3 \left[J_1^2(u) + Y_1^2(u)\right]}\,du$$

$k$ is the rock conductivity, $\alpha$ the diffusivity, and $Fo = \alpha t/r^2$ the Fourier number. $g_\text{cyl}$ is computed once and stored as a table (§6.4). It is accurate at all times:
- at early times, while the heat is still in a thin ring around the hole, it behaves like a plane wall;
- at late times it tends to the line source.

**`self_response: "line"`.** The segment is treated as a **thin line at the axis**, and the wall temperature is read off at the borehole radius. This is the classic infinite-line-source simplification:

$$g_\text{ils}(Fo) = \frac{E_1\!\left(1/(4 Fo)\right)}{4\pi}$$

It uses the same finite-length correction. It is accurate only once heat has spread well beyond the borehole, at about $Fo \gtrsim 20$, which for a 0.1 m radius is after about 2–3 days. Before that it misses the heat absorbed close to the well. The option exists to show how much the cylinder matters: about 8–10 K in the outlet temperature in the first hours after a change of operation, and almost nothing over years (§9.4).

**Which to use.** Use `"cylinder"` for all studies, and certainly whenever the wellbore diameter, short time steps or cyclic operation matter. `"line"` is a comparison option only.

**Compared with NREL's SBT.** NREL switches between models depending on the age of a heat pulse, with an "accuracy" level (1–5) that sets the thresholds:
- **current pulse:** the cylinder source if the step is short ($\alpha\Delta t/r^2$ below a limit, 25 to 400 depending on the accuracy level), otherwise the infinite line source. The finite-length correction is added only for long steps;
- **old pulses:** the cylinder source for the most recent ones, the line source for older ones, and a point-source formula for the oldest ones (once the pulse is older than a multiple of $L^2/\alpha$).

CLG-SAM uses the cylinder source with the correction at all ages. Its tables make that as cheap as the simpler models, so no switching is needed.

### 3.4 Neighbour response: finite line source

For the effect of element $j$ on element $i$ ($i \ne j$), segment $j$ is a thin line. The response is the **finite line source (FLS)**, the point-source solution integrated along segment $j$ (Beckers et al. 2015, Table 2):

$$F_{ij}(t) = \frac{1}{4\pi k} \int_0^{L_j} \frac{\operatorname{erfc}\!\left(\rho(s) / (2\sqrt{\alpha t})\right)}{\rho(s)}\,ds, \qquad \rho(s) = \sqrt{|x_i - y_j(s)|^2 + r_i^2}$$

$x_i$ is the midpoint of the receiving element and $y_j(s)$ a point on the source segment; the $r_i^2$ term places the receiver on the borehole wall. The integral is evaluated numerically (§6.4):

- more integration panels are used when the segments are close;
- a single **point source** is used when the segments are far apart (distance > `point_source_ratio` × segment length);
- pairs whose response stays negligible over the whole run (below `interaction_cutoff` × self response) are skipped.

**Compared with NREL's SBT.** NREL also uses the FLS and a point source by a spacing-to-length limit. It evaluates the FLS with a fixed number of points per segment (set by the accuracy level) and skips pulses too young to have reached a neighbour.

### 3.5 Ground surface (`ground_surface`)

The rock model needs a condition at the top of the rock, z = 0. It uses the **method of images**: every segment gets a mirror segment above ground (Eskilson 1987; Cimmino & Bernier 2014). The sign of the mirror sets the condition:

| option | mirror sign | meaning | typical use |
|---|---|---|---|
| `"isothermal"` (default) | −1 | the surface stays at its undisturbed temperature, the mean annual surface temperature; heat reaching it leaves the rock | geothermal wells |
| `"insulated"` | +1 | no heat crosses the surface; heat is reflected back into the rock | wells under a building slab or an insulated cover |
| `"none"` | – | infinite medium: the rock extends upwards without limit | comparison with NREL's SBT |

The surface only matters where heat diffuses up to it. The diffusion length $2\sqrt{\alpha t}$ is about 40 m after 10 years, so for deep wells the effect on the outlet temperature is about 0.001 K (§9.4). It matters for shallow heat exchangers, and for the top hundred metres over decades.

**Compared with NREL's SBT.** NREL has no surface condition: its rock is an infinite medium (`"none"`).

### 3.6 Wall temperature in a time step

At the end of the current step, the sum of §3.2 splits into the part that is already known (all completed steps) and the part of the current step, whose heat flow $q$ is still unknown:

$$T_{b,i} = T_{0,i} - h_i - \sum_j A_{ij}\, q_j, \qquad A_{ij} = F_{ij}(\Delta t_\text{now})$$

The **history term** $h_i$ collects every completed step and is evaluated once per step. The **current-pulse matrix** $A$ is sparse and is solved together with the wellbore equations (§5).

### 3.7 Time steps of any length: step responses on a logarithmic time grid

The step responses $F_{ij}(t)$ are computed once per run on a time grid that is uniform in $\ln t$ (`time_points_per_decade`, default 32), from half the shortest time step to twice the simulated time. Any other time is found by **4-point Lagrange interpolation in $\ln t$**. As a result:

- time steps can have **any length**: the run can start every period with short steps and let them grow (`time_step_growth`, `max_time_step_hours`). That gives short steps where the system changes fast and long steps where it changes slowly;
- the history term costs dot products of length $G$ (the grid size, typically 100–200) per element pair, independent of the number of steps.

The interpolation error is about $10^{-7}$ of the self response for neighbour terms (the self term is limited at about $3\times10^{-5}$ by the cylinder table, §6.4). When a step-by-step run goes beyond the planned time, or uses a shorter step, the grid is rebuilt automatically (a few milliseconds).

**Compared with NREL's SBT.** NREL takes a user-given array of times (logarithmic spacing recommended) and evaluates its source formulas at the actual pulse ages in every step. Its cost per step grows with the number of past pulses unless pulses are merged.

### 3.8 Merging old pulses (`merge_pulses`)

**Why.** Without merging, the history term of step $n$ sums over all $n$ earlier steps. A year of hourly steps means summing over thousands of pulses in every step. But the rock "forgets" details: the wall temperature today hardly depends on whether a heat pulse three months ago lasted one hour or three hours, as long as the same energy was exchanged. A long-past stretch of the history can therefore be replaced by **one block with the same average heat flow**.

**How.** The history is kept as a list of **blocks**. Each block is an interval $[t_b, t_{b+1})$ with a constant heat flow $q_b$ per element. A new block is added after every time step. With `merge_pulses: true`, the list is then scanned from the **oldest** block forwards, and two neighbouring blocks $b$ and $b+1$ are merged when the merged block is short compared with how long ago it ended:

$$t_{b+2} - t_b \;\le\; \text{merge\_ratio} \times (t_\text{now} - t_{b+2})$$

The merged block gets the **duration-weighted mean** heat flow, so the energy (the time integral of $q$) is conserved exactly:

$$q_\text{merged} = \frac{q_b\,(t_{b+1} - t_b) + q_{b+1}\,(t_{b+2} - t_{b+1})}{t_{b+2} - t_b}$$

**What this does.** Each block is at most `merge_ratio` (default 0.1) times its own age. The resolution therefore follows the age of the pulses:
- yesterday is still resolved hour by hour;
- last month is kept in blocks of about 2–3 days;
- last year is kept in blocks of about a month.

The number of blocks grows only logarithmically with time: 2160 hourly steps become 89 blocks, and 5 years of daily steps become 86 blocks (held at the end of the run).

**Example** (hourly steps, `merge_ratio` 0.1, looking back from today):

```
age:      0–10 h    10–100 h      100 h–40 d       40 d–1 yr
blocks:   1 h each  ~1–10 h each  ~10 h–4 d each   ~4–36 d each
```

**Accuracy.** Replacing a block by its mean changes the wall temperature only through the curvature of $F$ over the block, which is small when the block is short compared with its age. With ratio 0.1, the outlet temperature changes by about 0.005 K in a 90-day cyclic case (§9.5). A smaller ratio is more accurate and keeps more blocks.

**When to use it.** For runs of months to years, and always for long cyclic or price-driven schedules. In the Rust engine, five years of daily steps take 0.08 s with merging instead of 0.7 s without (§9.6).

The same idea appears in the time-domain pulse combination of Beckers et al. (2015, their "fast multipole" step) and in the multiple-load-aggregation schemes for ground heat exchangers (Bernier et al. 2004; Claesson & Javed 2012).

**Compared with NREL's SBT.** NREL's option `FMM` merges in three fixed levels:
- once pulses are older than `FMMtriggertime` (default 10 days), every 24 steps are combined into one block;
- blocks older than 5× that time are combined in groups of 20;
- blocks older than 10× that time are combined in groups of 20 again.

It also uses duration-weighted means. CLG-SAM's single rule, "a block may be at most `merge_ratio` of its age", adapts to any step lengths and has one parameter.

### 3.9 Rock temperature anywhere

The same superposition, with the FLS seen from any point $x$, gives the rock temperature in the whole domain:

$$T(x, t) = T_0(z) - \sum_k \sum_j \left(q_j^{k} - q_j^{k-1}\right) F_j(x, t - t_k)$$

It is used for section plots, 3D views and ParaView files. It needs only the geometry and the saved heat-flow history, so it can be evaluated after a run, from the saved results file, at any point and any saved time. NREL's script does not compute the rock field.

Heat spreads by diffusion: the change in heat extraction that started at $t_k$ has reached a distance of a few diffusion lengths $2\sqrt{\alpha (t - t_k)}$ and nothing beyond. Every term of the sum carries $\operatorname{erfc}(\rho \beta_k)$, $\beta_k = 1/(2\sqrt{\alpha (t - t_k)})$, and $\operatorname{erfc}(6) = 2.2 \times 10^{-17}$. A term with $\rho \beta_k \ge 6$ is therefore taken as zero and not evaluated; it lies below the round-off of the sum, so the field is the same to the last digits. The rule depends only on the distance and the age, so it holds for any rock properties, geometry or time step. It matters most without pulse merging, where the many recent short blocks have reached only the rock next to the wells: for a cross-section of a lateral, or of the horizontal part of a coaxial well, three diffusion lengths to each side, 90–99 % of the terms (points × elements × blocks) are skipped in the example and template cases.

### 3.10 Rock model: summary of the comparison with NREL

| aspect | CLG-SAM | NREL SBT (v1 and v2) |
|---|---|---|
| self response | cylinder source + finite-length correction at all pulse ages (line source as an option) | cylinder, line or point source by pulse age (accuracy levels 1–5) |
| neighbours | FLS with adaptive panels, point source far away, pair screening | FLS with fixed points per segment, point source by spacing |
| ground surface | isothermal, insulated or none | none |
| time steps | any; responses interpolated from a log-time table | user time array; formulas evaluated per pulse |
| old pulses | optional merging, one rule (block ≤ ratio × age) | optional three-level merging (`FMM`) |
| rock field | anywhere, any saved time | not computed |

---

## 4. Wellbore model

### 4.1 Unknowns and equations

For every cell $c$ between its upstream node $u$ and downstream node $d$ (mass flow $\dot m_c$, area $A_c$, length $L_c$, elevation change $\Delta z_c$, mass flux $G_c = \dot m_c / A_c$), the model solves for the pressure $p$ and the specific enthalpy $h$ at every node, and the heat flow $q$ of every rock element.

**Momentum (quasi-steady).** Pressure waves cross the loop in seconds, far below the time step, so the momentum balance is steady within a step:

$$p_d = p_u - \bar\rho\, g\, \Delta z_c - f \frac{L_c\, G_c |G_c|}{2 \bar\rho D_h} - G_c^2 \left(\frac{1}{\rho_d} - \frac{1}{\rho_u}\right)$$

The three terms are gravity (thermosiphon), friction and acceleration. All three are kept.

**Energy (transient, total-energy form, in enthalpy).**

$$\rho_d A_c L_c \frac{h_d - h_d^\text{old}}{\Delta t} + \dot m_c \left[h_d - h_u + \frac{v_d^2 - v_u^2}{2} + g\,\Delta z_c\right] = L_c\,(q_\text{rock} + q_\text{wall})$$

- the first term is the heat stored in the fluid (`fluid_heat_storage`, on by default);
- the bracket is the energy carried by the flow;
- $q_\text{rock}$ is the heat from the rock, and $q_\text{wall}$ the exchange with the other channel of a coaxial well.

The storage term gives the fluid its thermal inertia and its transport delay. After a change of operation, the new temperature front needs the **fluid travel time** (§4.8) to reach the producer. Using enthalpy (not temperature) as the variable keeps the energy balance exact for real fluids, including Joule–Thomson cooling and the strong $c_p$ peak of CO2 near its pseudo-critical line.

**Compared with NREL's SBT.**
- **v1** solves an energy equation in temperature with constant properties. It includes the storage term ($1/\Delta t$) and an upwind convective term (implicit, explicit or mixed, `fullyimplicit`). The unknowns are element-centre temperatures, wall temperatures and heat flows. It does not compute the pressure.
- **v2** solves a **quasi-steady** energy balance, with no storage term: $\dot m\,c_p\,(T_d - T_u)$ equals the heat exchanged, with properties from (T, p) tables. It computes the pressure from gravity and friction, and iterates each step until properties and pressure converge.

The missing storage term in v2 explains the different start-up behaviour (§9.3).

### 4.2 Fluid properties

Properties come from **CoolProp** (Bell et al. 2014): IAPWS-95 for water (Wagner & Pruß 2002) and Span–Wagner for CO2 (Span & Wagner 1996), with their reference viscosity and conductivity correlations.

- **State variables:** every state is evaluated from **(p, h)**, the model's own variables. Mixing (p, T) and (p, h) lookups would give slightly inconsistent states with tabulated back-ends: near the sCO₂ pseudo-critical $c_p$ peak, CoolProp's tabulated (p, T) and (p, h) surfaces disagree by up to 3.7 kJ/kg, which would break energy conservation.
- **Back-end:** `BICUBIC&HEOS` (default) uses CoolProp's bicubic tables, generated from the full equations of state. It is about 100 times faster than `HEOS` and smooth across the pseudo-critical region. A state the tables cannot resolve (for example exactly on the saturation line) is nudged slightly and retried; such events are counted.
- **Constant properties:** an incompressible fluid with constant $\rho, c_p, \mu, k$ can be used for verification (it is also what NREL SBT v1 assumes).
- **Limit: single-phase flow.** Below the critical pressure (CO2: 73.8 bar, water: 220.6 bar) a fluid can boil or condense. Where its enthalpy lies between those of saturated liquid and vapour, the model treats the mixture as one homogeneous fluid, with the viscosity (averaged as $1/\mu$, McAdams et al. 1942) and conductivity of saturated liquid and vapour weighted by mass fraction: the friction (§4.3) and heat-transfer (§4.4) correlations do not hold for it, so pressures and temperatures there, and downstream, are not reliable. A run reports the number of such time steps and the branches ([POSTPROCESSING.md](POSTPROCESSING.md#4-the-master-output-file)). Raise the inlet pressure to avoid it.

**Compared with NREL's SBT.** v1 uses constant properties; v2 interpolates NREL's own CoolProp-generated (T, p) tables for water and CO2.

### 4.3 Friction

The Darcy friction factor $f$ is one of:

| model | type | reference |
|---|---|---|
| `churchill` (default) | explicit, all regimes (laminar, transition, turbulent) | Churchill (1977) |
| `colebrook` | implicit, turbulent; solved by Newton iteration | Colebrook (1939) |
| `haaland` | explicit approximation of Colebrook | Haaland (1983) |

For laminar flow in an annulus, the circular-pipe value $64/Re$ is replaced by the exact concentric-annulus factor (Shah & London 1978). The roughness is absolute, in metres.

**Compared with NREL's SBT.** v2 uses Colebrook for turbulent flow. Its `piperoughness` input acts as a relative roughness, although it is documented in metres. v1 computes no pressure.

### 4.4 Heat transfer between fluid and wall

The film coefficient is $h = Nu\,k_\text{fluid} / D_h$ with:

| model | pipe | annulus | reference |
|---|---|---|---|
| `gnielinski` (default) | laminar $Nu = 3.66$; turbulent Gnielinski; linear blend between Re = 2300 and $10^4$ | VDI Heat Atlas G2 / Gnielinski (2009): separate inner- and outer-wall correlations | Gnielinski (1976, 2013); VDI (2010) |
| `dittus-boelter` | $0.023\,Re^{0.8} Pr^{0.4}$ above Re = 2300, constant laminar value below | same | Dittus & Boelter (1930); the closure of NREL SBT, for cross-checking |
| `jackson` | $Nu = 0.0183\,Re_b^{0.82} Pr_b^{0.5} (\rho_w/\rho_b)^{0.3} (\bar c_p/c_{p,b})^n$, same laminar blend | same base × the VDI annulus factor | Jackson (2002), for supercritical fluids such as sCO2 |

**Supercritical fluids (`jackson`).** Near the pseudo-critical temperature $T_{pc}$, where $c_p$ peaks, the properties change strongly between the bulk fluid and the wall. The correlation corrects for that with the wall-to-bulk density ratio and the mean heat capacity across the film, $\bar c_p = (h_w - h_b)/(T_w - T_b)$:
- the exponent $n$ is 0.4 away from $T_{pc}$, and larger when the film between bulk and wall straddles $T_{pc}$ or the bulk lies between $T_{pc}$ and $1.2\,T_{pc}$ (in kelvin);
- the wall temperature comes from the previous Picard iteration, $T_w = \bar T_c + q\,R_\text{film}$;
- $T_{pc}(p)$ is the temperature of the isobaric $c_p$ maximum, computed once per fluid with CoolProp (e.g. 45.6 °C at 100 bar for CO2);
- the colder and the warmer of $T_b$ and $T_w$ are used in the exponent rule, so it also covers cooling;
- below the critical pressure, $n = 0.4$.

The property factor corrects the turbulent part only; laminar and stagnant flow keep the Gnielinski/VDI laminar values. In the U-loop template run with CO2 in every period (charge at 160 °C, soak, extraction), it changes the Nusselt number by −7 to +3 % at the end of the periods, and by −13 to +4 % over the whole run. The outlet temperature still changes by less than 0.02 K, because the film takes only about 1–1.5 % of the temperature difference between the fluid and the undisturbed rock (up to 4 % in the first hours of a period). In a closed loop the rock limits the heat flow (§9.4).

**Exchange temperature.** The fluid temperature used for the heat exchange of a cell is a weighted mean of its two nodes, $\bar T_c = \theta_c T_d + (1 - \theta_c) T_u$, with

$$\theta_c = \theta + (1 - \theta)\frac{S_c}{S_c + \dot m_c}, \qquad S_c = \frac{\rho A_c L_c}{\Delta t}$$

- **Flowing cells:** $\theta_c \to \theta = 1/2$, a centred, second-order average.
- **Stagnant cells** (shut-in): $\theta_c \to 1$, the well-mixed cell. This removes the odd–even oscillation that a centred average produces when the flow stops.

**Compared with NREL's SBT.** Both versions use Dittus–Boelter for turbulent flow and constant laminar Nusselt numbers (pipe 4, annulus 5 and 6), with open holes.

### 4.5 Heat storage in casing, cement and insulation

Layers given a density $\rho$ and a heat capacity $c$ (`density_kg_m3`, `heat_capacity_J_kgK`) store heat. This matters when the heat flow changes quickly: start-up, shut-in and cyclic storage. The layers between a channel and the rock face are lumped into **one solid node** with heat capacity per metre $C = \sum \rho c\,\pi (r_\text{out}^2 - r_\text{in}^2)$, placed in the middle of the layer resistance:

```
fluid ──R_film + R_layers/2── T_s (stores C dT_s/dt) ──R_layers/2── rock face (SBT)
```

The heat into the fluid, $q_f$, and the heat from the rock face, $q_r$, then differ by the heat stored in the solid:

$$C\,\frac{T_s - T_s^\text{old}}{\Delta t} = q_r - q_f$$

In a coaxial well, the tube layers (steel, insulation) form a second node between the two channels. The rock model receives $q_r$, and the energy balance counts the heat stored in the solids.

- **Without capacity**, the node is a pure series resistance, so the model reduces exactly to the steady layers (this is tested).
- **In the template cases**, steel and cement change the outlet temperature at the end of the 1-day shut-in by 2.2 K (U-loop) and 5.3 K (coaxial). In the 10-year example (`examples/uloop_circulation_10yr.yaml`) the effect reaches 7.2 K after 2.4 hours and is below 0.02 K after a month (§9.4).

**Compared with NREL's SBT.** No heat storage in solids; open holes (coaxial: a tube-wall resistance only).

### 4.6 Multilateral flow split and mixing

Parallel laterals must have the same pressure drop between the injector toe and the producer toe. The flow split is found by a **Newton-type update** using the derivative of each lateral's pressure drop with respect to its flow (`balance_laterals: true`), or fixed by the user (`flow_share`). At the producer toe the laterals are mixed with an exact enthalpy balance.

**Compared with NREL's SBT.** v1 uses the user's fixed allocation; v2 can adjust it to equal lateral pressures (`autoadjustlateralflowrates`).

### 4.7 Operation

A run is a sequence of **periods** (charge, soak, extract, …), each with its fluid, mass flow, inlet temperature and inlet pressure. A period list can be written in the input file, read from an operation file, or given one period at a time from Python (§7).

- **Shut-in:** a mass flow of 0 is a shut-in; the static fluid keeps exchanging heat with the rock.
- **Working fluid:** a run uses one fluid from t = 0, for example water or CO2; to compare fluids, run the case once per fluid. Periods with different fluids are reported as an input error; switching fluids within a run is future work (§10).
- **Infeasible operating point:** if the pressure anywhere drops below 1 bar, the run stops with an explanation (too much friction for the chosen flow and inlet pressure).

**Compared with NREL's SBT.** v1 accepts time series of flow and injection temperature (Excel files), v2 only a constant operating point. Neither can be driven step by step.

### 4.8 Fluid travel time

The results contain the **fluid travel time** from the injector wellhead to the producer wellhead in every step (`travel_time`, plus `travel_time_min` and `travel_time_max`, in seconds; NaN during shut-in). Each cell holds a fluid mass $m_c = \bar\rho_c A_c L_c$ and passes the flow $\dot m_c$:
- one flow path (coaxial, single lateral): $t = \sum_c m_c / \dot m_c$ along the path;
- several laterals: every path (injector + one lateral + producer) has its own time. `travel_time_min` and `travel_time_max` are the fastest and slowest path. `travel_time` is the mean over the flow, which equals the fluid mass in the loop divided by the mass flow.

The travel time sets how long a change at the injector takes to reach the producer; it is about 10 h in the 10-year example (`examples/uloop_circulation_10yr.yaml`). It changes over a run because the density changes with temperature.

### 4.9 Coaxial wells: how injection and production share one borehole

In a coaxial (pipe-in-pipe) well, the fluid goes down one channel and comes back up the other, inside the same borehole. The radial build-up from the axis outwards is:

```
tube bore ─ tube wall (steel, insulation) ─ annulus ─ casing ─ cement ─ rock
  r < r_ti      r_ti … r_to                  r_to … r_ao   r_ao … r_b      r > r_b
```

**Network.** The trajectory is cut into depth intervals of at most `max_segment_length_m`. Each interval has **two cells**, one in the annulus and one in the tube, at the same position:
- the down-flowing channel runs from the wellhead (inlet) to the toe;
- at the toe both channels share one node, so the fluid turns from one channel into the other (pressure and enthalpy continuous, no turn-around loss);
- the up-flowing channel runs from the toe back to the wellhead (outlet).

**Flow configurations** (`flow`):

| | down-flowing (injection) | up-flowing (production) |
|---|---|---|
| `CXA` | annulus | tube |
| `CXC` | tube | annulus |

**Heat-transfer paths.** Only the annulus touches the rock, so only the annulus cells are rock elements, in both configurations. Every depth interval has two paths:

1. **annulus ↔ rock:** outer film of the annulus (Gnielinski/VDI outer-wall correlation, §4.4), then casing and cement, then the rock face (SBT, §3):
   $$R_\text{rock} = \frac{1}{2\pi r_{ao} h_{a,o}} + \sum_\text{outer layers}\frac{\ln(r_\text{out}/r_\text{in})}{2\pi k}$$
2. **annulus ↔ tube**, through the tube wall: inner film of the annulus, the tube layers (steel, insulation), and the tube film:
   $$R_\text{tube} = \frac{1}{2\pi r_{to} h_{a,i}} + \sum_\text{tube layers}\frac{\ln(r_\text{out}/r_\text{in})}{2\pi k} + \frac{1}{2\pi r_{ti} h_t}$$
   The heat flow per metre is $(\bar T_a - \bar T_t)/R_\text{tube}$, from the annulus to the tube or back.

With heat-storing layers (§4.5), path 1 gets a solid node between the annulus and the rock, and path 2 a tube-wall node.

**Counter-current exchange (the "thermal short-circuit").** The two channels flow in opposite directions, side by side. Heat that the fluid gains from the rock in the down-going channel can leak across the tube wall into the up-going channel, and the reverse:
- **CXA** (inject down the annulus): the cold injected fluid is heated by the rock all the way down. On the way up the tube, the hot produced fluid passes the colder down-going fluid and loses heat to it. That loss is the short-circuit, and the **tube insulation** limits it.
- **CXC** (inject down the tube): the injected fluid is heated only through the tube wall, until it turns at the toe. On the way up the annulus it is in contact with the rock. It passes the cold injected fluid in the tube and, near the top, ever cooler rock, and loses heat to both.

Which configuration produces more depends on the insulation, the flow and the time. In the example cases (2 km TVD, 1.5 km horizontal, 50 t/h, 30 °C injection, 10 years), CXA ends at 36.9 °C and CXC at 36.5 °C, and CXA extracts about 8 % more heat (37.0 vs 34.2 GWh).

The same short-circuit matters for **storage**. While hot fluid is injected down the annulus, part of its heat crosses directly into the returning tube flow instead of going into the rock. In the seasonal-storage example (130 °C injection, 3.8 km heat-exchanging length), the outlet averages 113 °C over the time of injection (115 °C at the end): the fluid leaves only about 17 K of its temperature in the ground per pass. Per annual cycle the coaxial well stores 2.18 GWh and recovers 1.46 GWh (67 %). The U-loop example averages 94 °C at the outlet (98 °C at the end), so its fluid leaves about 36 K in the ground, twice as much; it stores 4.58 GWh and recovers 3.28 GWh per cycle (72 %). Its injector and producer are separate boreholes, and it is longer (10.2 km). Injecting down the tube instead (CXC) stores 6 % more but recovers 8 % less: the short-circuit moves from the injection to the production period. Better tube insulation reduces it in both.

**Hydraulics.** Each channel has its own flow area, hydraulic diameter and friction:
- annulus: $D_h = 2(r_{ao} - r_{to})$, with the exact laminar concentric-annulus friction factor (§4.3) and annulus Nusselt numbers (§4.4);
- tube: $D_h = 2 r_{ti}$.

The pressure is marched down the injection channel and up the production channel. In the examples the narrow tube makes the total friction loss about 13 bar, so the outlet pressure is lower than the inlet pressure despite the thermosiphon (by about 12 bar in the 10-year examples).

**Assumptions.**
- The tube is concentric (no eccentricity), and both channels have the same length and trajectory.
- No axial heat conduction in the fluid or in the tube wall; heat moves along the well only with the flow.
- Each cell is well mixed over its cross-section; the films describe the radial gradients.
- The toe is an ideal turn: no mixing volume and no pressure loss.
- Single-phase flow; quasi-steady momentum (§4.1).

**Compared with NREL's SBT.** NREL also models CXA and CXC (`coaxialflowtype`) with an annulus–tube exchange, and also places the rock contact at the annulus. Its differences:
- the borehole is open, with no casing or cement;
- the tube wall is described by a thickness and one conductivity (`k_center_pipe`);
- the films use Dittus–Boelter with constant laminar values;
- no heat is stored in the tube wall;
- v1 has constant fluid properties and no pressure.

---

## 5. Coupling of the wellbore and the rock

Within a time step, the past is known and only the current step is unknown. The coupling is therefore **implicit**: the current step's heat flows $q$ are unknowns of the same linear system as the fluid enthalpies.

For every rock element $r$ in contact with cell $c$, the heat flow through the radial resistance $R_c$ must equal the heat the rock delivers at its wall temperature (§3.6):

$$\underbrace{R_c\, q_r + \bar T_c}_{\text{fluid side: } T_b = \bar T_c + R_c q_r} = \underbrace{T_{0,r} - h_r - \sum_j A_{rj}\, q_j}_{\text{rock side (SBT)}}$$

With layer heat storage (§4.5), each rock element has three unknowns instead of one: the heat into the fluid $q_f$, the solid temperature $T_s$ and the rock-face heat flow $q_r$. The coupling then reads:

$$R_1 q_f + \bar T_c - T_s = 0, \qquad \frac{C}{\Delta t} T_s + q_f - q_r = \frac{C}{\Delta t} T_s^\text{old}, \qquad R_2 q_r + T_s + \sum_j A_{rj} q_{r,j} = T_{0,r} - h_r$$

Here $R_1 = R_\text{film} + R_\text{layers}/2$ and $R_2 = R_\text{layers}/2$. In a coaxial well, the tube-wall temperature of every depth interval is a further unknown.

**Symbols in the code.** The equations use short symbols; the code uses descriptive names. The engine key is the name of the array passed to the engine; it is the same in the Python dictionary, the NumPy reference and the Rust parameters (docs/ENGINE_SPEC.md).

| symbol | meaning | Python name | engine key |
|---|---|---|---|
| $T_\text{in}$, $h_\text{in}$ | wellhead inlet temperature and enthalpy | `inlet_temperature`, `inlet_enthalpy` | same |
| $T_{0,r}$ | undisturbed rock temperature at element $r$ | `initial_rock_temperature` | same |
| $h_r$ | history term of the completed pulses | `history_term()` (rock model) | `history_term` |
| $A_{rj}$ | current-pulse response matrix | `response_matrix` (rock model), `rock_response_matrix` (solver) | `response_matrix_indptr`, `response_matrix_indices`, `response_matrix_values` |
| $\dot m_c$ | mass flow of cell $c$ | `cell_mass_flow` | same |
| $S_c = \rho A_c L_c/\Delta t$ | fluid storage coefficient | `fluid_storage_coefficient` | same |
| $\theta_c$ | weight of the downstream node in $\bar T_c$ | `exchange_weights()` | `exchange_weight` |
| $\theta$ | centred weight (input `solver.exchange_weight`) | `SolverOptions.exchange_weight` | – |
| $L_c$ | cell length | `cell_length` | same |
| $q_f$, $q_r$ | heat into the fluid, heat from the rock face [W/m] | `fluid_heat_flux`, `rock_heat_flux` | – |
| $T_s$, $T_s^\text{old}$ | solid-layer temperature, at the start of the step | `solid_temperature`, `solid_temperature_old` | `solid_temperature_old` |
| $T_w$, $T_w^\text{old}$ | tube-wall temperature of a coaxial pair | `tube_wall_temperature`, `tube_wall_temperature_old` | `tube_wall_temperature_old` |
| $R_\text{film}$, $R_\text{layers}$ | rock-side film and layer resistances | `rock_film_resistance`, `rock_layers_resistance` | – |
| $R_1$ (or $R_c$) | fluid-side resistance | `fluid_side_resistance` | same |
| $R_2$ | rock-side resistance | `rock_side_resistance` | same |
| $C/\Delta t$ | solid heat capacity per step | `cell_wall_capacity_outer / time_step` | `solid_capacity_rate` |
| $T_{pc}$ | pseudo-critical temperature (§4.4) | `pseudo_critical_temperature` | – |

**One time step:**

```
1. rock model: history term h from all completed blocks             (once per step)
2. repeat (Picard iteration) until temperature, pressure and lateral split converge:
   a. fluid properties at every node from (p, h)                     CoolProp
   b. cell hydraulics: Re, friction, gravity and acceleration terms
   c. pressure: march along every branch in flow order (momentum)
   d. lateral flow split: one Newton update
   e. thermal resistances: Nu correlations, films, layers
   f. linear system for all enthalpies h, rock heat flows q (and solid temperatures):
        energy rows    (storage, convection, rock and channel exchange)
        coupling rows  (R q + T̄ = T0 − h − A q, or the three rows with layer storage)
      assembled and solved together with a sparse direct solver (Rust: faer LU)
3. rock model: store the converged q; merge old pulses (if enabled)
```

Convergence requires all three of:
- the temperature change below `tolerance_temperature_K` (default $10^{-4}$ K);
- the relative pressure change below `tolerance_pressure_rel`;
- equal lateral pressure drops within `tolerance_lateral_imbalance_rel`.

The energy balance of the whole run is checked and reported: heat from the rock = energy carried away + energy stored in the fluid and the solids. Its relative residual is typically below $10^{-6}$ with water; with CO2 it is larger, $10^{-5}$ to $10^{-4}$ in the template cases.

**Compared with NREL's SBT.** v1 also solves fluid temperatures, wall temperatures and heat flows together in one linear system per step, with the current pulse implicit. v2 iterates that system with the property and pressure update each step.

---

## 6. Numerical methods

### 6.1 Space

| item | method |
|---|---|
| wellbore | 1D finite volumes on the flow network; nodes carry $p$ and $h$, cells carry the fluxes |
| advection | first-order upwind (donor cell) in the storage and convection terms: monotone for any time step |
| exchange temperature | flow-dependent weighted mean $\theta_c$ (§4.4) |
| rock | no mesh: superposition of analytical solutions over rock elements (§3) |

### 6.2 Time

| item | method |
|---|---|
| fluid energy | implicit (backward) Euler |
| solid layers | implicit (backward) Euler |
| rock | exact superposition of piecewise-constant heat pulses; current step implicit |
| step lengths | uniform, or growing by `time_step_growth` at the start of every period, up to `max_time_step_hours`; the last step of each period ends exactly on the period end |
| long histories | optional merging of old pulses (§3.8) |

### 6.3 Non-linear and linear solution

| item | method |
|---|---|
| non-linearity (properties, friction, flow split) | Picard (fixed-point) iteration. In each iteration, temperature is linearised around the latest state, $T \approx T^* + (h - h^*)/c_p^*$, which converges to the exact CoolProp balance |
| linear system | sparse matrix (energy + coupling rows). The Rust engine assembles and factorises it (sparse LU with partial pivoting, faer); the NumPy reference assembles it vectorised and solves it with SciPy / SuperLU |
| lateral split | Newton-type update with relaxation `lateral_relaxation` |

### 6.4 Quadrature, tables and interpolation

| item | method |
|---|---|
| segment integrals (FLS, finite-length correction) | composite Gauss–Legendre; nodes and weights by the Golub–Welsch method (Golub & Welsch 1969) |
| cylinder function $g_\text{cyl}$ | trapezoidal rule in $\ln u$ with the analytical large-$u$ tail; 801 values on a uniform $\log_{10} Fo$ grid ($10^{-6}$ to $10^{10}$), linear interpolation in $\log_{10} Fo$ |
| line-source table $g_\text{ils}$ | $E_1(1/(4Fo))/(4\pi)$ on the same grid |
| step-response table | values at 32 points per decade of time, 4-point Lagrange interpolation in $\ln t$ (§3.7) |

### 6.5 Where the work is done

| task | where | cost |
|---|---|---|
| step-response tables (self + neighbour pairs) | **Rust** (parallel) | once per run: (elements + pairs) × grid points |
| history term: interpolation of the block history and dot products | **Rust** (parallel) | per step: elements × blocks + (elements + pairs) × grid points |
| pulse merging | **Rust** | per step: blocks |
| 3D rock field (sections, views, ParaView) | **Rust** (parallel over points) | per evaluation: points × elements × blocks, without the terms that have not reached the point |
| wellbore assembly and sparse LU solve | **Rust** (faer) | per iteration |
| closures (friction, Nusselt numbers), pressure march, flow split | NumPy (`fluid_dynamics.py`) | per iteration: cells |
| fluid properties | CoolProp (C++), called from Python | per iteration: nodes |

Choosing `engines: ["NumPy"]` runs every one of these tasks in the **NumPy reference** instead. It is the same algorithm in readable Python, against which the Rust engine is tested (they agree to round-off). `viz.plot_runtime` breaks down where the time of a run goes. Most of the remaining time is CoolProp and the Python Picard loop (§9.6).

---

## 7. Running simulations

### 7.1 Input file and command line

A case is one YAML file (JSON and TOML with the same keys are also accepted). Start from an annotated template, check it, run it, plot it:

```bash
uv run clg-sam init my_case.yaml --type u-loop      # or --type coaxial
uv run clg-sam check my_case.yaml                   # validate; reports every problem with suggestions
uv run clg-sam run my_case.yaml                     # simulate -> output/my_case/my_case.h5
uv run clg-sam plot output/my_case/my_case.h5       # every figure from the saved results
```

Every key is explained in the template; [INPUT_FILE.md](INPUT_FILE.md) lists them.

### 7.2 Operating schedules

There are three ways to describe the operation:

1. **`periods` list** in the input file: one entry per period (`name`, `duration_days` or `duration_hours`, `fluid`, `mass_flow_kg_s`, `inlet_temperature_C`, `inlet_pressure_bar`). Best for a few periods.

2. **Operation file** (`operation_file: "operation.csv"` instead of `periods`): one CSV row per period, for long schedules such as daily storage cycles or a year of price-driven operation:

   ```
   # daily cycle: charge by day, produce by night
   name,duration_hours,fluid,mass_flow_kg_s,inlet_temperature_C,inlet_pressure_bar
   charge,12,Water,15,120,50
   produce,10,Water,15,30,50
   idle,2,Water,0,15,50
   ```

   Every row is validated like a `periods` entry, and problems are reported with their row number. Periods with the same name are summed in the energy totals (e.g. `rock_heat_charge_J` over all charge periods).

3. **Step by step from Python**, for operation decided while the run goes. For example, a controller that chooses each day's operation from the market price and the state reached so far:

   ```python
   from clg_sam import load_case, OperatingPeriod, Simulator

   case = load_case("my_case.yaml")
   sim = Simulator(case.config, horizon_days=365)        # periods may be empty
   for day in range(365):
       state = sim.result() if sim.n_steps else None     # everything simulated so far
       flow, T_inj = decide(day, prices[day], state)     # your controller
       sim.advance(OperatingPeriod(f"day {day}", 86400.0, "Water", flow, T_inj, 30e5))
   result = sim.result()                                  # same object as Simulator(...).run()
   ```

   `advance` continues from the current state: the rock history, the solid temperatures and the fluid all carry over. Running all periods at once with `run()` gives exactly the same result (tested). `horizon_days` only sizes the rock tables; they grow automatically if the run goes further.

### 7.3 Choosing time steps

- **`time_step_hours`** is the first step of every period. To resolve the start-up or a switch of operation, make it small, e.g. `0.0278` (100 s) or `0.25` (15 min).
- **`time_step_growth`** (e.g. 1.1) lets the steps grow at the start of every period, up to **`max_time_step_hours`**. Only the first minutes or hours after a switch get fine steps, so the run stays cheap. For the 10-year example, a 100 s first step instead of 15 min adds only 23 steps (603 instead of 580).
- **`merge_pulses: true`** for runs of months or longer (§3.8).
- The results are given at the end of every step. There is no technical barrier to short steps: the rock tables start at half the shortest step and the momentum balance is quasi-steady, which is valid down to seconds.

### 7.4 Results

A run returns a `SimulationResult` (in Python) and writes one master file, `output/<case>/<case>.h5` ([POSTPROCESSING.md](POSTPROCESSING.md#4-the-master-output-file)), plus the key results at chosen times in `results_table.csv` ([POSTPROCESSING.md](POSTPROCESSING.md#the-results-table)). The master file holds:
- **wellhead series:** inlet and outlet temperature and pressure, mass flow, heat from the rock, energy stored, cumulative energy, fluid travel time, lateral flow split;
- **fields along the wells:** fluid temperature, pressure and enthalpy at every node, rock-wall temperature and heat flux of every element;
- **rock-temperature sections:** rock temperature on the section planes;
- **energy balance, convergence and timings**, and the complete input.

The rock temperature anywhere can be computed afterwards, also from the saved file (`load_results`). Figures, CSV, JSON, YAML and ParaView files are optional extras ([POSTPROCESSING.md](POSTPROCESSING.md)).

---

## 8. Verification

**Engine agreement.** Rust and the NumPy reference agree to round-off, about $10^{-12}$:
- the rock tables, the history term and pulse merging;
- the 3D field;
- the wellbore solve, with and without layer storage.

**Analytical and consistency checks** (test suite):
- cylinder table against its asymptotes;
- self and neighbour responses, including the line-source self response, against independent numerical integration;
- the three ground-surface conditions: the insulated and isothermal images shift the response by the same amount in opposite directions;
- a constant heat flow reproduces the step response for any sequence of step lengths;
- merging conserves energy;
- interpolation error against exact step responses;
- the 3D field reproduces the wall temperature;
- layer storage with a vanishing heat capacity reproduces the steady layers, and the energy balance closes with storage;
- the Jackson exponent rules, the pseudo-critical temperature of CO2 against NIST data, and that the Jackson correction leaves laminar flow unchanged;
- step-by-step operation (`advance`) reproduces a complete run, including the automatic growth of the rock tables;
- travel time of a single flow path equals the fluid mass divided by the mass flow;
- energy conservation of every run (size of the residual: §5).

---

## 9. Benchmarking

### 9.1 Reference code: NREL SBT v1 and v2

NREL's `SBT.py` (Beckers et al. 2022; github.com/NREL/SBT) implements the same slender-body rock model with its own 1D wellbore model. It comes in two versions:

| | SBT v1 | SBT v2 |
|---|---|---|
| fluid properties | constant ($\rho, c_p, k, \mu$) | vary with temperature and pressure (tables for water and CO2) |
| pressure | not computed | computed along the loop (gravity and friction) |
| heat stored in the fluid | yes ($1/\Delta t$ term) | no: quasi-steady energy balance |
| operation | variable injection temperature and flow, shut-in | constant injection temperature and flow |
| solution | temperature only, one linear solve per step | temperature and pressure iterated each step until converged |
| intended for | nearly incompressible fluids with small temperature rise (water) | compressible fluids or large temperature changes (sCO2) |

Both use the same rock model (§3.3–3.8), open holes, Dittus–Boelter, an infinite medium, and fluid that starts at rest on the geotherm.

CLG-SAM combines the strengths of both:
- variable properties and pressure, as in v2;
- heat stored in the fluid, and changing operation (periods, shut-in), as in v1.

### 9.2 Validation on NREL's examples (matched closures)

`validation/compare_with_nrel_sbt.py` runs SBT v1 on its own example geometries (constant properties, 30 days, hourly steps). CLG-SAM runs the same cases with matching closures: Dittus–Boelter, open hole, infinite medium.

| case | max \|ΔT_out\| after day 1 | T_out at 30 d: NREL | CLG-SAM |
|---|---|---|---|
| coaxial (CXA) | 0.18 K | 31.06 °C | 31.21 °C |
| U-loop, 3 laterals | 1.96 K | 93.52 °C | 94.14 °C |

The U-loop difference comes from the first-order upwind scheme of NREL's wellbore part on its coarser grid. With grid refinement, CLG-SAM converges to 94.24 °C.

### 9.3 Comparison on a CLG-SAM case, and the start-up

`nrel_reference(result, version=1 or 2)` translates any CLG-SAM case with one constant operating point into NREL's inputs and runs it:
- translated: geometry, rock, flow, injection temperature and pressure, lateral split and roughness;
- open holes with the flow radius;
- v1 gets constant fluid properties averaged over the CLG-SAM solution.

`viz.plot_reference_comparison` draws NREL as markers and CLG-SAM as a line.

**The case of this section** is a 2 km deep variant of the 10-year example: `examples/uloop_circulation_10yr.yaml`, whose wells are 4 km deep, with `depth_m: 2000` for both wells and equal segments (`junction_segment_length_m: 100`), as NREL uses them. The wells are 1.5 km apart, with 4 laterals, water at 50 t/h and 30 °C injection; the loop holds 373 m³ of water and the fluid travel time is about 7.5 h.

| model | T_out after 10 years | \|ΔT_out\| to CLG-SAM after 10 years | max \|ΔT_out\| after the first day | time steps | run time |
|---|---|---|---|---|---|
| CLG-SAM (Rust) | 46.71 °C | – | – | 580 (15 min, growing ×1.1 up to 1 week) | 1.2 s |
| NREL SBT v1 | 46.99 °C | 0.28 K | 0.42 K | 174 | 1.3 s |
| NREL SBT v2 | 46.82 °C | 0.12 K | 1.66 K (at about 1 day, the end of the start-up) | 174 | 2.0 s |

Run times are cold runs on the same laptop, including set-up. This is not a matched comparison: CLG-SAM has the casing and cement of the vertical wells, Gnielinski and an isothermal ground surface; NREL has open holes, Dittus–Boelter and an infinite medium, and v1 constant properties. Over years, v2 is closer to CLG-SAM because it also uses temperature-dependent fluid properties.

**At start-up, CLG-SAM follows v1, and v2 rises much faster.** The reason is the heat stored in the fluid (§4.1):
- **v1 and CLG-SAM** store heat in the fluid. After start-up, the fluid that reaches the producer first is the fluid that rested in the producer, so the outlet warms up over roughly the fluid travel time (373 m³ of water, about 7.5 h).
- **v2** has no storage term. Its outlet responds to the warm rock immediately, as if the fluid crossed the loop in no time.

This was confirmed by running CLG-SAM with each version's assumptions (open holes, Dittus–Boelter, no ground surface; for v2 also `fluid_heat_storage: false`), with NREL's 100 s first step:

| time | NREL v1 | CLG-SAM as v1 | NREL v2 | CLG-SAM as v2 | CLG-SAM full model |
|---|---|---|---|---|---|
| 100 s | 16.22 °C | 16.32 °C | 29.17 °C | 29.18 °C | 16.32 °C |
| 35 min | 34.14 °C | 34.38 °C | 55.22 °C | 55.00 °C | 36.42 °C |
| 1.7 h | 55.67 °C | 55.15 °C | 62.82 °C | 62.55 °C | 59.30 °C |
| 2.8 h | 63.17 °C | 62.70 °C | 64.82 °C | 64.56 °C | 66.22 °C |
| 7.0 h | 68.65 °C | 68.49 °C | 65.56 °C | 65.52 °C | 70.31 °C |
| 16 h | 66.33 °C | 66.43 °C | 64.21 °C | 64.21 °C | 67.00 °C |
| 3 days | 60.55 °C | 60.55 °C | 60.13 °C | 60.15 °C | 60.65 °C |
| max \|Δ\| over all 139 NREL times | | 0.59 K | | 0.28 K | |

With fluid storage, the outlet first rises as the hot fluid that rested at depth comes up. After about one travel time (7.5 h) the injected water arrives, and the outlet then falls slowly as the rock around the wells cools. Without fluid storage (v2), the outlet reaches the rock-limited temperature at once.

With matched assumptions, CLG-SAM reproduces each version at every output time from the first 100 s step on. The remaining difference to the full CLG-SAM model comes from its physics: cased and cemented vertical wells, Gnielinski, isothermal surface, and heat storage in the steel and cement. Since the transport delay is real, the v1-like start-up is the physically correct one for a loop with a large fluid volume.

**Short times.** In the comparison figure, CLG-SAM has its first point at the end of its first step (15 min in the 10-year example), whereas NREL starts with 100 s steps. There is no technical barrier: with `time_step_hours: 0.0278` (100 s) and `time_step_growth`, CLG-SAM has points from 100 s on, at the cost of a few extra steps (§7.3).

### 9.4 How much each modelling choice matters

Each option was switched on its own against the case as given (cylinder self response, isothermal surface, Gnielinski, heat-storing steel and cement), and the maximum change of the outlet temperature is listed:

| option | U-loop template (water: 10 d charge at 160 °C, 1 d soak, 10 d extraction) | 10-year example (`uloop_circulation_10yr`, 4 km deep) |
|---|---|---|
| `self_response: "line"` | max \|ΔT_out\| 7.5 K; +4.4 K at the end of the soak; extracted energy +2.6 % | 10.2 K after 4 h; < 0.06 K after a month; < 0.001 K after 10 years |
| `ground_surface: "insulated"` / `"none"` | < 0.001 K | 0.0009 K / 0.0005 K after 10 years (the largest change) |
| `heat_transfer_model: "jackson"` | 0.004 K (with CO2 in every period: 0.016 K) | 0.006 K |
| `heat_transfer_model: "dittus-boelter"` | 0.86 K; extracted energy −0.06 % | 0.04 K; extracted energy −0.04 % |
| no layer heat storage (steel, cement) | max 3.5 K; −2.2 K at the end of the soak; extracted energy +0.2 % | 7.2 K after 2.4 h; < 0.02 K after a month |
| `fluid_heat_storage: false` | – | 39 K after 0.5 h (start-up; §9.3); 0.07 K after a month |

**Conclusions:**
- In cyclic and short-term operation, the cylinder self response, the heat stored in the fluid and the heat stored in the casing matter most: all three act when the heat flow changes.
- The ground surface matters only for shallow wells or very long times.
- The film correlation changes the outlet temperature by up to about 1 K right after a switch, but hardly the energy (< 0.1 %), because the rock limits the heat flow in a closed loop.

### 9.5 Time stepping and merging

U-loop template (water), 40 d charge / 10 d soak / 40 d extract, compared with 1 h uniform steps:

| setting | steps | history blocks at the end | max \|ΔT_out\| at period ends | extracted energy |
|---|---|---|---|---|
| 1 h uniform (reference) | 2160 | 2160 | – | 1674.8 MWh |
| 1 h, merging (ratio 0.1) | 2160 | 89 | 0.005 K | 1675.0 MWh |
| 1 h growing ×1.1 up to 24 h | 162 | 162 | 0.03 K | 1669.8 MWh |
| 24 h uniform | 90 | 90 | 0.05 K | 1661.0 MWh |

Variable steps reach nearly the accuracy of hourly steps with 13 times fewer steps.

### 9.6 Computational performance

Measured on an Apple-silicon Mac with 16 threads:

| task | Rust engine | NumPy reference |
|---|---|---|
| template U-loop (116 elements), 21 days, 504 hourly steps (whole run) | 0.69 s | 1.23 s |
| of which: linear system (assembly + solve) | 0.19 s | 0.40 s |
| of which: rock history | 0.05 s | 0.31 s |
| 5 years of daily steps, 130 elements: history march with merging | 0.08 s | 0.63 s |
| the same without merging | 0.71 s | 4.4 s |

What remains of the template run is mostly CoolProp (about 0.14 s) and the Python Picard loop, see §10. `uv run just benchmark` (or `uv run clg-sam benchmark`) reproduces the engine benchmark.

---

## 10. Planned improvements

Each improvement would be added as an option of an existing input key, so that the alternatives can be run side by side and compared.

**Numerics and speed**
- Reuse the symbolic sparse factorisation across iterations (the sparsity pattern is fixed during a run), and move the closures and the pressure march to Rust.
- Faster fluid-property evaluation: fewer CoolProp calls per iteration, or property tables prepared for the run's pressure–enthalpy range.
- Higher-order advection (TVD/MUSCL) to remove numerical smearing of temperature fronts on coarse grids or long steps. This matters for the shape of the outlet temperature right after each switch.
- Finer interpolation of the cylinder table (cubic) to lower the self-response error below $10^{-6}$.

**Physics options**
- Several solid nodes across thick layers (instead of one lumped node), if a case needs the radial temperature profile in the cement.
- Transient momentum and two-phase flow (as in T2Well, Pan et al. 2011, e.g. a drift-flux closure after Shi et al. 2005), only if a case needs it.
- Finite-element reservoir coupling. The wellbore solver uses the rock model only through `history_term()`, the current-pulse matrix `response_matrix`, `initial_rock_temperature` and `commit(q)`. A finite-element reservoir adapter with the same interface (for example with Dirichlet–Neumann iteration on the borehole wall) can replace `SBTRockModel` without changes to the fluid core.

**Fluid switch within a run (future work, not planned)**

Each run uses one working fluid from t = 0. Should a case ever need to change the fluid between periods (e.g. charge with water, produce with sCO2), there are two options:
- **Instantaneous refill:** at the start of the new period, the whole loop is filled with the new fluid at the current temperature profile and a new hydrostatic pressure; the rock and the solids keep their history. This is simple and adequate when the switch is rare compared with the fluid travel time (hours).
- **Displacement front:** the new fluid enters at the injector and pushes the old one out. A front moves through the loop with the flow; every cell takes its properties from the fluid it holds, and the outlet delivers the old fluid until the front arrives, one travel time later. The water–CO2 mixing zone is two-phase and would be represented as a sharp front.

---

## 11. References

**Slender-body theory (origin)**
- Munk, M.M. (1924). *The aerodynamic forces on airship hulls*. Report No. 184, National Advisory Committee for Aeronautics, Washington, DC.
- von Kármán, T. (1927). Berechnung der Druckverteilung an Luftschiffkörpern. *Abhandlungen aus dem Aerodynamischen Institut an der Technischen Hochschule Aachen* 6: 3–17.
- Batchelor, G.K. (1970). Slender-body theory for particles of arbitrary cross-section in Stokes flow. *J. Fluid Mech.* 44: 419–440.
- Cox, R.G. (1970). The motion of long slender bodies in a viscous fluid. Part 1. General theory. *J. Fluid Mech.* 44: 791–810.
- Keller, J.B., Rubinow, S.I. (1976). Slender-body theory for slow viscous flow. *J. Fluid Mech.* 75: 705–714.

**Rock model and superposition**
- Beckers, K.F., Koch, D.L., Tester, J.W. (2015). Slender-body theory for transient heat conduction: theoretical basis, numerical implementation and case studies. *Proc. R. Soc. A* 471: 20150494.
- Beckers, K.F., Rangel-Jurado, N., Chandrasekar, H., Hawkins, A.J., Fulton, P.M., Tester, J.W. (2022). Techno-economic performance of closed-loop geothermal systems for heat production and electricity generation. *Geothermics* 100: 102318, doi:10.1016/j.geothermics.2021.102318. (NREL SBT code: github.com/NREL/SBT, MIT licence.)
- Carslaw, H.S., Jaeger, J.C. (1959). *Conduction of Heat in Solids*, 2nd ed. Oxford University Press.
- Eskilson, P. (1987). *Thermal Analysis of Heat Extraction Boreholes*. PhD thesis, Lund University.
- Cimmino, M., Bernier, M. (2014). A semi-analytical method to generate g-functions for geothermal bore fields. *Int. J. Heat Mass Transfer* 70: 641–650.
- Bernier, M.A., Pinel, P., Labib, R., Paillot, R. (2004). A multiple load aggregation algorithm for annual hourly simulations of GCHP systems. *HVAC&R Research* 10(4): 471–487.
- Claesson, J., Javed, S. (2012). A load-aggregation method to calculate extraction temperatures of borehole heat exchangers. *ASHRAE Transactions* 118(1): 530–539.

**Wellbore flow and heat transfer**
- Churchill, S.W. (1977). Friction-factor equation spans all fluid-flow regimes. *Chemical Engineering* 84(24): 91–92.
- Colebrook, C.F. (1939). Turbulent flow in pipes, with particular reference to the transition region between the smooth and rough pipe laws. *J. Inst. Civil Eng.* 11: 133–156.
- Haaland, S.E. (1983). Simple and explicit formulas for the friction factor in turbulent pipe flow. *J. Fluids Eng.* 105(1): 89–90.
- Shah, R.K., London, A.L. (1978). *Laminar Flow Forced Convection in Ducts*. Academic Press.
- Gnielinski, V. (1976). New equations for heat and mass transfer in turbulent pipe and channel flow. *Int. Chem. Eng.* 16(2): 359–368.
- Gnielinski, V. (2009). Heat transfer coefficients for turbulent flow in concentric annular ducts. *Heat Transfer Eng.* 30(6): 431–436.
- Gnielinski, V. (2013). On heat transfer in tubes. *Int. J. Heat Mass Transfer* 63: 134–140.
- VDI e.V. (2010). *VDI Heat Atlas*, 2nd ed., chapter G2. Springer.
- Dittus, F.W., Boelter, L.M.K. (1930). Heat transfer in automobile radiators of the tubular type. *Univ. California Publ. Eng.* 2: 443–461.
- Jackson, J.D. (2002). Consideration of the heat transfer properties of supercritical pressure water in connection with the cooling of advanced nuclear reactors. *Proc. 13th Pacific Basin Nuclear Conference*, Shenzhen, China.
- McAdams, W.H., Woods, W.K., Heroman, L.C. (1942). Vaporization inside horizontal tubes II: benzene-oil mixtures. *Transactions of the ASME* 64: 193–200.
- Pan, L., Oldenburg, C.M., Wu, Y.-S., Pruess, K. (2011). *T2Well/ECO2N Version 1.0: Multiphase and Non-Isothermal Model for Coupled Wellbore–Reservoir Flow of Carbon Dioxide and Variable Salinity Water*. Report, Lawrence Berkeley National Laboratory, Berkeley, CA.
- Shi, H., Holmes, J.A., Durlofsky, L.J., Aziz, K., et al. (2005). Drift-flux modeling of two-phase flow in wellbores. *SPE Journal* 10(1): 24–33.
- Tonkin, R., et al. (2023). *Geothermics* 110: 102653.
- Sawaryn, S.J., Thorogood, J.L. (2005). A compendium of directional calculations based on the minimum curvature method. *SPE Drilling & Completion* 20(1): 24–36.

**Fluid properties**
- Bell, I.H., Wronski, J., Quoilin, S., Lemort, V. (2014). Pure and pseudo-pure fluid thermophysical property evaluation and the open-source thermophysical property library CoolProp. *Ind. Eng. Chem. Res.* 53(6): 2498–2508.
- Wagner, W., Pruß, A. (2002). The IAPWS formulation 1995 for the thermodynamic properties of ordinary water substance for general and scientific use. *J. Phys. Chem. Ref. Data* 31(2): 387–535.
- Span, R., Wagner, W. (1996). A new equation of state for carbon dioxide covering the fluid region from the triple-point temperature to 1100 K at pressures up to 800 MPa. *J. Phys. Chem. Ref. Data* 25(6): 1509–1596.

**Numerical methods**
- Golub, G.H., Welsch, J.H. (1969). Calculation of Gauss quadrature rules. *Math. Comp.* 23(106): 221–230.
- Golub, G.H., Van Loan, C.F. (2013). *Matrix Computations*, 4th ed. Johns Hopkins University Press.
- faer: a Rust linear-algebra library (sparse LU used for the wellbore system), https://github.com/sarah-quinones/faer-rs, MIT licence.
- libm: a pure-Rust port of the FreeBSD/fdlibm math library (erfc in the Rust engine), https://github.com/rust-lang/compiler-builtins/tree/main/libm, MIT licence.
