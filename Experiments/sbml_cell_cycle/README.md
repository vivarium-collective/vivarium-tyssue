# SBML cell cycle in every cell

A demonstration of two things:

1. **SBML integration with tyssue.** A BioModels SBML file is read directly and
   compiled once into a vectorised numpy right-hand side
   (`vivarium_tyssue/sbml/vectorized.py`, `VectorizedSBML`). There is no
   COPASI/roadrunner call per cell. The whole population's ODEs are one
   `(n_species, n_cells)` array operation.
2. **A subcellular model running in every cell.** The `SBMLCellCycle` process
   (`vivarium_tyssue/processes/cell_cycle.py`) gives each face its own copy of the
   model. Each cell reads its phase from its own cyclins, with rules calibrated so
   the phases last as long as in real human cells (G1/S/G2/M = 11/8/4/1 h of a
   24 h cycle). It grows through interphase, holds its size in M and divides at
   mitotic exit. A daughter inherits her mother's molecular state.

The full write-up, with single-cell analysis and figures, is in
`sbml_cell_cycle_analysis.ipynb`.

## The model — Gérard & Goldbeter 2011 skeleton ([BIOMD0000000941](https://www.ebi.ac.uk/biomodels/BIOMD0000000941))

C. Gérard & A. Goldbeter, *A skeleton model for the network of cyclin-dependent
kinases driving the mammalian cell cycle*, Interface Focus 1:24–35 (2011).

This is a single-cell, deterministic ODE model of the mammalian Cdk network. It is
the stripped-down backbone of the authors' 39-variable model and keeps only the
feedback loops that make the cycle oscillate and switch. The SBML has six
variables:

| symbol | SBML species | meaning |
|---|---|---|
| $M_d$ | `cyclin_D_Cdk4_6` | cyclin D/Cdk4–6 (G1) |
| $E2F$ | `transcription_factor_E2F_active` | active E2F |
| $M_e$ | `cyclin_E_Cdk2` | cyclin E/Cdk2 (G1/S) |
| $M_a$ | `cyclin_A_Cdk2` | cyclin A/Cdk2 (S/G2) |
| $M_b$ | `cyclin_B_Cdk1` | cyclin B/Cdk1 (G2/M) |
| $Cdc20$ | `Cdc20_active` | active Cdc20 (APC/C, mitotic exit) |

$$
\begin{aligned}
\frac{dM_d}{dt} &= v_{sd}\,\frac{GF}{K_{gf}+GF} - V_{dd}\,\frac{M_d}{K_{dd}+M_d}\\
\frac{dE2F}{dt} &= V_{1e2f}\,\frac{E2F_{tot}-E2F}{K_{1e2f}+E2F_{tot}-E2F}\,(M_d+M_e) - V_{2e2f}\,\frac{E2F}{K_{2e2f}+E2F}\,M_a\\
\frac{dM_e}{dt} &= v_{se}\,E2F - V_{de}\,M_a\,\frac{M_e}{K_{de}+M_e}\\
\frac{dM_a}{dt} &= v_{sa}\,E2F - V_{da}\,Cdc20\,\frac{M_a}{K_{da}+M_a}\\
\frac{dM_b}{dt} &= v_{sb}\,M_a - V_{db}\,Cdc20\,\frac{M_b}{K_{db}+M_b}\\
\frac{dCdc20}{dt} &= V_{1cdc20}\,M_b\,\frac{Cdc20_{tot}-Cdc20}{K_{1cdc20}+Cdc20_{tot}-Cdc20} - V_{2cdc20}\,\frac{Cdc20}{K_{2cdc20}+Cdc20}
\end{aligned}
$$

$E2F_{tot}=3$ and $Cdc20_{tot}=5$ are conserved totals. The only external input is
the growth factor $GF$.

**The loop:**
1. GF drives cyclin D.
2. Cyclin D, and then cyclin E, flip E2F on. Cyclin E feeds back positively, which
   makes this the G1/S switch.
3. E2F makes cyclins E and A.
4. Cyclin A switches E2F off and removes cyclin E (negative feedback), and it drives
   cyclin B.
5. Cyclin B activates Cdc20, which destroys cyclins A and B. That is mitotic exit,
   and the loop resets.

**Behaviour** (measured with this engine):
- Units (Gérard & Goldbeter 2011, Table 2): concentrations in µM ("tentatively"),
  time in hours. The SBML file declares COPASI's mmol / mL / h defaults instead.
- The period is **23.6 h** at GF = 1, and it barely depends on GF
  above threshold.
- A full cycle needs **GF > 0.072**. Below that the cell sits in a stable G0 steady
  state, so GF acts as an on/off switch rather than a rate dial.
- The decision about the next cycle is made ~3 h before the previous
  mitotic exit. A cell that loses GF after that point divides at the end of its
  current cycle, and its two daughters divide once more. Arrest therefore lags by
  one to two rounds, up to 4× the cells.

## Coupling to the vertex model

- **Growth factor.** GF = 1 in every cell, so every cell cycles.
  - The process can also drive any SBML constant per cell from a `face_df` column,
    or from a ratio such as `"area/prefered_area"` (`input_columns` /
    `input_functions` / `input_args`).
  - It's unused here. The model's late commitment (below) makes such couplings lag
    by one to two division rounds.
- **Model → mesh: phases decide growth and division.** Every step each cell's phase
  is read from its own state by ordered rules (`phases` in the process config; first
  match wins, else G1). They are calibrated so that each phase gets its measured
  share of the cycle:

  | phase | rule | share: target | share: 300 noisy cells | the cell |
  |---|---|---|---|---|
  | M | Cdc20 > 1.4, cyclin A < 0.5, 0.1 < cyclin B < 0.69 | 4.2% (1 h) | 4.0 ± 1.1% | holds its size; divides on leaving M |
  | G2 | cyclin A < 1.47, cyclin B > 0.69 | 16.7% (4 h) | 16.4 ± 4.3% | grows |
  | S | cyclin B > 0.93 | 33.3% (8 h) | 33.7 ± 6.8% | grows |
  | G1 | otherwise | 45.8% (11 h) | 45.9 ± 3.9% | grows |

  - **Where the targets come from.** A typical rapidly proliferating human cell
    with a 24 h cycle spends ~11 h in G1, ~8 h in S, ~4 h in G2 and ~1 h in M
    (Cooper, *The Cell: A Molecular Approach*, 2nd ed. 2000,
    [NCBI Bookshelf NBK9876](https://www.ncbi.nlm.nih.gov/books/NBK9876/); Cooper &
    Hausman, 4th ed. 2007, p. 650;
    [BioNumbers 112260](https://bionumbers.hms.harvard.edu/bionumber.aspx?id=112260)).
    The model's own period, 23.6 h, is close to that cycle.
  - **What is literature-based and what is fitted.**
    - The order follows the biology: cyclin E/Cdk2 at G1/S, cyclin A/Cdk2 through S
      and G2, cyclin B/Cdk1 at G2/M, and APC/C-Cdc20 destroying cyclin A and then
      cyclin B in mitosis (Gérard & Goldbeter 2011, 2012).
    - **M** has a literature reading: Cdc20 active (above the midpoint of its
      0.47–2.36 range), cyclin A already destroyed (it is degraded from
      prometaphase; den Elzen & Pines 2001, *JCB* 153:121), and cyclin B being
      destroyed (from metaphase; Clute & Pines 1999, *Nat Cell Biol* 1:82). Mitosis
      ends when cyclin B is gone (< 0.1). The 0.69 cut-off is fitted to a 1 h M.
    - **The S and G2 boundaries are only duration cut-points.** Taken literally,
      the skeleton model's events give the wrong lengths, because its Cdk1/Cdc20
      pulse is broad. With G1/S at the cyclin E peak, S/G2 when cyclin A switches
      E2F off, and M from cyclin A to cyclin B destruction, the shares come out at
      33 / 22 / 36 / 8%.
  - **Growth.** Cells grow through interphase, G1, S and G2 (Tzur et al. 2009,
    *Science* 325:167; Son et al. 2012, *Nat Methods* 9:910). Each such cell gets
    the `grow_cells` behavior each step. `prefered_area` grows at
    `growth_rate` = ln 2 / (23/24 × cycle), so it doubles over interphase, and
    `prefered_perimeter` grows as its square root.
  - **Division at mitotic exit.** A cell gets `split_cells` when it leaves M for G1
    (`division_exit_to`), i.e. when cyclin B has been destroyed, as cytokinesis
    follows anaphase. Both halves restart from target area 1 and the matching
    perimeter.
  - **Size cap (a guard only).** `max_prefered_area` = 3. About 0.1% of noisy cells
    fall into the skeleton model's non-oscillating state, which reads as G1, and
    would otherwise grow without limit. A cycling cell reaches ~2 before it divides.
  - **Initial sizes.** The initial cells start at the target size their phase
    implies, so a cell seeded late in G2 doesn't split at birth size.
  - Neither uses `grow_divide`, which grows a cell to `crit_area` and then splits it.
- **Inheritance.**
  - Every step, each state variable is written to a `face_df` column `cc_<species>`,
    plus `cc_phase` and `cc_last_division`.
  - The mother keeps her `unique_id`. `split_cells` stamps the daughter's
    `mother_uid`, and the process starts the daughter from her mother's live state.
  - It can't use the copied `cc_*` row. tyssue's EventManager shuffles queued
    behaviors, so the split can run before that step's state write. The daughter
    would then start in M, leave it and split again at half size.
- **Heterogeneity.**
  - Initial cells get random phases along the limit cycle.
  - Each cell gets its own lognormal factor (CV 0.1) on `vsa`, `vse` and `Vde`, the
    rates the period is most sensitive to. Sister cells therefore drift apart.
- **Time.** `time_scale = 1.18` h of model time per sim unit, so one cycle is ~20 sim
  time units.

## The run: a growing sheet

The flat square sheet (`test_square.hf5`, 206 cells) runs with a **free border**:
`model_factory`, not `model_factory_bound`, which zeroes the force on every
`boundary` vertex. The sheet spreads as it grows.

| | |
|---|---|
| GF | 1 in every cell |
| mechanics | viscosity 0.02 (dt 0.002), `prefered_perimeter` 3.5, `perimeter_elasticity` 0.5, area elasticity 1 |
| rosettes | 4-fold vertices resolve after a 10 min mean wait (`p_4` 7.08, `p_5p` 0.708 per sim unit); tyssue's defaults gave ~12 h |
| cell cycle | ≈ 20 time units (measured 20.15); grow in G1/S/G2 at 0.036, divide at mitotic exit |
| run | to 1200 cells (t = 50.0, 997 divisions, 206 → 1203 cells), snapshot every 0.25 |
| final mesh | 0 folded, 0 invading vertices, 0 overlapping pairs (`find_intersections(strict=True)`, checked on every frame) |

**Why it stays clean, and why it stops at 1200 cells.**
- A freely growing vertex sheet eventually folds, because nothing in the model
  resists self-intersection.
- How large it gets first is set by how fast the mechanics relax compared with
  growth, i.e. area elasticity ÷ viscosity. With the earlier grow-then-split
  coupling, the first fold came at ~400 cells at viscosity 0.2 and at ~1500–1600 at
  0.02, so the run stops at 1200.
- The parameter sweeps behind this are in `SWEEPS.md`. Division rate, perimeter
  target, line tension, the T1 threshold and the rosette detachment rate matter far
  less. About 1 seed in 10 folds before 1200 cells at any detachment rate tried.
- The low viscosity needs a 10× smaller time step, so the run takes ~10 minutes.
  The solver's per-step History would hold ~30,000 frames, so `run()` advances
  one 0.25-unit frame at a time and snapshots the mesh itself.

**Checked in the run's snapshots:**
- **Phase lengths per cell** (804 complete cycles, 0.3 h frame resolution): G1
  10.7 ± 1.5 h, S 7.8 ± 1.3 h, G2 3.9 ± 0.6 h, M 1.0 ± 0.2 h, cycle 23.8 h, i.e.
  45.0 / 32.8 / 16.4 / 4.2% (target 45.8 / 33.3 / 16.7 / 4.2%).
- **Phase counts in the tissue are not phase lengths.** A snapshot of the growing
  tissue has 55 / 29 / 13 / 3% of its cells in G1 / S / G2 / M, because an
  exponentially growing population has more young cells than old ones. A phase
  spanning cell-cycle ages a₁–a₂ holds 2(2^−a₁ − 2^−a₂) of the cells, which
  predicts 54.4 / 30.2 / 12.4 / 2.9%.
- 1011 of the 1014 splits seen in the snapshots have the mother in M one frame
  (0.25) earlier. The other 3 are founding cells seeded late in M that divided
  before t = 0.25, when the t = 0 frame's phase column was not yet written.
- Target area grows in G1, S and G2 at the configured rate (0.9% per frame) and not
  at all in M.
- Division-to-division time is 20.15 on average (minimum 17.8, maximum 25.2); no
  cell divides twice in a row.

**The notebook also makes two GIFs** (`outputs/figures/growth_phase.gif` and
`growth_cyclinB.gif`).
- The axes are fixed to the union of all frames' extents, so the growing tissue
  stays in view. The snapshot figures instead zoom each panel to its own tissue, with
  a common 5-unit scale bar, so the small early sheet isn't lost in empty space.
- `growth_phase.gif` colours cells by their phase (G1 / S / G2 / M), read from each
  cell's own cyclins. `growth_cyclinB.gif` colours them by cyclin B.
- Cells that divided within the last time unit have a magenta outline.

## Second run: growth, then replicative senescence

`python sbml_cell_cycle.py senescence [--seed N]` starts from the same sheet and
mechanics. Each division lowers the lineage's sensitivity to growth factor, so the
tissue grows for a few cycles and then stops for good.

- **Replicative age.**
  - `split_cells` increments a `generation` column on the mother before the split,
    so both halves carry it.
  - The process maps it to the model's input: GF = 0.05^generation
    (`input_columns: {GF: generation}`, `input_functions: {GF: exponential}`).
- **Arrest comes from the model.** Only generation 0 is above the GF > 0.072
  threshold. The commitment lag carries lineages through two to four divisions,
  mostly three,
  and the G1/S switch then holds them in G0. Generation never decreases, so the
  arrest is irreversible.
- **Extra phase rule:** `G0: cyclin_D_Cdk4_6 < 0.04`, checked after M, G2 and S.
  - Cyclin D is the model's mitogen sensor. 0.04 is its steady state at the
    cycling threshold (0.043 at GF = 0.072), so the rule reads "this cell's
    mitogen signal is below the level that sustains cycling".
  - A cell finishing a committed cycle is still labelled S, G2 or M. Its mitotic
    exit can lead straight into G0, so division is on leaving M for G1 **or** G0.
  - G0 cells never divide.
- **Growth through interphase and in G0,** at the growth run's rate. In a
  committed last cycle cyclin D has already collapsed, so G1 reads as G0; growing
  in G0 as well keeps such a cell from dividing undergrown. (With the earlier
  rules, growth in G1 + G2 only left those cells to divide undergrown, and the
  sheet folded at ~540 cells.)
- **Senescent enlargement.**
  - G0 cells keep growing until `max_prefered_area` = 2 (twice the birth area).
  - With the earlier rules, arrested cells left at their size sat packed at area
    0.75–0.85, and late divisions among them folded 4 of 5 seeds.
  - The cap also stops the rare non-oscillating cell from inflating.
- **No minimum division interval.** The earlier rules needed one: at GF = 0.05
  cyclin A peaked right at the old M rule's 2.0, and a just-split cell flipped
  M → G2 → M and split again (3–5% of divisions). Dividing at mitotic exit, with
  Cdc20 required for M, removes this. In a 400-lineage single-cell check no
  division interval was below half a cycle. Without the Cdc20 condition, the
  arrested cells' small damped cyclin B rebounds read as extra mitoses (5.5
  instead of 2.6 divisions per lineage).

| seed | final cells | fold | 95% of growth by | G0 at t = 120 | mean area | final generations 2 / 3 / 4 |
|---|---|---|---|---|---|---|
| 20260930 | 1324 | 6.43 | 63.75 | 99.5% | 1.80 | 26 / 69 / 5% |
| 2 | 1284 | 6.23 | 63.25 | 99.8% | 1.80 | 30 / 65 / 4% |
| 3 | 1322 | 6.42 | 64.0 | 99.5% | 1.80 | 26 / 69 / 5% |
| 4 | 1355 | 6.58 | 64.5 | 99.5% | 1.81 | 24 / 69 / 6% |
| 5 | 1352 | 6.56 | 66.75 | 99.7% | 1.79 | 25 / 68 / 7% |

- All five reach t = 120 with every 0.25 frame clean (`find_intersections(strict=True)`).
- The shortest division-to-division time is 18.2.
- Compared with the earlier rules (1032–1066 cells, 5.0–5.2×, generations 2 / 3
  ≈ 57 / 41%), most lineages now make one more division. Dividing at mitotic exit
  rather than at M entry gives a committed low-GF cycle the extra hours it needs
  to finish.
- **The tissue grows in two steps.**
  - It tracks the GF = 1 run to ~800 cells at t ≈ 40.
  - It then slows, and grows in a last wave (the committed cycles of the
    generation-2 and -3 cells) to a plateau by t ≈ 70.
- Each seed still has 30–50 divisions after t = 70 (3–4%). These are generation-3
  cells finishing a committed cycle that runs slower at their very low GF
  (division-to-division ~28 instead of ~20). Each goes through S, G2 and M.
- At low GF, Cdc20 can switch off just before cyclin B falls below 0.1, so ~4% of
  low-GF mitoses end slightly early (checked at 0.01 h resolution over 400
  lineages). They are still real mitoses: every division after a lineage's first
  is preceded by S and G2.
- Mean cell area rises from ~1.3 to 1.8 as G0 cells enlarge.
- The notebook (Section 5) adds:
  - time series (cell number, phases, generations, d ln N/dt, mean and tissue area);
  - snapshots;
  - two GIFs (`senescence_phase.gif` and `senescence_generation.gif`);
  - a lineage trace;
  - the final-generation distribution.

## Running

```bash
conda activate vivarium-tyssue
cd Experiments/sbml_cell_cycle
python sbml_cell_cycle.py
for s in 20260930 2 3 4 5; do python sbml_cell_cycle.py senescence --seed $s; done
jupyter nbconvert --to notebook --execute --inplace sbml_cell_cycle_analysis.ipynb
```

- The senescence runs write `outputs/senescence/` (default seed) and
  `outputs/senescence_seed<N>/`, with the same files as the growth run.
- `outputs/growth/history.hf5` holds vert/edge/face snapshots every 0.25 time
  units, including every cell's `cc_*` state.
- `python sweep_folding.py ...` reruns the folding sweeps; see `SWEEPS.md`.
- `outputs/growth/summary.csv` holds the per-time summary.
- The figures and GIFs are in `outputs/figures/`.
- Both `data/` and `outputs/` are git-ignored.

## Limitations

- **No size checkpoint.** The cycle runs on its own clock. Growth is prescribed by
  phase, and a cell divides at mitotic exit whatever size it has actually reached.
- **S and G2 are fitted, not observed.** The skeleton model has no DNA-replication
  variable and no Cdc25/Wee1 switch at G2/M, so its S/G2 and G2/M boundaries are
  cut-points calibrated to measured phase lengths (see the phase table). The
  phase lengths are for a generic 24 h human cell, not for a specific epithelium.
- **No CKIs (p21/p27) or pRB**, so there is no DNA-damage checkpoint.
- **Commitment is set before the previous mitotic exit.** Any signal coupled to GF
  acts one to two division rounds late. Models with a G1 restriction point
  (BIOMD0000000730, Conradie 2010 BIOMD0000000265) are drop-in replacements through
  `model_source`.
- **Deterministic** apart from the random initial phases and per-cell parameter
  noise. Runs are reproducible: `seed_all()` seeds numpy and Python's `random`, which
  tyssue's EventManager uses, and BLAS is pinned to one thread.
- **The vertex model has no anti-self-intersection term.** A free, growing sheet
  folds eventually: at ~1500–1600 cells with these mechanics. That is what bounds
  the run length.
