# FittsBench: audited project plan

Authoritative as of 2026-09-06. This supersedes the earlier plan, which scoped
Henze, off-grid memorisation claims, and a set of locally-derived numbers that
had not been regenerated from source.

Every statement below is one of four kinds:

- **Source fact** — supported by a cited external source.
- **Derived value** — recomputed from cited source data.
- **Project rule** — a design choice fixed here, not a claim from a paper.
- **Pending** — must be regenerated from local files before it can be reported.

No result from an unavailable local file is treated as verified.

---

## 1. Question

Can a general-purpose LLM predict aggregate human pointing-task time for
conditions where real human measurements and classical HCI models are both
available?

Recent work shows LLM behaviour can diverge from human behaviour in interface
tasks. FittsBench asks a narrower quantitative question and compares against
Fitts-law baselines. It does not claim an LLM simulates a human motor system.

**Research gap wording.** Not "nobody has tested LLMs on motor behaviour" — that
is unprovable. Instead: *in the literature reviewed for this project, we did not
identify a study benchmarking general-purpose LLM predictions of quantitative
pointing-task time directly against classical Fitts-law baselines on the
MacKenzie and Pointing Dynamics datasets.* That is a literature-search
statement.

---

## 2. Terminology (project rule)

There is no single "movement time". Datasets measure different intervals with
different event boundaries, so every condition names its dependent variable:

- **`mackenzie_mt`** — the movement-time variable in MacKenzie's Table 1.
- **`pdd_click_to_click`** — one click to the next in the processed PDD
  indexing, `2 * (N1 - N0)` ms. **Not** pure movement time: it contains a
  pre-movement interval, the motion, corrections, settling and the click.
- **`pdd_threshold_onset_to_click`** — `2 * (N1 - ndelta)` ms, where `ndelta` is
  an algorithmic velocity/acceleration onset estimate. **Not** a physiological
  reaction time.
- **"pointing-task time"** — the generic term when discussing both together.

Never assert that MacKenzie MT and PDD click-to-click share event boundaries.

---

## 3. Fitts formulations

Both are implemented under separate names, and no code path substitutes one for
the other. Every table names its formulation.

- Original Fitts: `ID_F = log2(2A / W)`
- Shannon: `ID_S = log2(A / W + 1)`

**Project rule.** The original form is used *only* to reproduce MacKenzie's
published `53 + 148 ID`. The Shannon form is the core formulation everywhere
else, including PDD, whose source paper uses it.

Reciprocal-slope rate `1000/b` bits/s may be reported, named as such, and not
silently equated with every modern definition of throughput.

---

## 4. Datasets

### MacKenzie 1992, Graphics Interface, Table 1 — present

16 aggregate conditions from a stylus point-select task: amplitude, width,
movement time, error rate. Geometry is in experimental units (1 unit = 8
pixels); the paper gives no display size, so millimetres are unrecoverable.

Derived values, recomputed from the rounded table:

- `53.725 + 147.850 ID_F`, r = 0.992111
- `81.365 + 172.836 ID_S`, r = 0.995051

Ground truth for the benchmark is the published table MT; the core difficulty
metric is Shannon ID; the 16 conditions are the evaluation units.

### Pointing Dynamics Dataset — present and verified

Reciprocal 1D mouse pointing, 12 participants, 8 conditions at nominal Shannon
IDs 2/4/6/8, 7,732 trajectories. Distances 212 mm and 353 mm.

**Sampling rate.** Acquisition was 1,000 Hz; preprocessing downsamples to
**500 Hz**, so one processed index is **2 ms**. The 1,000 Hz figure is hardware
rate, not processed rate.

**Availability.** The download URL cited by OFC4HCI is dead as of 2026-09-06
(301 to a 404), but the OFC4HCI repository ships the index pickle. The local
copy passes the participant, trajectory, geometry, index-order, and time-base
gates. See `data/README.md` for its checksum and provenance.

### Excluded

Henze (2011): out of scope, no research question depends on it. TouchML remains
outside the core RQs because it is not a movement-time dataset; its optional
local archive has passed the schema gate and supplies spatial-accuracy summaries.

---

## 5. Aggregation (project rule, not a source claim)

For trial-level data:

1. Compute each trial's time.
2. Within each participant and condition, take that participant's mean.
3. Average participant means with **equal participant weight**.

Participants contribute unequal numbers of retained trials, so pooling all
trials equally would let the most prolific participant pull the condition mean.
The pooled-trial mean is computed alongside as a sensitivity analysis, and the
report states which is primary.

If the retained subset excludes invalid selections, the benchmark is on that
retained subset and must be described that way.

---

## 6. Research questions

**RQ1 — zero-shot.** Can the model predict aggregate condition time without
receiving measurements from that experiment? Evaluate each dataset separately;
never compare raw milliseconds across datasets as if the devices and timing
definitions matched.

**RQ2 — calibration.** How does error change with 0, 1, 3, 5 measured anchors?
The 1-anchor case is exploratory: a two-parameter line is not identifiable from
one point. For k ≥ 2, compare against a Fitts regression fitted on **the same
anchors**. A classical-model win is a valid result.

**RQ3 — representation.** Does prediction change when the same condition is
given as structured numbers, natural language, or a rendered interface? PDD
only, at most 8 conditions, one vision model, 3 repeats. Blocked with PDD.

---

## 7. Anchors (pre-registered)

Frozen to `data/splits/anchors_seed518.json` before any model call. Seed 518 is
used only for deterministic tie-breaking.

- Nested: 1 ⊂ 3 ⊂ 5.
- Spread across the difficulty range by farthest-point ordering over levels.
- PDD: the 3-set spans three distinct IDs; the 5-set covers all four IDs plus
  one paired condition.
- Anchors are drawn only from conditions with a real measured value, and are
  **excluded from the scored set**.

Never changed after results are seen. Split sensitivity is characterised by
running the classical baseline over every admissible split and reporting where
the chosen one sits.

---

## 8. Protocol

Two current general-purpose models from different providers; exact ids frozen
and the *served* model id recorded. Two semantically equivalent prompt versions,
frozen before the benchmark. **Three independent calls** per configuration.

Current frontier models reject sampling parameters, so no temperature is sent
and repeated calls are genuinely stochastic. The three-repeat spread is
therefore part of the result, not noise.

PDD prompts expose physical millimetres plus the device and instruction text.
MacKenzie prompts use pixels and say so, because millimetres are unrecoverable.
Pixel geometry is retained in metadata for provenance either way.

Every run records: dataset, dependent variable, condition ids, geometry, anchor
ids, split seed, prompt version, full prompt, model id and parameters, repeat,
raw response, parsed response, parse status, timestamp, usage, and time-base
provenance. Raw outputs are immutable. Parse failures are recorded and reported
as a rate.

---

## 9. Metrics

- **Primary MAE**: `e_i = mean_r |pred_ir − y_i|`, then `MAE = mean_i e_i`.
  Errors are averaged, not predictions: averaging predictions would report a
  three-call ensemble nobody deploys.
- **RMSE** per repeat, averaged across repeats.
- **Repeat variability**: per-repeat MAEs and their SD.
- **Bootstrap**: 10,000 resamples of the condition-level errors, fixed seed,
  percentile 95% interval. This is a **condition-resampling interval**, not a
  participant-population confidence interval. n = 16 (MacKenzie), n = 8 (PDD).
- **Spearman** between human and predicted condition time; implied Shannon fit
  with its a, b and correlation.
- **Recalibration diagnostic**: residual MAE after regressing truth on
  prediction. Secondary; raw error stays primary.
- **Equal-ID delta**: `|T(D1,W1) − T(D2,W2)|` within a nominal-ID pair.
  Diagnostic only. A zero delta shows consistency with a difficulty-only rule;
  it does **not** show the model used Fitts' law.

No confirmatory significance test is pre-registered: 16 and 8 aggregate cells,
and the project is descriptive.

---

## 10. Secondary error-rate analysis

Fit Shannon a, b on MacKenzie MT; feed observed MT as `MT_e` into Wobbrock et
al. (2008) Eq. 12; compare with the observed error column. Human ground truth is
the observed column, never the model output.

Acceptance: reproduce Eq. 13's identity, `1 − erf(2.066/√2) ≈ 0.0388`, before
using the model on data.

**Known limitation, measured.** Fitting the reference law to the same times used
as `MT_e` makes the residuals mean-zero by construction, so predictions are
pinned near 4% and cannot reproduce the observed width dependence. See the
README. Reported as a labelled negative transfer result.

---

## 11. Off-grid conditions

Optional. A frozen seed-518 grid now contains 12 synthetic conditions per core
dataset, selected away from integer Shannon-ID levels and within each observed
ID range. Synthetic conditions have no measured human ground truth, so they are
excluded from primary MAE. The offline reference value is the source dataset's
Shannon fit and is labelled a **fit proxy** and **parametric stress test**.
Model scoring remains pending until an explicit optional call is made and is
never described as a memorisation test or evidence of contamination.

### Other optional extensions

- **FFitts and Dual Gaussian:** equations and deterministic tests are present.
  They are not scored without a physically calibrated touch dataset containing
  the dependent variables each model requires.
- **TouchML:** archive fetch, checksum, schema audit, and spatial summary are
  implemented. Raw files remain ignored because no explicit licence ships in
  the archive. TouchML is not inserted into movement-time RQs.
- **Personal devices:** `web/tapping.html` collects six fixed conditions on a
  phone or trackpad and exports local JSON. The loader requires real exports;
  no demonstration result is fabricated.
- **Optional LLM run:** off-grid dry-run expansion reuses the existing
  OpenRouter adapter and frozen model IDs. No inference is part of the offline
  preparation or `make all`.

---

## 12. Gates

Stop conditions, not warnings.

- **A** — MacKenzie: reproduce both fits from the committed table.
- **B** — PDD: 8 conditions, IDs 2/4/6/8, geometry internally consistent and
  consistent with the reported display.
- **C** — PDD time base: measured `dt` within 1% of 0.002 s, or inherited
  provenance recorded.
- **D** — splits: nesting and coverage verified before any call.
- **E** — runs: every record self-describing; anchors never in the scored set.
- **F** — pilot: no earlier pilot number is quoted until regenerated from raw
  files. None currently are.
- **G** — report: every number traces source → loader → run → table.

---

## 13. What this project will not claim

That an LLM is a human motor simulator; that PDD hardware 1,000 Hz is the
processed rate; that PDD indices are 1 ms apart; that `N1 − N0` is pure movement
time or `ndelta − N0` a reaction time; that `53 + 148 ID` is a Shannon
regression; that slopes from different formulations are comparable; that the two
datasets share event boundaries; that 7,732 trajectories are 7,732 conditions;
that an equal-ID match proves internal use of Fitts' law; that off-grid
behaviour proves memorisation or generalisation; that Wobbrock output is ground
truth; that LLMs can replace usability studies; or that one anchor split
represents all splits.

---

## 14. Reproducibility rules

Raw source data is never edited. Raw model outputs are immutable. Every table
and figure is generated by code. Both ID formulas exist under separate names and
no path substitutes one for the other. PDD keeps physical and pixel geometry and
prompts in physical units. The PDD time base is 500 Hz / 2 ms. Anchor splits are
frozen before runs. The bootstrap seed is fixed and recorded. Exact model ids and
prompts are stored. Parse failures are logged. `make all` is the reproducibility
entry point and runs offline.

---

## 15. Course context

CSE 518, Stony Brook, Fall 2026. Project description due 8 September 2026;
presentations begin 10 November 2026; prototype and report due 9 December 2026.
Execution requires a 3-minute video and a GitHub link with a README.

The official page states both "one-page PDF" and "5-page slides" for the project
description. This plan does not guess which governs; check the current
instruction before submitting.

The demo must run from cached results with no live API call.

---

## References

See the README's reference list. Primary sources: MacKenzie (1992) GI, Müller et
al. (2017) TOCHI, Fischer et al. (2022) TOCHI, the OFC4HCI repository, Wobbrock
et al. (2008) CHI, and Fitts (1954).
