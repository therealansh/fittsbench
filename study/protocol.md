# FittsBench: Audited Research Project Plan

## Status

This is the authoritative project plan after a source-by-source audit.

Every statement in this plan is one of four types:

- **Source fact:** directly supported by a cited external source.
- **Derived value:** mathematically recomputed from cited source data.
- **Project rule:** a design choice fixed for this project. It is not presented as a fact from a paper.
- **Pending local verification:** a value that must be regenerated from local files before it can appear in the report.

No result from an unavailable local file is treated as verified.

---

# 1. Project title

**FittsBench: Can Large Language Models Predict Human Pointing Performance?**

---

# 2. One-paragraph summary

Large Language Models are being studied as synthetic users, but recent studies show that their behaviour can differ from real human behaviour in interface tasks [8, 9]. FittsBench asks a narrower quantitative HCI question: **can a general-purpose LLM predict aggregate human pointing-task time for conditions where real human measurements and classical HCI models are available?**

The project compares LLM predictions with two existing pointing datasets and with Fitts-law baselines. It separately tests zero-shot prediction, calibration from a small number of human examples, and sensitivity to how the same pointing condition is represented. The project does not claim that an LLM simulates a human motor system.

---

# 3. Fit to CSE 518

The official CSE 518 Fall 2026 page lists these topics:

- Human Information Processing System
- Interaction Behavior Modeling
- Computational Interface Design
- Interface Design Principles and Process
- Usability Testing
- Heuristic Evaluation
- State-of-the-art Research in HCI

The schedule contains six lectures titled **Human Performance Modeling** [1].

This project directly uses human performance modelling and interaction behaviour modelling.

## Course deliverables and dates

The official course page states:

- **September 8, 2026:** Project description due. The schedule says "Title and abstract in a one-page PDF."
- **November 10, 2026:** Project Presentation 1 begins.
- **December 9, 2026:** Project prototype and report due.
- Execution requires a **3-minute system video** and a **GitHub link with a README**.
- The presentation is **3 minutes plus 1 minute Q&A** [1].

The same course page also says **"Project description slides: 5-page slides"** in the grading section [1].

These two project-description format statements on the official page are inconsistent. The project plan will not guess which format overrides the other. The current Brightspace/instructor instruction must be checked for the actual submission format.

---

# 4. Research motivation

## 4.1 Synthetic-user motivation

Kuric, Demcak, and Krajcovic evaluated GPT on twelve first-click UX tests with 3,431 real participants. They report significantly different click distributions from humans in 53% of the tasks. They also report that personas, chain-of-thought prompting, and sampling changes did not produce sensible fidelity improvements [8].

Seshadri et al. studied LLM-simulated users for agent evaluation. They report that agent success rates can vary by up to 9 percentage points depending on the simulator LLM, showing that simulated users can miscalibrate evaluations [9].

These papers support the motivation that believable synthetic behaviour should not automatically be treated as human-equivalent behaviour.

## 4.2 Research gap wording

The project will **not** claim:

> Nobody has tested LLMs on motor behaviour.

That statement is too broad to prove.

The project will use the narrower wording:

> In the literature reviewed for this project, we did not identify a study that benchmarks general-purpose LLM predictions of quantitative pointing-task time directly against classical Fitts-law baselines on the MacKenzie and Pointing Dynamics datasets.

This is a literature-search statement, not a proof that no such paper exists.

---

# 5. Terminology

The project must not use one timing label for all datasets when the event definitions are not identical.

Use:

- **MacKenzie MT:** the movement-time variable reported in MacKenzie's published table [2].
- **PDD click-to-click time:** time from one target click/target switch to the next click/target switch in the processed PDD indexing scheme [4, 6].
- **Pointing-task time:** generic term used when discussing both datasets together.

Do not call PDD `N1-N0` "pure movement time."

Do not claim that MacKenzie MT and PDD click-to-click time have exactly the same event boundaries unless a source explicitly establishes that.

---

# 6. Fitts-law formulations

This section is mandatory because two different ID formulations appear in the sources.

## 6.1 Original Fitts formulation

MacKenzie's published Table 1 example first uses:

\[
ID_F = \log_2\left(\frac{2A}{W}\right)
\]

and reports:

\[
MT = 53 + 148ID_F
\]

with:

\[
r = .992
\]

[2]

Using the rounded Table 1 values, an independent least-squares recomputation gives approximately:

\[
MT = 53.725 + 147.850ID_F
\]

with:

\[
r = 0.992111
\]

This is a **derived value** from the published table.

## 6.2 Shannon formulation

The same MacKenzie paper recommends the Shannon formulation:

\[
ID_S = \log_2\left(\frac{A}{W}+1\right)
\]

[2]

Recomputing the same rounded Table 1 values with Shannon ID gives approximately:

\[
MT = 81.365 + 172.836ID_S
\]

with:

\[
r = 0.995051
\]

This is a **derived value** from the published table.

## 6.3 PDD formulation

The original Pointing Dynamics paper writes Fitts' law using the Shannon formulation:

\[
MT = a + b\log_2\left(\frac{D}{W}+1\right)
\]

and uses nominal IDs 2, 4, 6, and 8 [4].

## 6.4 Project rule for consistency

The project will use:

- **Original Fitts formulation only to reproduce MacKenzie's published `53 + 148 ID` result.**
- **Shannon formulation for the core Fitts baseline on both MacKenzie and PDD.**

This avoids comparing coefficients computed from different definitions of ID.

All tables must name the ID formulation explicitly.

---

# 7. Core dataset 1: MacKenzie stylus data

MacKenzie 1992 presents a detailed Fitts-law application based on a stylus point-select task and a table containing 16 aggregated conditions [2].

The table includes:

- amplitude \(A\);
- target width \(W\);
- movement time;
- error rate.

The published original-Fitts regression is:

\[
MT = 53 + 148ID_F,\quad r=.992
\]

[2]

The paper also introduces and recommends Shannon ID [2].

## 7.1 MacKenzie validation requirements

Before any LLM result is accepted, the project code must reproduce from the rounded table:

### Original Fitts ID

Approximately:

\[
a=53.725,\quad b=147.850,\quad r=0.992111
\]

### Shannon ID

Approximately:

\[
a=81.365,\quad b=172.836,\quad r=0.995051
\]

Use a documented numerical tolerance caused only by floating-point rounding.

## 7.2 MacKenzie ground truth

For the main benchmark:

- human ground truth = published table MT values;
- core ID = Shannon ID;
- the 16 table conditions are the resampling/evaluation units.

The project will not treat the individual underlying trials as available raw observations because this plan uses the published aggregate table.

---

# 8. Core dataset 2: Pointing Dynamics Dataset

The original PDD was introduced by Müller, Oulasvirta, and Murray-Smith in *Control Theoretic Models of Pointing* [4].

Fischer et al. later used the Pointing Dynamics Dataset in OFC4HCI and describe it as:

- reciprocal 1D mouse pointing;
- 12 participants;
- 8 task conditions;
- IDs 2, 4, 6, and 8;
- 7,732 trajectories in total [5].

The public OFC4HCI repository contains code for loading/using the PDD and requires the **Processed Data** for the relevant PDD routines [6].

---

# 9. Verified PDD task and apparatus

The original PDD paper states that:

- the task is one-dimensional reciprocal pointing;
- pointer motion is along the horizontal dimension;
- a new trial begins after the user clicks the previous target;
- users were instructed to click as fast as possible while keeping error rate below 5%;
- failed trials were not repeated [4].

The apparatus includes:

- Logitech G502 mouse;
- 12,000 DPI;
- 1,000 Hz **mouse hardware update rate**;
- constant resolution-aware control-display gain of 4.36;
- 24-inch AOC G2460PQU display;
- 1920 x 1080 resolution;
- 140 Hz display refresh;
- no VSync [4].

Important:

> **The 1,000 Hz value is the mouse acquisition/update rate, not the final processed-dataset sampling rate.**

---

# 10. Verified PDD conditions and physical units

The source paper uses two target-centre distances:

- 212 mm;
- 353 mm.

For 212 mm, the widths are:

- 70.6 mm for ID 2;
- 14.1 mm for ID 4;
- 3.32 mm for ID 6;
- 0.83 mm for ID 8.

For 353 mm, the widths are:

- 118 mm for ID 2;
- 23.5 mm for ID 4;
- 5.54 mm for ID 6;
- 1.38 mm for ID 8.

Each condition was repeated for 102 trials in the original experiment [4].

The OFC4HCI loader code identifies corresponding screen-pixel condition pairs [6]:

| ID | Distance px | Width px | Distance mm | Width mm |
|---:|---:|---:|---:|---:|
| 2 | 765 | 255 | 212 | 70.6 |
| 2 | 1275 | 425 | 353 | 118 |
| 4 | 765 | 51 | 212 | 14.1 |
| 4 | 1275 | 85 | 353 | 23.5 |
| 6 | 765 | 12 | 212 | 3.32 |
| 6 | 1275 | 20 | 353 | 5.54 |
| 8 | 765 | 3 | 212 | 0.83 |
| 8 | 1275 | 5 | 353 | 1.38 |

The pixel-to-mm row mapping above is obtained by joining the OFC4HCI pixel condition table with the original paper's distance/width/ID conditions. The project must keep both representations in condition metadata.

---

# 11. PDD prompt rule: use physical units

PDD prompts must expose physical geometry in millimetres.

Every PDD prompt must include:

```text
Device: mouse, constant gain 4.36, cursor constrained to horizontal movement.
Instruction: click the targets as fast as possible while maintaining an error rate below 5%.
```

Then give:

```text
Target-centre distance: <distance_mm> mm
Target width: <width_mm> mm
```

The condition JSON must also retain:

```json
{
  "distance_px": 765,
  "width_px": 51,
  "distance_mm": 212.0,
  "width_mm": 14.1,
  "id_shannon": 4
}
```

Pixels are kept for provenance and loader traceability. They are not the only geometry shown to the LLM.

---

# 12. PDD sampling rate: 500 Hz processed data

This distinction is fixed and must not change.

The original mouse data were acquired at 1,000 Hz [4].

The original PDD paper then states that preprocessing:

- drops the first 20 trials of each condition;
- downsamples the data to **500 Hz**;
- applies a Savitzky-Golay filter with a 101-sample window, described as 200 ms;
- adds velocity and acceleration derivatives [4].

Therefore the processed PDD has:

\[
f_s=500\text{ Hz}
\]

and:

\[
\Delta t=0.002\text{ s}=2\text{ ms}
\]

per processed sample.

The OFC4HCI README says the relevant code uses the **Processed Data** [6].

## 12.1 Loader assertion

**Project rule:** when the processed timestamp column is available, compute:

```python
dt = mean(diff(time))
```

and require:

```python
abs(dt - 0.002) <= 0.00002
```

This is a 1% engineering tolerance chosen by this project. It is not a tolerance stated in the paper.

If the assertion fails, the loader must stop.

## 12.2 Pickle-only path

If the project uses only an OFC4HCI-derived pickle containing indices but not source timestamps, conversion from indices to time uses the published processed-data rate:

```text
1 processed index = 2 ms
```

The run metadata must record that the time base was inherited from published processed-data provenance instead of re-measured from timestamps.

---

# 13. PDD timing variables

The OFC4HCI loader exposes trial indices including `N0`, `ndelta`, and `N1` [6].

## 13.1 Primary PDD outcome: click-to-click time

Define:

\[
T_{click-click}=2(N1-N0)\text{ ms}
\]

for the 500 Hz processed data.

The source task starts the next trial after the previous click. The original paper describes a typical selection as including an initial reaction period, movement toward the target, possible corrections/overshoot, settling, and finally clicking [4].

Therefore `N1-N0` is treated as a **click-to-click interval**, not pure motor movement time.

It can contain:

- pre-movement reaction interval;
- pointer motion;
- corrective motion;
- settling;
- dwell before the next click if present.

## 13.2 Secondary outcome: threshold-onset-to-click time

The OFC4HCI loader estimates a movement-onset index `ndelta` using a velocity/acceleration threshold rule [6].

Define:

\[
T_{threshold-onset-click}=2(N1-ndelta)\text{ ms}
\]

This is an algorithmic onset-based interval. Do not call `ndelta-N0` a physiological reaction time.

The secondary outcome is a robustness analysis only.

---

# 14. PDD aggregation rule

This is a **project design choice**, not a claim from the source papers.

The primary PDD condition mean will be computed as follows:

1. Compute each retained trial's click-to-click time.
2. Within each participant and each \((D,W)\) condition, pool left/right directions and compute that participant's mean.
3. Average the 12 participant means with equal participant weight.

Reason: participants can have different numbers of retained valid trajectories. Equal participant weighting prevents a participant with more retained trials from contributing more weight to the condition mean.

Also compute a **pooled-trial mean** as a sensitivity analysis.

The report must state which aggregation is primary.

## 14.1 Selection limitation

If the OFC4HCI trajectory subset removes invalid start/end selections, the resulting benchmark is a benchmark on that retained trajectory subset.

The report must not describe it as all raw PDD attempts unless the loader actually includes all attempts.

---

# 15. PDD values that are intentionally not hard-coded

The following values are **not accepted as source-verified facts** in this plan:

- a PDD regression such as `41 + 98 ID`;
- a doubled regression such as `82 + 196 ID`;
- a PDD slope-derived rate such as `5.10 bits/s`;
- a reaction-time-removed regression such as `44 + 194 ID`.

These were local intermediate results from earlier iterations and have not been independently regenerated here from the corrected 500 Hz loader and the final aggregation rule.

They must be generated by the implementation and written to `results/dataset_validation.csv`.

Only generated values that pass the loader audit can appear in the report.

---

# 16. Research questions

## RQ1: Zero-shot prediction

**Can a general-purpose LLM predict aggregate pointing-task time for held human conditions without receiving measurements from that experiment?**

For MacKenzie:

- target = published MT;
- core difficulty metric = Shannon ID.

For PDD:

- target = primary click-to-click time generated by the audited loader;
- core difficulty metric = source Shannon ID.

Evaluate each dataset separately.

Do not compare raw milliseconds between MacKenzie and PDD as if the devices and timing definitions are identical.

---

## RQ2: Calibration with human anchors

**How does prediction error change when the LLM receives a small number of measured human conditions from the same dataset?**

Modes:

- 0 anchors;
- 1 anchor;
- 3 anchors;
- 5 anchors.

The 1-anchor condition is exploratory because a two-parameter linear Fitts baseline cannot be identified from one point.

For 3 and 5 anchors, compare the LLM with a Fitts regression fitted using the **same anchors**.

The main question is:

> Does the LLM use the same small amount of human calibration data better than the simple Fitts baseline?

A classical-model win is a valid result.

---

## RQ3: Representation sensitivity

**Does prediction change when the same PDD pointing condition is represented as structured numbers, natural language, or a rendered interface?**

Scope:

- PDD only;
- maximum 8 conditions;
- one vision-capable model;
- 3 repeated calls per representation;
- all images generated programmatically from the same condition JSON.

Representations:

1. structured numeric/text condition;
2. natural-language description;
3. rendered 1D pointing interface.

For the image:

- preserve the same target geometry ratio;
- include a clearly labelled physical scale bar;
- do not print the hidden answer or human timing value;
- keep rendering rules fixed across conditions.

RQ3 tests the end-to-end combination of visual geometry extraction and performance prediction. A worse image result cannot be assigned uniquely to either component.

---

# 17. Anchor selection

This is a **pre-registered project rule**.

Store the exact split in:

```text
data/splits/anchors_seed518.json
```

Use seed:

```text
518
```

only for deterministic tie-breaking while constructing the split.

## 17.1 PDD rule

Because PDD has four distinct nominal Shannon IDs and two conditions per ID:

### 1 anchor

Choose one condition from the pre-registered seeded order.

Exploratory only.

### 3 anchors

Choose one condition from three different ID levels.

### 5 anchors

The first four anchors must contain one condition from each ID:

- 2
- 4
- 6
- 8

The fifth anchor is one unused paired condition chosen by the pre-registered seeded rule.

The 1-anchor set must be contained in the 3-anchor set.

The 3-anchor set must be contained in the 5-anchor set.

No anchor set can be changed after LLM results are seen.

## 17.2 MacKenzie rule

Use the same nested principle and spread anchors across the Shannon-ID range.

The exact condition IDs must be frozen in the same split file before model runs.

## 17.3 Split-sensitivity limitation

One LLM split does not prove that the result holds for every possible anchor selection.

To measure split sensitivity without a large API cost:

- evaluate the classical same-anchor Fitts baseline over all admissible anchor sets;
- report where the pre-registered split sits in that baseline distribution.

If budget permits, extra LLM splits can be exploratory, but they are not required.

---

# 18. Classical baselines

## 18.1 Full-data Shannon Fitts fit

For each dataset:

\[
T=a+bID_S
\]

using the dataset's audited condition-level human means.

This is a reference model.

## 18.2 Same-anchor Fitts fit

For RQ2:

- LLM and regression receive exactly the same human anchors;
- both predict the same held-out conditions.

This is the main fair baseline.

## 18.3 Interpolation

Use interpolation only when a held-out ID lies between supplied anchor IDs.

Clearly label it as a simple interpolation baseline.

## 18.4 Reciprocal-slope quantity

If \(b\) is measured in ms/bit, the project may report:

\[
1000/b\text{ bits/s}
\]

Call this the **reciprocal-slope index of performance/rate** and state the formula.

Do not silently equate it with every modern definition of Fitts throughput.

---

# 19. LLM protocol

## 19.1 Models

Core:

- two current general-purpose LLMs from different providers.

RQ3:

- one of the core models that supports image input.

Exact model IDs must be frozen and saved.

If a provider changes or removes a model during collection, do not merge outputs from different model IDs into one result.

## 19.2 Prompt versions

Use two semantically equivalent text prompt templates.

Freeze them before the main benchmark.

## 19.3 Repeated calls

Use **3 independent calls per reported LLM configuration**.

This is a project design choice used to measure repeated-call variability.

Do not claim repeated API calls are independent human observations.

## 19.4 Output format

Require structured output containing condition ID and predicted time.

Every run must save:

- dataset;
- dependent-variable definition;
- condition IDs;
- physical geometry;
- pixel geometry where applicable;
- anchor IDs;
- split seed;
- prompt version;
- full prompt;
- exact model ID;
- model parameters exposed by the API;
- repeat ID;
- raw response;
- parsed response;
- parse status;
- timestamp;
- token/cost metadata if available;
- time-base provenance for PDD.

Raw model outputs are immutable.

---

# 20. Main metrics

## 20.1 Single-call error aggregation

For condition \(i\), ground truth \(y_i\), prediction \(\hat y_{ir}\), and three repeats:

\[
e_i=\frac{1}{3}\sum_{r=1}^{3}|\hat y_{ir}-y_i|
\]

Then:

\[
MAE=\frac{1}{n}\sum_i e_i
\]

This is the **primary LLM MAE**.

It evaluates typical repeated-call absolute error without first averaging predictions into an ensemble.

## 20.2 RMSE

Compute RMSE per repeat and report the mean across the three repeats.

## 20.3 Repeat variability

Report:

- MAE for repeat 1;
- MAE for repeat 2;
- MAE for repeat 3;
- standard deviation of the three repeat-level MAEs.

## 20.4 Descriptive bootstrap interval

For the primary MAE, resample the **condition-level errors \(e_i\)** with replacement.

Project rule:

- 10,000 bootstrap resamples;
- fixed bootstrap seed;
- report percentile 95% interval.

Call it a:

> **95% condition-resampling bootstrap interval**

Do not present it as a participant-population confidence interval.

For MacKenzie, \(n=16\) condition cells.

For PDD, \(n=8\) condition cells.

## 20.5 Correlation

Report Spearman correlation between human condition time and predicted condition time.

If fitting an LLM-implied Fitts relationship, report its fitted \(a\), \(b\), and correlation using Shannon ID.

## 20.6 Recalibration diagnostic

Fit:

\[
T_{human}=\alpha+\beta\hat T_{LLM}
\]

and report residual MAE as a diagnostic separating scale/calibration error from remaining shape error.

This is secondary. Raw prediction error remains primary.

## 20.7 No confirmatory significance tests

No confirmatory null-hypothesis test is pre-registered for the core benchmark.

Reason: the main benchmark has only 16 and 8 aggregate condition cells, and the project is focused on descriptive prediction error and model comparison.

This is a project-analysis choice, not a universal statistical rule.

---

# 21. PDD equal-ID diagnostic

PDD contains two physical conditions for each nominal Shannon ID.

For each pair, compute:

\[
\Delta_{equalID}=
|\hat T(D_1,W_1)-\hat T(D_2,W_2)|
\]

This tests whether the LLM gives similar predictions to nominally equal-ID conditions even though distance and width differ.

This is a diagnostic only.

Do not claim that \(\Delta=0\) proves that the model internally represents Fitts' law.

---

# 22. Secondary MacKenzie error-rate analysis

MacKenzie's Table 1 includes observed error rates [2].

Wobbrock, Cutrell, Harada, and MacKenzie derive an error-rate model from Fitts-law parameters and validate it experimentally, reporting \(R^2=.959\) for 90 observed/predicted points [10].

Their derivation uses the Shannon formulation [10].

## 22.1 Project use

This is a **secondary exploratory transfer analysis**:

1. Fit Shannon \(a,b\) on the MacKenzie MT table.
2. Use the MacKenzie observed MT as the actual/effective movement-time input required by the Wobbrock model.
3. Predict error rate for each MacKenzie condition using the published Wobbrock equation.
4. Compare with MacKenzie's observed error rate.
5. Ask the LLM for error-rate predictions using the same condition context.
6. Compare LLM and Wobbrock errors.

Do not present the Wobbrock prediction as human ground truth.

Human ground truth is the MacKenzie observed error column.

## 22.2 Acceptance check

Implement the Wobbrock equation directly from the 2008 paper and reproduce at least one deterministic numerical check from the derivation before using it on MacKenzie.

---

# 23. Off-grid conditions

Off-grid conditions are optional.

They can test whether model predictions follow a Fitts-like parametric relationship for unseen synthetic geometry.

They do **not** have measured human ground truth.

Therefore:

- do not include them in primary human MAE;
- do not call them a memorisation test;
- do not claim they prove generalisation or contamination.

Label them:

> **parametric stress test**

---

# 24. Preliminary pilot status

Earlier project work contains six pilot JSON runs and locally reported pilot numbers.

Those raw JSON files are not part of the currently audited source set used to create this plan.

Therefore no pilot MAE, slope, repeat SD, or off-grid ratio is accepted as verified in this document.

## Pilot audit gate

Before pilot numbers are used in the report:

1. place all six raw JSON files under `runs/pilot/`;
2. verify hashes and do not edit them;
3. regenerate every pilot number from code;
4. check the prompt, model ID, conditions, and timing units;
5. generate `results/pilot_audit.csv`.

Only values in that generated file can be quoted later.

This removes dependence on remembered pilot numbers.

---

# 25. TouchML mobile extension

TouchML is optional.

The official TouchML project page states that its database contains:

\[
4\text{ target types}
\times400\text{ target locations}
\times2\text{ hand postures}
\times24\text{ participants}
\times2\text{ sessions}
=153{,}600\text{ touches}
\]

and that TouchML comes with a database for training/applying models [7].

The official project page exposes a **Get TouchML** resource [7].

TouchML models spatial touch-targeting error. It is not a replacement for the PDD/MacKenzie time datasets.

## TouchML gate

Before using it:

- download/unzip the official package;
- document file names and licence/readme;
- confirm the actual schema;
- confirm that the variables needed for the proposed analysis are present.

If the required target-size/posture metadata is not available in a usable form, drop the extension.

No main RQ depends on TouchML.

---

# 26. Optional touch models

FFitts was proposed for finger-touch pointing and was evaluated in 1D target acquisition, 2D target acquisition, and touchscreen keyboard typing. The authors report \(R^2\ge .91\) and improved fit over conventional Fitts variants in those experiments [11].

Bi and Zhai's Dual Gaussian model predicts finger-touch success rate from target size. Their reported prediction differences were under 5% for 4.8 mm and 7.2 mm targets and under 10% for 2.4 mm targets [12].

These models are optional extensions only.

Do not combine them with TouchML unless the available TouchML fields support the required variables.

---

# 27. Prototype

## 27.1 FittsBench Explorer

Build a small web interface that reads cached generated results.

Show:

- dataset;
- condition;
- physical geometry;
- human condition mean;
- full-data Shannon Fitts prediction;
- selected LLM prediction;
- absolute error;
- calibration mode;
- time vs Shannon-ID plot.

## 27.2 Calibration view

Switch between:

- zero-shot;
- 1 anchor;
- 3 anchors;
- 5 anchors.

Display the LLM and same-anchor Fitts baseline together.

## 27.3 Representation view

For PDD RQ3, switch between:

- structured condition;
- natural language;
- rendered interface.

## 27.4 Demo reliability

The graded video/presentation must use cached results.

It must not require a live API call.

---

# 28. What the project will not claim

Do not claim:

- an LLM is a literal human motor simulator;
- the LLM has human biomechanics or sensorimotor feedback;
- PDD hardware 1,000 Hz is the processed-data sampling rate;
- PDD processed indices are 1 ms apart;
- PDD `N1-N0` is pure movement time;
- `ndelta-N0` is a physiological reaction time;
- MacKenzie's `53 + 148 ID` equation is a Shannon-ID regression;
- raw slopes from different ID formulations are directly comparable;
- PDD and MacKenzie timing variables have identical event boundaries;
- 7,732 PDD trajectories are 7,732 independent task conditions;
- an equal-ID match proves the LLM internally uses Fitts' law;
- off-grid performance proves memorisation or generalisation;
- TouchML is a movement-time dataset;
- Wobbrock model output is human ground truth;
- an unavailable Henze dataset is part of the project;
- LLMs can replace usability studies;
- one fixed anchor split represents all possible anchor splits.

---

# 29. Reproducibility rules

1. Raw source data is never manually changed.
2. Raw LLM outputs are immutable.
3. Every result table is generated by code.
4. Every figure is generated by code.
5. Both Fitts ID formulas are implemented and named separately.
6. No code path silently substitutes one ID formula for the other.
7. PDD physical and pixel geometry are both retained.
8. PDD prompt geometry is in physical units.
9. PDD processed time base is 500 Hz / 2 ms per index.
10. Timestamp-based PDD loading checks `dt`.
11. Pickle-only PDD loading records inherited time-base provenance.
12. PDD click-to-click and threshold-onset-to-click outcomes are kept separate.
13. MacKenzie and PDD results are reported separately before any cross-dataset discussion.
14. Anchor splits are frozen before LLM runs.
15. Bootstrap seed is fixed and recorded.
16. Exact model IDs and prompts are stored.
17. Parse failures are logged.
18. Pilot values cannot enter the report until the pilot audit gate passes.
19. Locally generated PDD regression values cannot enter the report until the corrected loader audit passes.
20. `make all` is the final reproducibility entry point.

---

# 30. Mandatory validation gates

## Gate A: MacKenzie formula audit

Must reproduce:

### Original Fitts

\[
53.725 + 147.850ID_F,\quad r\approx0.992111
\]

from rounded table values.

### Shannon

\[
81.365 + 172.836ID_S,\quad r\approx0.995051
\]

from the same rounded table values.

If either fails, stop.

## Gate B: PDD source-data audit

Must verify:

- expected 12 participants where represented by the chosen data artifact;
- eight \((D,W)\) conditions;
- nominal IDs 2, 4, 6, 8;
- correct physical condition mapping;
- correct 500 Hz processed time base;
- valid index ordering;
- exact inclusion/filtering rule.

Do not require a hard-coded PDD regression value.

## Gate C: PDD time audit

If timestamps are available:

- measured mean `dt` must fall within the pre-registered 1% tolerance around 0.002 s.

If timestamps are not available:

- record that the conversion uses the source paper's processed 500 Hz rate.

## Gate D: Split audit

Before API calls:

- write exact anchor IDs to `anchors_seed518.json`;
- verify nesting;
- verify PDD 3-anchor split has three distinct IDs;
- verify PDD 5-anchor split covers all four IDs.

## Gate E: Run audit

For a small dry run:

- three separate calls saved;
- exact model ID saved;
- exact prompt saved;
- parser result saved;
- cache replay requires no API call.

## Gate F: Pilot audit

Do not quote pilot numbers until raw pilot files regenerate them.

## Gate G: Report audit

Every numeric result in the report must trace to:

```text
source data -> loader output -> run/result file -> table/figure
```

---

# 31. Milestones

The dates below are **internal project targets**, except the course deadlines explicitly sourced in Section 3.

## M1: Source data and baseline formulas

**Internal target: September 13**

Deliver:

- MacKenzie table;
- original-Fitts and Shannon functions;
- exact validation tests.

Acceptance:

- Gate A passes.

## M2: PDD loader

**Internal target: September 20**

Deliver:

- PDD condition mapping;
- physical units;
- 500 Hz conversion;
- primary and secondary time variables;
- aggregation code;
- anchor split file.

Acceptance:

- Gates B, C, and D pass.

## M3: LLM harness

**Internal target: September 27**

Deliver:

- two text prompt templates;
- provider adapters;
- 3-repeat runner;
- cache;
- immutable run files.

Acceptance:

- Gate E passes.

## M4: Metrics and pilot audit

**Internal target: October 4**

Deliver:

- MAE/RMSE;
- repeat variability;
- bootstrap interval;
- Spearman;
- implied Shannon Fitts fit;
- equal-ID diagnostic;
- pilot audit code.

Acceptance:

- pilot is either verified from raw files or explicitly remains excluded.

## M5: Core RQ1/RQ2 runs

**Internal target: October 18**

Deliver:

- MacKenzie core runs;
- PDD core runs;
- same-anchor baselines;
- split-sensitivity baseline analysis.

Acceptance:

- all main configurations complete;
- no hard-coded result values.

## M6: RQ3 and explorer

**Internal target: November 1**

Deliver:

- maximum 8 rendered PDD conditions;
- one vision model;
- cached explorer.

Acceptance:

- full demo works without live API access.

## M7: Presentation-ready freeze

**Internal target: November 8**

The official course presentation sequence begins November 10 [1].

Freeze:

- main RQs;
- main result tables;
- main figures;
- demo data;
- presentation.

After freeze, only fix errors or improve presentation/report clarity unless a genuine methodological bug is found.

Final course prototype/report deadline: **December 9, 2026** [1].

---

# 32. Planned result tables

## Table 1: Dataset validation

MacKenzie rows can contain verified numeric fits.

PDD rows must be populated only after the corrected loader runs.

Columns:

- dataset;
- dependent variable;
- ID formulation;
- number of condition cells;
- aggregation rule;
- fitted \(a\);
- fitted \(b\);
- correlation;
- provenance.

## Table 2: RQ1 zero-shot

- dataset;
- model;
- prompt version;
- primary MAE;
- condition-resampling interval;
- RMSE;
- Spearman;
- repeat MAEs;
- repeat SD;
- implied Shannon \(a,b\).

## Table 3: RQ2 calibration

- dataset;
- method;
- number of anchors;
- held-out conditions;
- MAE;
- condition-resampling interval;
- repeat SD for LLMs.

## Table 4: PDD equal-ID diagnostic

- ID;
- condition pair;
- physical dimensions;
- predictions;
- absolute pair difference.

## Table 5: RQ3 representation

- PDD condition;
- structured prediction/error;
- natural-language prediction/error;
- rendered-interface prediction/error;
- repeat variability.

## Table 6: Secondary MacKenzie error-rate analysis

- condition;
- observed human error;
- Wobbrock prediction;
- LLM prediction;
- absolute errors.

---

# 33. Planned figures

## Figure 1

MacKenzie human MT and Shannon Fitts fit with LLM predictions.

## Figure 2

PDD audited click-to-click condition means and Shannon Fitts fit with LLM predictions.

## Figure 3

Held-out MAE versus number of calibration anchors.

## Figure 4

PDD equal-ID pair diagnostic.

## Figure 5

RQ3 representation comparison.

Optional:

- MacKenzie error-rate figure;
- TouchML figure only if the TouchML gate passes.

---

# 34. Feasibility boundary

## Mandatory

- MacKenzie table;
- PDD;
- both ID formulations implemented correctly;
- Shannon as core formulation;
- 500 Hz PDD timing;
- physical-unit PDD prompts;
- two LLMs;
- three repeated calls;
- RQ1;
- RQ2;
- small PDD-only RQ3;
- same-anchor Fitts baseline;
- equal-ID diagnostic;
- Wobbrock secondary analysis;
- cached explorer;
- reproducible code/report.

## Optional

- TouchML;
- FFitts;
- Dual Gaussian;
- off-grid stress test;
- personal phone/trackpad demonstration;
- local LLM.

## Excluded

- Henze dependency;
- required external participant recruitment;
- proof-of-memorisation claims;
- large model leaderboard;
- large image benchmark;
- any PDD regression number not regenerated by the audited loader.

If an optional item blocks a mandatory item, remove the optional item.

---

# 35. Final project claim

> **FittsBench evaluates whether general-purpose LLMs can act as quantitative predictive user models for aggregate pointing-task performance, compared with real human condition measurements and classical Fitts-law baselines, while controlling for calibration data, repeated model calls, and task representation.**

---

# References

[1] Stony Brook University. **CSE 518: Foundations of Human Computer Interaction, Fall 2026.** Official course page.  
https://www3.cs.stonybrook.edu/~xiaojun/courses/CSE518_Fall_2026.html

[2] I. Scott MacKenzie. **Movement Time Prediction in Human-Computer Interfaces.** Graphics Interface 1992, pp. 140-150.  
DOI: https://doi.org/10.20380/GI1992.17  
https://www.yorku.ca/mack/GI92.html

[3] I. Scott MacKenzie. **Fitts' Law as a Research and Design Tool in Human-Computer Interaction.** Human-Computer Interaction 7, 1992, pp. 91-139.  
DOI: https://doi.org/10.1207/s15327051hci0701_3  
https://www.yorku.ca/mack/hci1992.html

[4] Jörg Müller, Antti Oulasvirta, Roderick Murray-Smith. **Control Theoretic Models of Pointing.** ACM Transactions on Computer-Human Interaction 24(4), Article 27, 2017, 36 pages.  
DOI: https://doi.org/10.1145/3121431  
https://eprints.gla.ac.uk/134311/1/134311.pdf

[5] Florian Fischer, Arthur Fleig, Markus Klar, Jörg Müller. **Optimal Feedback Control for Modeling Human-Computer Interaction.** ACM Transactions on Computer-Human Interaction 29(6), Article 51, 2022.  
DOI: https://doi.org/10.1145/3524122

[6] **OFC4HCI public repository.**  
https://github.com/fl0fischer/OFC4HCI

[7] Daniel Buschek, Florian Alt. **TouchML: A Machine Learning Toolkit for Modelling Spatial Touch Targeting Behaviour.** IUI 2015.  
DOI: https://doi.org/10.1145/2678025.2701381  
https://www.medien.ifi.lmu.de/touchml/

[8] Eduard Kuric, Peter Demcak, Matus Krajcovic. **What Would GPT Click: Practical Effects of Human-AI Behavioral Misalignment and the Cost of Synthetic Participants in User Experience.** arXiv:2605.18302, 2026.  
https://arxiv.org/abs/2605.18302

[9] Preethi Seshadri, Samuel Cahyawijaya, Ayomide Odumakinde, Sameer Singh, Seraphina Goldfarb-Tarrant. **Lost in Simulation: LLM-Simulated Users are Unreliable Proxies for Human Users in Agentic Evaluations.** Proceedings of ACL 2026, pp. 47423-47439.  
DOI: https://doi.org/10.18653/v1/2026.acl-long.2192  
https://aclanthology.org/2026.acl-long.2192/

[10] Jacob O. Wobbrock, Edward Cutrell, Susumu Harada, I. Scott MacKenzie. **An Error Model for Pointing Based on Fitts' Law.** CHI 2008, pp. 1613-1622.  
DOI: https://doi.org/10.1145/1357054.1357306  
https://www.microsoft.com/en-us/research/publication/an-error-model-for-pointing-based-on-fitts-law/

[11] Xiaojun Bi, Yang Li, Shumin Zhai. **FFitts Law: Modeling Finger Touch with Fitts' Law.** CHI 2013, pp. 1363-1372.  
DOI: https://doi.org/10.1145/2470654.2466180

[12] Xiaojun Bi, Shumin Zhai. **Predicting Finger-Touch Accuracy Based on the Dual Gaussian Distribution Model.** UIST 2016, pp. 313-319.  
DOI: https://doi.org/10.1145/2984511.2984546
