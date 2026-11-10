# FittsBench

**Can a general-purpose LLM predict aggregate human pointing-task time for
conditions where real human measurements and classical HCI models both exist?**

FittsBench compares LLM predictions against published human data and against
Fitts-law baselines, separating three things that are usually confounded:
zero-shot prediction, calibration from a handful of measured examples, and
sensitivity to how the same condition is described.

It does not claim an LLM simulates a human motor system.

---

## Quick start

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"

make data      # what is available, and why anything is not
make all       # every gate, table and figure. Offline. No API key. No spend.
make test      # 239 tests, all offline
```

`make all` is the whole reproduction path and needs no credentials. Running the
benchmark against a model is a separate, explicit, paid step (`make llm`,
below).

To browse the results:

```bash
.venv/bin/python -m http.server 8000
# open http://localhost:8000/web/
```

Final course artifacts are generated from the cached results:

- `deliverables/FittsBench_Final_Report.docx`
- `deliverables/FittsBench_Final_Report.pdf`
- `deliverables/FittsBench_Presentation.pptx`
- `deliverables/FittsBench_3_Minute_Demo_Script.md`

The report and presentation builder sources live in `scripts/`.

---

## What each target does

| Target | Reads | Writes | Network |
|---|---|---|---|
| `make data` | `data/` | nothing | no |
| `make splits` | `data/` | `data/splits/anchors_seed518.json` | no |
| `make gates` | `data/`, `runs/` | stdout | no |
| `make offgrid` | published-condition ranges | `data/offgrid.csv`, `experiments/offgrid_v1.json` | no |
| `make touchml` | official TouchML archive | ignored `data/touchml/` files | **yes, download only** |
| `make rq3-images` | `data/pdd_conditions.csv` | `assets/rq3/` | no |
| `make llm` | `data/`, `data/splits/`, provider API | `runs/` | **yes, and it costs money** |
| `make figures` | `data/`, `runs/` | `results/` | no |
| `make all` | `data/`, `runs/` | `results/` | no |
| `make clean` | — | removes `results/` only | no |

`make clean` cannot touch `runs/` or `data/`. Both are raw data.

---

## What is verified, and what those numbers are

`make gates` runs every check and writes `results/gates.json`. These are stop
conditions, not warnings: a failed gate halts the pipeline, because the
alternative is a wrong number reaching the report quietly.

**Gate A — MacKenzie table.** The 16 rows of Table 1 were transcribed from the
published PDF and are re-fitted on every run:

| Formulation | Recomputed | Paper |
|---|---|---|
| original Fitts `log2(2A/W)` | `53.725 + 147.850 ID`, r = 0.992111 | `53 + 148 ID`, r = .992 |
| Shannon `log2(A/W + 1)` | `81.365 + 172.836 ID`, r = 0.995051 | — |

The transcription is independently checked against four summary statistics the
paper prints itself (mean MT 645 ms, SD 243, mean error 3.6%, SD 3.1), and the
paper's printed `ID` column is confirmed to equal `log2(2A/W)` exactly, which is
what establishes that the table uses the original Fitts form.

**Gate B — PDD geometry.** The nominal IDs match `log2(D/W + 1)` to within
0.019 bits, the millimetre and pixel columns imply one display scale to within
0.094%, and that implied scale (0.27699 mm/px) matches the true pixel pitch of
the paper's 24-inch 1920×1080 display (0.276725 mm/px) to **0.097%**.

**Gate B — PDD trials.** With the pickle present: 12 participants, **7,732
trajectories** matching the published figure exactly, all 8 conditions receiving
a mean, `N0 ≤ ndelta ≤ N1` on every trial, and no non-positive intervals.

**Gate C — PDD time base.** The Processed Data is 500 Hz, so one index is 2 ms.
The 1,000 Hz figure in the paper is the *mouse acquisition rate* before
downsampling; using it would halve every reported time. When real timestamps are
present they are measured against 0.002 s within a 1% tolerance. The OFC4HCI
pickle has none, so the run records that the time base was inherited from the
paper rather than measured — and a test checks that the 1 ms reading would fall
outside the plausible range for the easiest condition, so the mistake is
detectable rather than merely documented.

**Gate D — anchor splits.** Nesting (1 ⊂ 3 ⊂ 5) and difficulty coverage are
re-verified on every load.

**Wobbrock identity.** `wobbrock_error` implements Eq. 12 of Wobbrock et al.
(2008) directly from the paper. The paper's own Eq. 13 states that substituting
the Fitts-predicted movement time collapses it to `1 − erf(2.066/√2) ≈ 0.0388`.
The implementation reproduces 0.03883 across four different geometries and
several different fitted coefficients, which is what makes it trustworthy.

---

## Reproducing each result

Every number traces `source data → loader → run file → table`. Each table gets a
`.meta.json` sidecar naming the runs and the git SHA that produced it.

| Result | File | Needs a model run? |
|---|---|---|
| Dataset validation (both ID formulations) | `results/table1_dataset_validation.csv` | no |
| Wobbrock error model vs observed error | `results/table6_error_rate.csv` | no |
| PDD primary/secondary and aggregation sensitivity | `results/table_pdd_sensitivity.csv` | no |
| Split sensitivity of the classical baseline | `results/table_split_sensitivity.csv` | no |
| Time vs Shannon ID, with fit | `results/figure1_<dataset>_time_vs_id.pdf` | no |
| RQ1 zero-shot | `results/table2_rq1_zero_shot.csv` | **yes** |
| RQ2 calibration | `results/table3_rq2_calibration.csv` | **yes** |
| Equal-ID diagnostic | `results/table4_equal_id.csv` | **yes** |
| RQ3 representation sensitivity | `results/table5_rq3_representation.csv` | **yes** |
| Parse failure rate | `results/table7_failures.csv` | **yes** |
| Routing consistency across repeats | `results/table8_routing.csv` | **yes** |
| Off-grid geometry and fit-proxy reference | `results/table_optional_offgrid_reference.csv` | no |
| Off-grid model scores | `results/table_optional_offgrid_scores.csv` | **yes; only after an optional run** |
| TouchML spatial accuracy by posture/target | `results/table_optional_touchml_accuracy.csv` | no; requires the local archive |
| Personal phone/trackpad summary | `results/table_optional_personal_device.csv` | no; requires a completed local session |

Delete `results/` and run `make all` to regenerate everything that does not need
a model run. The outputs are deterministic: the bootstrap uses a fixed seed
(518) and the anchor split is frozen on disk.

---

## Running the benchmark

Earlier protocol records under `runs/` are retained as immutable audit evidence
but are not mixed into protocol-v3 results. Before the first new paid call, freeze
the core model IDs, choosing the vision and error model from that set:

```bash
.venv/bin/python -m pip install -e ".[llm]"
export OPENROUTER_API_KEY=...

# Spend nothing: inspect the current catalogue first.
.venv/bin/python scripts/run_bench.py --list-models claude

.venv/bin/python -m fittsbench.protocol \
    --core-models anthropic/claude-opus-5 openai/gpt-5.6-sol \
      qwen/qwen3.8-max-0902 google/gemini-3.1-pro-preview \
    --vision-model openai/gpt-5.6-sol \
    --error-model openai/gpt-5.6-sol
```

The manifest freezes every model ID and the SHA-256 of all 21 prompts. Once it
exists, a prompt edit or different model fails before a paid call.

```bash
# Core RQ1/RQ2: 192 calls.
.venv/bin/python scripts/run_bench.py --datasets mackenzie pdd \
    --models anthropic/claude-opus-5 openai/gpt-5.6-sol \
      qwen/qwen3.8-max-0902 google/gemini-3.1-pro-preview --workers 4

# Secondary MacKenzie error analysis: 6 calls.
.venv/bin/python scripts/run_bench.py --datasets mackenzie \
    --models openai/gpt-5.6-sol --tasks error --anchors 0 --workers 2

# RQ3: 3 representations x 3 repeats = 9 calls.
.venv/bin/python scripts/run_bench.py --rq3 --datasets pdd \
    --models openai/gpt-5.6-sol --workers 1

# If a provider cell failed, append a new attempt without touching raw files.
# Repeat the corresponding command with --retry-failed.

make all
```

The optional off-grid OpenRouter matrix can be inspected without making a call:

```bash
# Use any model already frozen in experiments/protocol_v3.json.
.venv/bin/python scripts/run_bench.py --offgrid --datasets mackenzie pdd \
    --models openai/gpt-5.6-sol --repeats 1 --dry-run

# Removing --dry-run uses OpenRouter and appends immutable records under runs/.
```

**Model routing.** A string containing `/` is an OpenRouter slug and goes
through the OpenAI SDK with a base-URL override. `claude*` goes to Anthropic
directly; anything else goes to OpenAI. Each run records the requested and
served model.

Slugs are never guessed. `--models` has no default, and requested slugs are
checked against OpenRouter's live catalogue before the first paid call, so a
typo costs nothing instead of failing halfway through a matrix.

**Parallelism.** `--workers N` runs cells concurrently. The cells are
independent and each writes its own file, so there is no shared state; the
returned records are identical to a sequential run, and a test asserts that.
The library default is 1 so that importing `execute` stays sequential unless
concurrency is asked for.

**A routing caveat that affects your numbers.** OpenRouter can serve one slug
from different upstream providers between calls, with different hardware and
quantisations. Unpinned, the spread across the three repeats would mix model
stochasticity with routing differences, and `repeat_sd` would not mean what it
says. Two things guard this:

- Every run records the model that actually served it, the upstream provider
  where OpenRouter reports one, and the full response envelope including cost.
- `results/table8_routing.csv` reports, per configuration, whether the repeats
  were served consistently. `make figures` prints a warning if any were not.

Use `--pin-provider anthropic` (repeatable) to restrict routing and disable
fallbacks, which makes repeats directly comparable at the cost of failing when
that upstream is unavailable.

`--dry-run` prints every cell and its run id without calling anyone. Missing
credentials are detected before the first request. Records in `runs/` are
append-only: re-running skips existing cells, and `--retry-failed` writes a new
attempt id for unfinished cells. There is no overwrite path.

**On sampling.** Current frontier models reject `temperature` (Claude Opus 5,
Sonnet 5 and Fable 5 return HTTP 400 for it), so there is no temperature-0
determinism to lean on and this project sends no sampling parameter at all.
Repeated calls can therefore differ. That is why the protocol makes three
independent calls per configuration and reports the spread across them
(`repeat_maes`, `repeat_sd`) rather than a single number.

Every OpenRouter model receives `reasoning.effort=low`. Default reasoning could
consume the entire 8,192-token completion allowance before the required JSON;
the uniform low setting leaves room for the answer and is recorded in every run.

---

## Datasets

**MacKenzie 1992 Table 1** is committed (16 conditions, in the repository).

**The Pointing Dynamics Dataset** needs one downloaded file. The Processed Data
link in the OFC4HCI README is dead (checked 2026-09-06: 301 to a 404), but the
OFC4HCI repository itself ships the index pickle, which is the fallback plan
section 12.2 anticipates:

```bash
mkdir -p data/pdd
cp /path/to/OFC4HCI/PD-Dataset.pickle data/pdd/PD-Dataset.pickle
make all
```

It is gitignored, so a fresh clone has MacKenzie only and says so. With it
present, Gate B verifies 12 participants, 7,732 trajectories, all 8 conditions
receiving a mean, and an exact match between the pickle's pixel geometry and the
committed condition table.

The pickle carries indices and no timestamps, so the 2 ms per index is inherited
from the paper's 500 Hz preprocessing and every run records that it was
inherited rather than measured. The regenerated fits
(`83.3 + 195.4 ID` click-to-click, r = 0.9956) confirm that reading: the earlier
`41 + 98 ID` corresponds to 1 ms per index — the 1,000 Hz hardware rate — and
doubles to almost exactly the regenerated value. No PDD regression is stored as
a constant, and a test enforces that.

**TouchML** is an optional spatial-accuracy dataset, not a movement-time
dataset. `make touchml` downloads and checksum-verifies the official archive;
the optional gate verifies 153,600 taps, 384 trials, and 24 participants. The
raw database remains local and ignored because the archive contains no explicit
licence file. When present, `make all` emits an accuracy table and figure.

**Personal device demonstration.** Open `web/tapping.html` on a phone or
trackpad, calibrate physical scale with a credit card, and export the completed
JSON for the root hci-proj collected-session pipeline. The revised page emits
schema 2; this older core importer explicitly rejects it to prevent mixing
protocols. See the root `web/README.md` for deployment and pilot instructions.
Six fixed conditions and 15 measured selections per
condition produce a 90-selection session. The page is local-only and uploads
nothing; the export is included in `make all` only after a real session exists.

---

## A finding about the Wobbrock transfer analysis

`table6_error_rate.csv` reports a near-zero correlation between predicted and
observed error rate, where Wobbrock et al. report R² = .959 on their own data.
This is **not** an implementation error, and the table includes an
`mt_residual_ms` column so the reason is visible.

Wobbrock's model predicts error from how far the actual movement time departs
from a reference Fitts law. Here the reference law is fitted to the very
movement times then fed back in as `MT_e`, so the residuals are mean-zero by
construction (sd 24 ms) and predictions are pinned near the canonical 4%:
`corr(prediction, residual) = −0.969`. Meanwhile the observed error is driven by
target *width* (r = −0.72; 8.55% at W=1 versus 0.97% at W=8) and is uncorrelated
with the residual (r = −0.021).

Wobbrock et al. obtained a strong fit because their experiment *manipulated*
movement time independently of the reference law. MacKenzie's table has one
aggregate time per condition, recorded at whatever speed-accuracy operating
point the participants chose, so it contains no such independent variation.
Their own paper notes that W affects error more than A does — "a departure from
Fitts' law" — which is exactly the width dependence measured here.

The analysis is retained as a labelled negative transfer result. The Wobbrock
prediction is never treated as human ground truth; the observed error column is.

---

## Layout

```
data/          raw inputs, never edited by hand; see data/README.md for provenance
data/offgrid.csv  frozen 24-condition parametric stress geometry
data/splits/   frozen anchor sets, seed 518
runs/          one JSON per model call, append-only, never hand-edited
results/       generated tables, figures, gate report; the only thing `clean` removes
web/           cached-results explorer and local tapping collector, no live API
assets/rq3/    deterministic rendered PDD inputs with physical scale bars
fittsbench/
  models.py      core models plus optional FFitts and Dual Gaussian equations
  fit.py         least squares, LOO-CV
  metrics.py     MAE, RMSE, Spearman, bootstrap, repeat spread, equal-ID delta
  conditions.py  participant-weighted aggregation (plan section 14)
  splits.py      pre-registered anchors, nesting enforced
  baselines.py   full fit, same-anchor fit, interpolation, split sensitivity
  loaders/       one module per dataset
  prompts.py     two frozen prompt versions
  protocol.py    immutable model selection and prompt-hash manifest
  rendering.py   fixed-scale PDD image generation for RQ3
  offgrid.py     deterministic stress conditions and optional run specs
  touchml.py     local SQLite schema gate and spatial summary
  llm.py         provider adapters; the only module that touches a provider
  bench.py       matrix expansion and execution; writes runs/ only
  analysis.py    runs/ + data/ to results/; never imports llm.py
  gates.py       the validation gates
```

The import direction is one-way and enforced by `tests/test_architecture.py`:
`analysis.py` cannot reach `llm.py`, which is what makes the offline guarantee
structural rather than a habit.

---

## Limitations

- MacKenzie and PDD use different devices and timing boundaries, so their raw
  millisecond values are reported separately rather than pooled.
- MacKenzie's geometry is in experimental units with no recoverable physical
  size, so those conditions are shown to models in pixels and models requiring
  millimetres do not apply to them.
- The bootstrap resamples **conditions** (n = 16), not participants. It
  describes how much the reported mean depends on which conditions are in the
  table. It is not a confidence interval for a population of users.
- One pre-registered anchor split does not establish that a result holds for
  every split. `table_split_sensitivity.csv` places the chosen split within the
  distribution of all admissible splits, for the classical baseline only.
- Repeated model calls are not independent human observations.
- The off-grid reference uses a dataset-specific Shannon fit as a proxy. It has
  no human ground truth and cannot support memorisation or generalisation claims.
- FFitts and Dual Gaussian are implemented and tested, but this repository has
  no licensed, physically calibrated touch-time dataset on which both can be
  scored fairly. TouchML supplies spatial offsets only.
- Personal-device results remain absent until someone completes and exports a
  real session; the repository does not fabricate taps.

---

## References

1. MacKenzie, I. S. (1992). Movement time prediction in human-computer
   interfaces. *Graphics Interface '92*, 140-150. DOI 10.20380/GI1992.17
2. Müller, J., Oulasvirta, A., Murray-Smith, R. (2017). Control theoretic models
   of pointing. *ACM TOCHI* 24(4), Article 27. DOI 10.1145/3121431
3. Fischer, F., Fleig, A., Klar, M., Müller, J. (2022). Optimal feedback control
   for modeling human-computer interaction. *ACM TOCHI* 29(6). DOI 10.1145/3524122
4. OFC4HCI repository. https://github.com/fl0fischer/OFC4HCI
5. Wobbrock, J. O., Cutrell, E., Harada, S., MacKenzie, I. S. (2008). An error
   model for pointing based on Fitts' law. *CHI '08*, 1613-1622. DOI 10.1145/1357054.1357306
6. Fitts, P. M. (1954). The information capacity of the human motor system in
   controlling the amplitude of movement. *J. Exp. Psychol.* 47(6), 381-391.
7. Bi, X., Li, Y., Zhai, S. (2013). FFitts Law: Modeling Finger Touch with
   Fitts' Law. *CHI '13*, 1363-1372. DOI 10.1145/2470654.2466180
8. Bi, X., Zhai, S. (2016). Predicting Finger-Touch Accuracy Based on the Dual
   Gaussian Distribution Model. *UIST '16*, 313-319. DOI 10.1145/2984511.2984546
9. Buschek, D., Alt, F. (2015). TouchML: A Machine Learning Toolkit for
   Modelling Spatial Touch Targeting Behaviour. *IUI '15*, 110-114.
   DOI 10.1145/2678025.2701381
