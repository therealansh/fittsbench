<div align="center">

# 🎯 FittsBench

### Can a language model predict how fast a human points?

**A reproducible benchmark of six LLMs against Fitts' law on stylus, mouse, phone and trackpad data.**

![Python](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)
![Node](https://img.shields.io/badge/node-18%2B-339933?logo=node.js&logoColor=white)
![Offline](https://img.shields.io/badge/reproduction-offline%2C%20no%20paid%20calls-2ea44f)
![Cells](https://img.shields.io/badge/model%20cells-915-blueviolet)
![Tests](https://img.shields.io/badge/tests-251%20core%20%2B%2025%20collector-informational)
![Status](https://img.shields.io/badge/data%20frozen-7%20Nov%202026-lightgrey)

[**📄 Read the paper**](deliverables/latex-report/FittsBench_Project_Report-Ansh.pdf) ·
[**LaTeX source**](deliverables/FittsBench_LaTeX_Source.zip) ·
[**▶️ Reproduce**](#%EF%B8%8F-reproduce-in-four-commands) ·
[**📊 Results**](#-results-at-a-glance) ·
[**🔍 Explorer**](#-explore-the-results) ·
[**🧪 Collector**](web/README.md) ·
[**📜 Protocol**](study/protocol.md)

*Ansh Tyagi · Stony Brook University*

</div>

---

## 💡 The idea in 30 seconds

LLMs answer "how long will this take a user?" in seconds and with confidence. A
neat number can still be off by hundreds of milliseconds. HCI has had a
two-number model for pointing since 1954:

$$
T = a + b \cdot \log_2\!\left(1 + \frac{A}{W}\right)
$$

*Pointing time **T** grows with distance **A** and falls as target width **W** grows.*

FittsBench puts the two side by side under the **same hints** and the **same unseen test**:

| 🐢 Human studies are slow | ⚡ LLMs answer instantly | 📐 Fitts' law already works |
|:---:|:---:|:---:|
| A good early estimate saves a whole study round. | A confident number can still miss the real scale. | Two fitted numbers, used in HCI since 1954. |

> **Headline:** close, but **Fitts' law still wins.** With 3 or 5 measured
> anchors, an LLM beats a Fitts line fitted on the same anchors in only
> **10 of 48** published-data comparisons.

---

## 🔢 By the numbers

<div align="center">

| **6** | **4** | **1,530** | **7,732** | **915** | **5,568** |
|:---:|:---:|:---:|:---:|:---:|:---:|
| language models | input devices | taps I collected | mouse trajectories | scored model responses | audited predictions |

</div>

---

## 🧭 How the benchmark works

```mermaid
flowchart LR
    H["🧍 Human data<br/>stylus · mouse · phone · trackpad"] --> K{"k anchors<br/>reveal 0 / 1 / 3 / 5<br/>measured conditions"}
    K --> L["🤖 6 LLMs<br/>Opus · GPT · Gemini<br/>DeepSeek · Kimi · GLM"]
    K --> F["📐 Fitts' law<br/>fitted on the very<br/>same anchors"]
    L --> S["🎯 Score on unseen conditions<br/>MAE (ms) per call,<br/>3 repeats × 2 prompts"]
    F --> S
```

- **Fair fight.** Anchors and scored conditions never overlap. Every model gets
  the same anchors from a frozen split (seed `518`).
- **Repeated.** Each configuration is called **three times** with **two**
  equivalent prompts. MAE is computed per call, then averaged.
- **Traceable.** Every prediction links back to its raw prompt, response,
  provider and source truth.

### Research questions

| | Question | Short answer |
|---|---|---|
| **RQ1** | How accurate are models with **no** measured examples? | **67.5 ms** at best (Opus, stylus); up to **311 ms** on mouse. |
| **RQ2** | Do 1, 3 or 5 measured anchors close the gap with a same-anchor Fitts baseline? | They help, but LLMs beat Fitts in only **10 / 48** cases. Closest: **20.7 vs 19.1 ms**. |
| **RQ3** | Does the *form* of the input matter? | Yes: a rendered interface has **3.2×** the error of structured JSON (354 vs 112 ms). |

---

## 📊 Results at a glance

![Calibration curves: MAE vs number of measured anchors for six LLMs and the Fitts baseline on four datasets](deliverables/latex-report/figures/calibration.png)

<sub>MAE (ms) vs number of measured anchor conditions. The dashed black line is
same-anchor Fitts, defined only at k = 3 and 5. Lower is better.</sub>

### Published data: stylus (MacKenzie) and mouse (PDD)

| Model | Stylus k0 | Stylus k3 | Stylus k5 | Mouse k0 | Mouse k3 | Mouse k5 |
|---|---:|---:|---:|---:|---:|---:|
| Claude Opus 5.5 | **67.5** | 45.4 | **21.8** | **83.7** | 58.3 | **49.8** |
| DeepSeek V4.1 Flash 1017 | 140.2 | 104.2 | 107.8 | 311.3 | 127.0 | 114.0 |
| Gemini 4 Argon | 73.9 | 41.7 | 48.6 | 195.4 | 42.2 | 50.0 |
| Kimi K3.1 Pro | 182.3 | 117.7 | 45.0 | 234.4 | 95.3 | 100.9 |
| GPT-6.1 Sol | 123.0 | 20.7 | 22.5 | 216.7 | **41.7** | 57.3 |
| GLM 5.3 Flash | 142.4 | 70.9 | 70.6 | 217.0 | 76.2 | 54.9 |
| 📐 **Same-anchor Fitts** | — | **19.1** | 22.5 | — | **41.7** | 50.6 |

### Collected data: phone and trackpad

| Model | Phone k0 | Phone k3 | Phone k5 | Track k0 | Track k3 | Track k5 |
|---|---:|---:|---:|---:|---:|---:|
| Claude Opus 5.5 | 84.4 | 60.4 | 70.9 | **90.6** | 46.4 | 45.3 |
| DeepSeek V4.1 Flash 1017 | 121.7 | 51.2 | **49.5** | 160.1 | 117.3 | **15.2** |
| Gemini 4 Argon | 79.7 | **43.8** | 56.4 | 131.7 | 57.2 | 24.2 |
| Kimi K3.1 Pro | 83.1 | 90.1 | **49.5** | 290.8 | 108.2 | 52.7 |
| GPT-6.1 Sol | **67.2** | 56.2 | 145.7 | 91.3 | **38.1** | 58.2 |
| GLM 5.3 Flash | 127.7 | 61.9 | 64.1 | 211.2 | 41.6 | 45.5 |
| 📐 **Same-anchor Fitts** | — | 56.8 | 56.4 | — | **38.1** | 46.6 |

<sub>MAE in milliseconds, averaged over 2 prompts × 3 calls. Bold = lowest in
column. k = 5 on collected data scores a single remaining condition, so read
those columns with care.</sub>

### What it means

- 🏁 **No single winner.** The best zero-shot model changes with device: GPT on
  phone (67.2 ms), Opus on trackpad (90.6 ms), Opus on stylus and mouse.
- 🧷 **Anchors help, but not monotonically.** One anchor *worsens* phone MAE for
  every model. Five anchors do not always beat three.
- 📐 **Fitts is a tough baseline.** Two coefficients stay competitive with
  frontier models given the same information.
- 🖼️ **Representation matters (RQ3, GPT-6.1 Sol on PDD):** structured data
  **111.8 ms** → natural language **128.9 ms** → rendered interface **354.1 ms**.
- ❌ **Error rates (MacKenzie, GPT only):** 0.86–0.95 pp vs 3.04 pp for a
  Wobbrock transfer baseline. This comes with a structural caveat; see §5 of the paper.

### Exploratory touch models (phone, leave-one-participant-out)

![Held-out phone timing error per participant, and out-of-fold success rate vs target width](results/final-audit-2026-11-07/phone_comparisons.png)

| Timing model | Held-out MAE (ms) | | Accuracy model | Brier ↓ |
|---|---:|---|---|---:|
| Finger-Fitts-W-c | 258.41 | | Constant Gaussian | 0.4972 |
| Shannon Fitts | 258.41 | | Dual Gaussian | 0.4973 |
| Training condition mean | 262.27 | | **Training width rate** | **0.1550** |

Finger-Fitts picks `c = 0` in all eight folds, so it reduces exactly to Fitts.
A simple empirical success rate beats both Gaussian accuracy models. Predicting
a *new person* is much harder than predicting a pooled mean.

---

## 🗂️ The data

| Source | Conditions | Observation base | Outcome |
|---|---:|---|---|
| ✏️ MacKenzie stylus | 16 | Published Table 1 means | Movement time, error rate |
| 🖱️ PDD mouse | 8 | 12 participants · 7,732 trajectories | Click-to-click interval |
| 📱 Collected phone | 6 | 8 participant codes · 720 taps | Pointing interval, hit |
| 💻 Collected trackpad | 6 | 9 participant codes · 810 taps | Pointing interval, hit |
| 👆 TouchML *(optional)* | 4 types × 2 postures | 24 participants · 153,600 taps | Touch location, spatial accuracy |

The collected sessions use amplitudes **32 / 48 mm** × widths **4 / 8 / 12 mm**,
15 attempts each, physically calibrated with a credit card. I built the
browser collector in [`web/`](web/README.md) for this study.

---

## 🔍 Explore the results

[**Open the live explorer →**](https://therealansh.com/projects/fittsbench/)

The interactive explorer in [`benchmark/web/index.html`](benchmark/web/index.html) plots each
measured human condition mean, the saved LLM predictions (mean and range of the three calls)
and both Fitts lines: the same-anchor predictive baseline (3 or 5 anchors only) and the
full-data reference fit. Use it to switch between datasets, models, anchor counts, prompts and
representations. It reads the final campaign's tables in place from
`experiments/glm-recheck-2026-11-07/results/`, works offline and makes no model calls.

Serve the **repository root** with any static server. Opening the file directly
(`file://`) does not work, because browsers block local `fetch` requests:

```sh
python3 -m http.server 8000
```

Then open <http://localhost:8000/benchmark/web/>.

Measured timing, error rate and off-grid fit proxies are separate modes. Only held-out
conditions are scored. Anchors are drawn as open rings and are never scored. The controls
only offer combinations that exist in the results.

### Automatic website publishing

Push explorer changes to `main` in this repository. The
[Publish explorer workflow](.github/workflows/publish-explorer.yml) tests the
source and deployment copy, then updates only `projects/fittsbench/` on the
`master` branch of `therealansh/therealansh.github.io`. GitHub Pages publishes
that commit at the live URL above. Changes to `benchmark/web/`, campaign results
CSVs, the builder or the workflow trigger it; documentation-only changes do not.
You can also run it manually from the Actions tab.

The website copy is generated; edit the explorer here, not in the website repo.
The `WEBSITE_DEPLOY_KEY` Actions secret is a deploy key with write access only
to the website repository. No personal access token is needed. Failed tests
leave the current website unchanged. Deployment takes a few minutes.

For a local deployment preview, run `python3 scripts/build_explorer.py build/explorer`
(the output directory must be new), then serve `build/` with a static server.

---

## ▶️ Reproduce in four commands

The default reproduction uses **saved model responses**. It runs **offline**,
makes **no paid calls**, rebuilds the analysis in a fresh directory and checks
every numerical table against the archived results.

Use **Python 3.14** (pinned, validated environment) and **Node.js 18+** (collector
tests). Run from this repository's root:

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
make verify      # SHA-256 inventory check
make test        # core + collector test suites
make reproduce   # full offline rebuild into build/reproduction/
```

Installing dependencies needs internet access; the analysis does not. Both
historical Python packages use the name `fittsbench`. The commands select the
correct source directory in separate processes, so **do not** install both as
editable packages into one environment.

<details>
<summary><b>What <code>make reproduce</code> does</b></summary>

It writes only to `build/reproduction/`, leaving archived inputs, runs and results untouched:

1. Verifies the release's SHA-256 inventory.
2. Rebuilds the 17-session collected-data analysis (1,530 recorded attempts).
3. Rescores the final 915 saved model-call cells and regenerates their tables and figures.
4. Recomputes the final audit and exploratory phone comparisons.
5. Regenerates the analysis tables and figures. Checks Table 5 on fixed test
   conditions, the phone refit and all 72 paired intervals in Section 5.
   The intervals are written to `deliverables/latex-report/tables/paired_intervals.csv`
   inside the reproduction directory. The manuscript itself is edited separately.
6. Compares 23 CSV tables with the archived values (absolute tolerance 1e-8,
   relative tolerance 1e-10) and writes `reproduction-check.json`.

Network connections are disabled inside the analysis workers. The command
refuses to overwrite an existing output directory. To repeat it:

```sh
.venv/bin/python scripts/reproduce.py --output build/reproduction-second
```

The recorded models, routes and prompts are historical observations, not a claim
that those endpoints remain available. Fresh model calls are stochastic and
cannot be expected to recreate these response bytes.

</details>

<details>
<summary><b>Optional: TouchML reproduction</b></summary>

The source archive has no explicit redistribution license, so its raw ZIP and
SQLite database are not included. All original local data remains in the
separate private backup. To fetch the exact archive from its official source:

```sh
make touchml
.venv/bin/python scripts/reproduce.py --output build/reproduction-with-touchml
```

The fetcher checks the archived SHA-256 before extraction, then validates 153,600
taps, 384 trials and 24 participants. Reproduction then checks the 24th CSV table
and reports the TouchML audit as verified. The published numerical summary is
included even when the raw database is absent. The download URL has not been
revalidated as part of packaging.

</details>

<details>
<summary><b>Rebuild the paper and run the collector</b></summary>

Read `deliverables/latex-report/FittsBench_Project_Report-Ansh.pdf`. After reproducing,
compile the regenerated source from `build/reproduction/deliverables/latex-report/`:

```sh
tectonic FittsBench_Project_Report.tex
```

First use may download TeX packages. PDF bytes need not be identical because
document metadata can vary.

Serve the collector locally:

```sh
.venv/bin/python -m http.server 8000 --directory web/public
```

Follow [`web/README.md`](web/README.md) for physical calibration and device pilot
procedures. This packaging task did not repeat a hardware study.

</details>

---

## ✅ Audit trail

| Check | Verified result |
|---|---|
| 🔒 Frozen provenance | 4,575 manifest hash entries match their source files |
| 🧩 Completed matrix | 915 unique successful cells; 305 complete three-repeat configurations |
| 🔗 Prediction integrity | 5,568 condition predictions linked to raw records and source truth |
| 🧮 Numerical checks | 372 primary-score rows, 144 same-anchor fits and 56 representation/error scores recomputed |
| 📊 Collected aggregation | All 24 device × condition × variant means recomputed |
| 👆 Optional source check | TouchML table reproduced from the 153,600-tap database |
| 🧪 Test suite | 251 core tests; 25 collector tests and 9 subtests |

<sub>The main matrix is 6 datasets × 6 models × 4 anchor levels × 2 prompts × 3
repeats = 864 cells. Off-grid (36), representation (9) and error-rate (6) cells
bring the total to 915. The cumulative spend ledger, including all earlier and
failed trials, is about $3.58.</sub>

---

## 📁 What is included

| Location | Contents |
|---|---|
| `study/protocol.md` | Audited research plan; later amendments are in campaign records |
| `study/collected-pipeline.md` | Collected-session schema, timing rules, weighting and audit rules |
| `heldout-*.json`, `data/heldout/` | Six legacy and eleven v2 session exports, with name-like labels pseudonymized |
| `data/comparisons/` | Including/excluding sensitivity archives |
| `benchmark/data/` | MacKenzie table, PDD geometry and 7,732 trial indices, frozen splits and off-grid geometry |
| `benchmark/fittsbench/`, `benchmark/tests/` | Classical models, benchmark analysis, provider adapters and tests |
| `fittsbench/`, `tests/` | Collected-session pipeline and tests |
| `web/` | Browser collector, deployment configuration and 13 behavior checks |
| `benchmark/web/` | Results explorer for the final campaign, and its data-loading checks |
| `experiments/` | All seven November campaign folders, frozen inputs, requests, run records and saved results |
| `benchmark/runs/`, `benchmark/experiments/` | Earlier protocol runs and frozen specifications |
| `results/final-audit-2026-11-07/` | Archived final audit and phone comparisons |
| `deliverables/latex-report/` | Final paper PDF, LaTeX source, figures and tables |
| `study/history/` | Earlier plans and design documents, retained as history |
| `study/export-provenance.json`, `SHA256SUMS` | Original source digests, export transformations and release integrity |

> [!IMPORTANT]
> The canonical results are in `experiments/glm-recheck-2026-11-07/results/`.
> Earlier campaigns contain incomplete runs, failures and superseded records.
> They are kept as evidence and must **not** be pooled as independent repeats.
> The final campaign's `superseded_run_ids` controls scoring.

---

## ⚠️ Data and interpretation

The collected sample mixes legacy, pilot and study sessions. The final campaign
pools within device with equal participant weighting. The separate
collected-data pipeline keeps version, purpose and posture groups distinct.
There are **17 sessions, not necessarily 17 independent people**: the two pilot
device sessions belong to one person. Phone and trackpad results stay separate.

- All 90 measured attempts per session, **including misses**, stay in the
  primary analysis. Practice is separate.
- The exclusion sensitivity removes trackpad session **P-1GJN7I** only (42.2%
  miss rate). Removing it raises the mean trackpad interval by 24.84 ms and
  lowers the miss rate from 6.05% to 1.53%. Both variants are reported.
- With five anchors, the collected design has just **one** held-out condition.
- PDD timing uses 2 ms per processed sample, inherited from the source paper.
- Off-grid results use fitted proxies, not measured human ground truth.
- The phone Finger-Fitts and Dual Gaussian comparisons are exploratory.
- The benchmark predicts **condition means**. It does not create validated
  synthetic participants or rule out memorization of published datasets.

**Bottom line:** the results support calibrated LLM estimates as **screening
aids**. They do not replace measured human data or classical baselines.

See [dataset provenance](benchmark/data/README.md) and
[release notes](study/RELEASE.md) for source and publication limitations.

---

## 📚 Key references

1. MacKenzie, I. S. 1992. Movement time prediction in human-computer interfaces. *Graphics Interface.* [doi](https://doi.org/10.20380/GI1992.17)
2. Müller, J., Oulasvirta, A., Murray-Smith, R. 2017. Control theoretic models of pointing. *ACM TOCHI* 24(4). [doi](https://doi.org/10.1145/3121431)
3. Wobbrock, J. O. et al. 2008. An error model for pointing based on Fitts' law. *CHI.* [doi](https://doi.org/10.1145/1357054.1357306)
4. Bi, X., Li, Y., Zhai, S. 2013. FFitts law: Modeling finger touch with Fitts' law. *CHI.* [doi](https://doi.org/10.1145/2470654.2466180)
5. Bi, X., Zhai, S. 2016. Predicting finger-touch accuracy based on the Dual Gaussian Distribution Model. *UIST.* [doi](https://doi.org/10.1145/2984511.2984546)
6. Buschek, D., Alt, F. 2015. TouchML. *IUI.* [dataset](https://www.medien.ifi.lmu.de/touchml/)

The full reference list is in the [paper](deliverables/latex-report/FittsBench_Project_Report-Ansh.pdf).

---

## 📢 Publication status

The study repository is [therealansh/fittsbench](https://github.com/therealansh/fittsbench).
The private workspace backup is not part of this repository. No blanket license
is assigned on behalf of the author or third-party data owners. The recorded
consent permits course-project use. It does not explicitly grant permission for
unrestricted public redistribution. Confirm participant-data publication
permission before publishing. Pseudonymization is not a claim of complete
anonymization.
