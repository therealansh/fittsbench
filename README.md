# FittsBench: reproducible pointing-task study

FittsBench compares recorded LLM predictions of human pointing-task performance
with measured outcomes and classical Fitts-law baselines. This repository contains
the study protocol, collector, datasets, complete experiment history, analysis
code, tests, and final report. The final campaign completed **915 cells across
six models**, with three repeats per configuration.

The default reproduction uses saved model responses, runs offline, and makes no
paid calls. It rebuilds the analysis in a new directory and checks the numerical
tables against the archived results.

## Reproduce

Use **Python 3.14** for the pinned, validated environment and **Node.js 18+** for
the collector tests. Run these commands from this repository's root:

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
make verify
make test
make reproduce
```

Dependency installation requires internet access. The analysis does not. The two
historical Python packages both use the name `fittsbench`; the commands select
the correct source directory in separate processes. Do not install both as
editable packages into one environment.

`make reproduce` writes only to `build/reproduction/`, preserving the archived
inputs, runs, and results. It:

1. Verifies the release's SHA-256 inventory.
2. Rebuilds the 17-session collected-data analysis (1,530 recorded attempts).
3. Rescores the final 915 saved model-call cells and regenerates their tables
   and figures.
4. Recomputes the final audit and exploratory phone comparisons.
5. Regenerates the paper's tables and figures.
6. Compares 23 CSV tables with the archived values (absolute tolerance 1e-8,
   relative tolerance 1e-10) and writes `reproduction-check.json`.

Network connections are disabled inside the analysis workers. The command
refuses to overwrite an existing output directory. To repeat it:

```sh
.venv/bin/python scripts/reproduce.py --output build/reproduction-second
```

The optional TouchML table requires a separately acquired database; see below.
The recorded models, routes, and prompts are historical observations, not a
claim that those endpoints remain available. Fresh model calls are stochastic
and cannot be expected to recreate these response bytes.

## What is included

| Location | Contents |
|---|---|
| `study/protocol.md` | Audited research plan; later amendments are in campaign records |
| `study/collected-pipeline.md` | Collected-session schema, timing rules, weighting, and audit rules |
| `heldout-*.json`, `data/heldout/` | Six legacy and eleven v2 session exports, with name-like labels pseudonymized |
| `data/comparisons/` | Including/excluding sensitivity archives |
| `benchmark/data/` | MacKenzie table, PDD geometry and 7,732 trial indices, frozen splits and off-grid geometry |
| `benchmark/fittsbench/`, `benchmark/tests/` | Classical models, benchmark analysis, provider adapters, and tests |
| `fittsbench/`, `tests/` | Collected-session pipeline and tests |
| `web/` | Browser collector, deployment configuration, and 13 behavior checks |
| `experiments/` | All seven November campaign folders, frozen inputs, requests, run records, and saved results |
| `benchmark/runs/`, `benchmark/experiments/` | Earlier protocol runs and frozen specifications |
| `results/final-audit-2026-11-07/` | Archived final audit and phone comparisons |
| `deliverables/latex-report/` | Final paper PDF, LaTeX source, figures, and tables |
| `study/history/` | Earlier plans and design documents, retained as history |
| `study/export-provenance.json`, `SHA256SUMS` | Original source digests, export transformations, and release integrity |

The canonical results are in `experiments/glm-recheck-2026-11-07/results/`.
Earlier campaigns contain incomplete runs, failures, and superseded records;
they are retained as evidence and must not be pooled as independent repeats.
The final campaign's `superseded_run_ids` controls scoring.

## Data and interpretation

The collected sample mixes legacy, pilot, and study sessions. The final campaign
pools within device with equal participant weighting; the separate collected-data
pipeline keeps version/purpose/posture groups distinct. There are 17 sessions,
not necessarily 17 independent people. The two pilot device sessions are known
to belong to one person. Phone and trackpad results remain separate.

All 90 measured attempts per session, including misses, remain in the primary
analysis. Practice is separate. The exclusion sensitivity removes P-1GJN7I
only. With five anchors, the collected design has just one held-out condition.
PDD timing uses 2 ms per processed sample, inherited from the source paper.
Off-grid results use fitted proxies, not measured human ground truth. The phone
Finger-Fitts and Dual Gaussian comparisons are exploratory.

See [dataset provenance](benchmark/data/README.md) and
[release notes](study/RELEASE.md) for source and publication limitations.

## Optional TouchML reproduction

The source archive contains no explicit redistribution license, so its raw ZIP
and SQLite database are not included. All original local data remains in the
separate private backup. To obtain the exact archive from its official source:

```sh
make touchml
.venv/bin/python scripts/reproduce.py --output build/reproduction-with-touchml
```

The fetcher checks the archived SHA-256 before extraction, then validates 153,600
taps, 384 trials, and 24 participants. Reproduction then checks the 24th CSV table
and reports the TouchML audit as verified. The published numerical summary is
included even when the raw database is absent. The download URL has not been
revalidated as part of packaging.

## Report and collector

Read `deliverables/latex-report/FittsBench_Project_Report.pdf`. After reproducing,
compile the regenerated source from `build/reproduction/deliverables/latex-report/`
using `tectonic FittsBench_Project_Report.tex` (first use may download TeX packages).
PDF bytes need not be identical because document metadata can vary.

Serve the collector locally with `.venv/bin/python -m http.server 8000 --directory web/public`.
Follow `web/README.md` for physical calibration and device pilot procedures.
This packaging task did not repeat a hardware study.

## Publication status

The study repository is [therealansh/fittsbench](https://github.com/therealansh/fittsbench).
The private workspace backup is not part of this repository. No blanket license is assigned on behalf of the author or third-party
data owners. The recorded consent permits course-project use; it does not
explicitly establish permission for unrestricted public redistribution. Confirm
participant-data publication permission before publishing. Pseudonymization is
not a claim of complete anonymization.
