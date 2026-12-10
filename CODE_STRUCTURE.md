# FittsBench code structure

[README](README.md) · [Report](deliverables/latex-report/FittsBench_Project_Report-Ansh.pdf) · [Final results](experiments/glm-recheck-2026-11-07/results/)

Start with [scripts/reproduce.py](scripts/reproduce.py). It checks the release hashes, copies the study into a fresh output directory and runs the analysis with network connections disabled. Paths below are relative to the repository root. Rebuilt files follow the same layout under `build/reproduction/` by default.

## Directory layout

Selected paths in the checkout

```text
./
├── Makefile                       Commands for verification, tests and reproduction
├── web/public/                    Browser task used to collect taps
├── data/                          Session exports and comparison inputs
├── fittsbench/                    Python package for collected sessions
├── tests/                         Session and release checks
├── benchmark/
│   ├── data/                      Published measurements and split definitions
│   ├── fittsbench/                Python package for prediction and scoring
│   ├── tests/                     Benchmark and explorer checks
│   └── web/                       Interactive results explorer
├── experiments/glm-recheck-2026-11-07/
│   ├── inputs/                    Conditions and splits used in the final runs
│   ├── runs/                      Saved calls by dataset and model
│   ├── results/                   Predictions, scores and plots
│   └── runner.py                  Final campaign entry point
├── scripts/                       Reproduction, audit and report tools
├── results/final-audit-2026-11-07/
├── deliverables/latex-report/     Manuscript, figures and PDF
└── study/                         Protocol, provenance and release notes
```

## Follow one prediction from Figure 3

1. Open the [saved GPT response](experiments/glm-recheck-2026-11-07/runs/pdd/openai_gpt-6.1-sol/time-k3-v1-r1-a1-f8582b00705c.json). This is the first mouse call with three examples and prompt v1.
2. In [predictions.csv](experiments/glm-recheck-2026-11-07/results/predictions.csv), find `run_id=f8582b00705c` and `cond_id=ID2_D353`. The measured time was 492.26 ms. GPT predicted 467.70 ms, an underestimate of 24.56 ms.
3. Figure 3 averages the **signed** difference over three calls for each condition. For the timing tables, [analysis.py](benchmark/fittsbench/analysis.py) takes **absolute** errors before averaging, so opposite errors cannot cancel.
4. Find the per-prompt scores in [table3_rq2_calibration.csv](experiments/glm-recheck-2026-11-07/results/table3_rq2_calibration.csv). Report Tables 3 and 4 average the two prompt scores. The 48 published-data comparisons keep the prompts separate.

## What runs during reproduction

| Step | Entry point | Inputs and outputs |
|---|---|---|
| 1. Process sessions | [`fittsbench/__main__.py`](fittsbench/__main__.py) → [analysis.py](fittsbench/analysis.py) | Reads browser exports and rebuilds the collected-data summaries and figures. |
| 2. Score the saved calls | [Final runner](experiments/glm-recheck-2026-11-07/runner.py) → [shared runner](experiments/restart-2026-11-05/runner.py) | Uses frozen conditions, splits and saved runs. Excludes superseded run IDs before writing predictions and scores. |
| 3. Check the scores | [final_audit.py](scripts/final_audit.py) | Checks prediction records and human means, and runs the exploratory phone comparisons. See the [archived audit](results/final-audit-2026-11-07/). |
| 4. Build report assets | [build_paper_assets.py](scripts/build_paper_assets.py) | Reads the campaign and audit tables to produce figures and supporting tables for the [LaTeX report](deliverables/latex-report/). |
| 5. Check report comparisons | [check_report_results.py](scripts/check_report_results.py) | Verifies fixed-condition MAE, refits the phone line without the longest attempt and writes 48 published and 24 collected paired intervals. |
| 6. Compare with the archive | [reproduce.py](scripts/reproduce.py) | Checks rebuilt CSVs, numerical phone results and campaign completion. Writes `reproduction-check.json` on success. |

The scoring step reads the [frozen inputs](experiments/glm-recheck-2026-11-07/inputs/) directly. Editing a browser export alone will not change the conditions that the models saw. Earlier experiment folders contain overlapping runs and code dependencies. Keep them in place when reproducing the study.

## Where to change the code

### Browser sessions and human measurements

| Task | Files |
|---|---|
| Change calibration, trial order or JSON export | [Collector page](web/public/index.html), [behaviour tests](web/tests/collector.test.cjs) |
| Understand the recordings | Six legacy `heldout-*.json` exports at the root, eleven newer exports under [data/heldout/](data/heldout/), and [session rules](study/collected-pipeline.md) |
| Inspect session processing and pooling | [core.py](fittsbench/core.py), [heldout.py](fittsbench/heldout.py), [pooled.py](fittsbench/pooled.py), [session tests](tests/) |
| Compare results with and without the high-miss trackpad session | [Comparison inputs](data/comparisons/), [collected comparison table](experiments/glm-recheck-2026-11-07/results/table_collected_comparison.csv) |

### Benchmark models and scoring

The following modules belong to [benchmark/fittsbench/](benchmark/fittsbench/). Run benchmark tests from `benchmark/` or use `make test` at the root. Avoid installing both packages under the same import name in one environment.

| Task | Files |
|---|---|
| Load stylus, mouse and collected conditions | [loaders/](benchmark/fittsbench/loaders/), [conditions.py](benchmark/fittsbench/conditions.py), [data sources](benchmark/data/README.md) |
| Inspect anchor selection | [splits.py](benchmark/fittsbench/splits.py), [actual campaign splits](experiments/glm-recheck-2026-11-07/inputs/splits.json) |
| Inspect model inputs and routing | [prompts.py](benchmark/fittsbench/prompts.py), [rendering.py](benchmark/fittsbench/rendering.py), [llm.py](benchmark/fittsbench/llm.py), [campaign requests](experiments/glm-recheck-2026-11-07/requests.json) |
| Follow the classical fits and error calculations | [baselines.py](benchmark/fittsbench/baselines.py), [fit.py](benchmark/fittsbench/fit.py), [metrics.py](benchmark/fittsbench/metrics.py), [analysis.py](benchmark/fittsbench/analysis.py) |
| Inspect secondary analyses | [New target sizes](benchmark/fittsbench/offgrid.py), [TouchML](benchmark/fittsbench/touchml.py), [input format scores](experiments/glm-recheck-2026-11-07/results/table5_rq3_representation.csv) |
| Find regression tests | [Benchmark tests](benchmark/tests/), plus `test_runner.py` files in the archived campaigns |

### Explorer and report

- Edit the [explorer page](benchmark/web/index.html) here. It reads the final campaign tables. The [explorer tests](benchmark/tests/test_explorer.py) check its data handling.
- To preview the standalone site, run `python3 scripts/build_explorer.py build/explorer` with a new output directory. The [publishing workflow](.github/workflows/publish-explorer.yml) tests and copies relevant changes from `main` to the personal website. Documentation-only edits do not trigger it.
- Edit the [manuscript](deliverables/latex-report/FittsBench_Project_Report.tex) for prose, inline tables and TikZ diagrams. Follow the [build notes](deliverables/latex-report/README.md) to compile it. The older Word report generator is outside the reproduction path.
