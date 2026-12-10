# FittsBench

**Can language models predict pointing time better than Fitts’ law?**

Ansh Tyagi · Computer Science · Stony Brook University

[Project report (PDF)](deliverables/latex-report/FittsBench_Project_Report-Ansh.pdf) ·
[Live explorer](https://therealansh.com/projects/fittsbench/) ·
[Reproduce the results](#reproduce-the-results) ·
[Code structure](CODE_STRUCTURE.md) ·
[LaTeX source](deliverables/FittsBench_LaTeX_Source.zip)

FittsBench tests how well six language models predict the average time people take to select a target with a stylus, mouse, phone or trackpad. Each model sees the target distance and width. We vary how many measured examples it receives and score its predictions on the remaining conditions.

**Three examples reduced average LLM error on all four devices.** On the published stylus and mouse data, an LLM beat a Fitts line fitted to the same examples in **10 of 48 comparisons**. Every gain was below 5 ms. Of the 48 paired 95% intervals, 19 favoured Fitts’ law and 29 included zero.

## Results

We tested Claude Opus 5.5, DeepSeek V4.1 Flash 1017, Gemini 4 Argon, Kimi K3.1 Pro, GPT-6.1 Sol and GLM 5.3 Flash. The [routing table](experiments/glm-recheck-2026-11-07/results/table8_routing.csv) records the providers used for the study.

### How much do examples help?

Giving a model more examples also removes conditions from the test set. To isolate the effect of the examples, Table 5 of the report scores all three settings on the **same test conditions**. Each value is mean absolute error (MAE) in milliseconds, averaged over six models, two prompts and three calls. Lower is better.

| Device | Test conditions | No examples | 1 example | 3 examples |
|---|---:|---:|---:|---:|
| Stylus | 13 | 117.3 | 72.2 | **66.8** |
| Mouse | 5 | 237.8 | 113.7 | **73.4** |
| Phone | 3 | 77.9 | 131.3 | **60.6** |
| Trackpad | 3 | 151.6 | 115.7 | **68.1** |

One example made phone predictions worse. Across the five phone conditions left after that example, 175 of 180 predictions were too high.

![Mean absolute error by device, model and number of examples, with the fitted Fitts line shown for three and five examples](deliverables/latex-report/figures/calibration.png)

The figure uses **all remaining conditions** at each example count. With five examples, only one phone condition and one trackpad condition remain. The [explorer](https://therealansh.com/projects/fittsbench/) lets you inspect individual predictions and measured times.

### How does the comparison work?

For each device, we reveal the first $k$ measured conditions in a fixed order (seed 518), where $k$ is 0, 1, 3 or 5. We call these examples *anchors*. We fit the Shannon form of Fitts’ law using the same anchors, with distance $A$ and width $W$ in the same units.

$$
\widehat{T} = a + b \log_2(1 + A/W)
$$

Fitting both coefficients requires at least two distinct difficulty levels. We therefore compare against Fitts’ law at three and five anchors. The 48 comparisons cover six models, two prompts, two published datasets and two anchor counts. We use unrounded errors and resample paired test conditions 10,000 times for each interval.

- **Without examples**, MAE ranged from about 67 to 311 ms across models and devices. We measured absolute accuracy and did not evaluate a separate zero-shot baseline.
- **With three mouse examples**, GPT-6.1 Sol and Fitts’ law both scored 41.7 ms after rounding. The LLMs saw only one example order, which gave a relatively good Fitts fit on both published datasets.
- **Input format mattered in a separate GPT mouse test.** With no examples, MAE was 111.8 ms for JSON, 128.9 ms for sentences and 354.1 ms for drawings. The narrowest target was about two pixels wide.

For design decisions, check misses alongside timing. At a distance of 48 mm, narrowing the phone target from 8 to 4 mm raised misses from 21 to 40 in 120 attempts per width. One unusually long attempt made the wider target look slower on average.

## Human data

| Device | Conditions | Source and timing measure |
|---|---:|---|
| Stylus | 16 | MacKenzie’s published movement times, Table 1 |
| Mouse | 8 | Pointing Dynamics Dataset, 7,732 trials from 12 participants, click to click at 500 Hz |
| Phone | 6 | 720 recorded attempts in eight browser sessions |
| Trackpad | 6 | 810 recorded attempts in nine browser sessions |

The browser task used distances of 32 and 48 mm and widths of 4, 8 and 12 mm. We excluded practice, kept misses and interruptions, and weighted participant codes equally within each device. The 17 sessions included repeat participation. The report also checks the effect of excluding one trackpad session with many misses.

These predictions describe condition means. Individual users can vary substantially, and models may have seen the published data during training. See the [dataset notes](benchmark/data/README.md), [collection rules](study/collected-pipeline.md) and [study protocol](study/protocol.md).

## Reproduce the results

Run from the repository root with Python 3.14, Make and Node.js 18+ for the collector tests. Installing dependencies needs network access. The analysis uses saved responses and runs offline without API keys or paid calls.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
make verify
make test
make reproduce
```

- `make verify` checks the files listed in [SHA256SUMS](SHA256SUMS).
- `make test` runs the browser collector, session pipeline, benchmark and archived runner tests.
- `make reproduce` rebuilds the analysis in `build/reproduction/`. It checks 915 saved responses, compares 23 CSV tables with the archive, and verifies Table 5, the phone sensitivity check and 72 paired intervals.

Check `build/reproduction/reproduction-check.json` for the outcome. The interval estimates are in `build/reproduction/deliverables/latex-report/tables/paired_intervals.csv`. A negative difference means the LLM had lower MAE.

The script preserves existing output directories. For a second run, choose a fresh path.

```sh
.venv/bin/python scripts/reproduce.py --output build/reproduction-second
```

<details>
<summary>Optional TouchML check</summary>

The archive includes the summary. The raw database is distributed separately. To check the additional CSV, download the dataset and run the analysis again. The downloader checks the archive hash before extraction.

```sh
make touchml
.venv/bin/python scripts/reproduce.py --output build/reproduction-with-touchml
```

</details>

<details>
<summary>Compile the seven-page report</summary>

The [report source](deliverables/latex-report/) includes the manuscript, bibliography and figures. The offline analysis checks the numbers and regenerates supporting assets. The manuscript is maintained separately. To compile it locally with Tectonic, run

```sh
cd deliverables/latex-report
tectonic FittsBench_Project_Report.tex
```

The first build may download TeX packages. See the [build notes](deliverables/latex-report/README.md) for XeLaTeX and Overleaf.

</details>

## Code structure

The repository has two Python packages named `fittsbench`. The root package processes browser sessions. The package under `benchmark/` evaluates predictions. [The reproduction script](scripts/reproduce.py) runs them in separate processes so each imports the correct package.

| Location | What to look for |
|---|---|
| [web/](web/) | Browser tapping task, calibration and session export |
| [data/](data/) and [fittsbench/](fittsbench/) | Collected sessions, validation, pooling and figures |
| [benchmark/data/](benchmark/data/) and [benchmark/fittsbench/](benchmark/fittsbench/) | Published data, loaders, example selection, prompts, Fitts fits and scoring |
| [experiments/glm-recheck-2026-11-07/](experiments/glm-recheck-2026-11-07/) | Final inputs, prompts, saved responses and [scored tables](experiments/glm-recheck-2026-11-07/results/) |
| [scripts/](scripts/) and [results/](results/) | Reproduction, independent checks, report assets and archived audit |
| [benchmark/web/](benchmark/web/) | Interactive results explorer |
| [tests/](tests/) and [benchmark/tests/](benchmark/tests/) | Session, release and benchmark tests |
| [deliverables/](deliverables/) and [study/](study/) | Report, [pitch](deliverables/FittsBench_3_Minute_Pitch.html), protocol and provenance |

See the **[code guide](CODE_STRUCTURE.md)** for individual modules, the execution order and a worked example from Figure 3. Earlier campaigns reuse some responses. Use the final campaign alone when computing scores.

## Run the explorer or collector locally

Serve the repository root so the explorer can load the saved CSV files.

```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

- Open the [results explorer](http://127.0.0.1:8000/benchmark/web/) to compare predictions with human measurements. The full-data line is a reference fit. Only the line fitted on the revealed examples is a predictive baseline.
- Open the [tapping task](http://127.0.0.1:8000/web/public/) to try the collector. Follow the [calibration and pilot instructions](web/README.md) before recording data.

## Data use

The recorded consent covers course-project use. Confirm permission before redistributing participant data. Participant codes are pseudonyms and may repeat across sessions. Third-party datasets retain their own terms. See the [release notes](study/RELEASE.md) and [report references](deliverables/latex-report/references.bib).
