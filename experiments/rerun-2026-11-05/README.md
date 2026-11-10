# Full rerun: November 5, 2026

This campaign uses seven explicitly selected OpenRouter models and a total
authorized spending ceiling of $22.95, including smoke tests and retries.
The API key's remaining allowance can impose a lower effective ceiling.

## Scope

- MacKenzie and PDD: each model, two prompts, 0/1/3/5 anchors, three repeats.
- Collected phone and trackpad data: the same matrix for both inclusion variants.
- PDD representation experiment: GPT-6.1 Sol, three representations, three repeats.
- MacKenzie error-rate experiment: GPT-6.1 Sol, two prompts, three repeats.
- Optional off-grid experiment: every model, both source datasets, three repeats.
- Offline formula checks, same-anchor/interpolation baselines, PDD timing and
  aggregation sensitivities, anchor-split sensitivity, equal-ID diagnostics,
  Wobbrock transfer, and TouchML spatial-accuracy analysis.

There are 1,065 requested model-call cells. Local-model work was explicitly
replaced by OpenRouter. FFitts/Dual Gaussian validation remains in the core
tests; no new claim of a fair empirical comparison is made without compatible
data and a specified fitting/evaluation protocol.

## Inputs and interpretation

The including variant has 17 sessions / 1,530 recorded attempts. The excluding
variant has 16 sessions / 1,440 attempts and omits only P-1GJN7I. Practice is
excluded from timing summaries. All measured misses remain included.

The fresh campaign pools legacy, pilot and study sessions within each device,
averaging sessions within participant before equally weighting participants.
Postures differ within the sample; their distribution is supplied in the model
prompts and retained in provenance. Phone and trackpad are separate datasets.
The two known pilot IDs belong to one person on different devices. These are
session counts, not a claim of 17 independent people.

Each inclusion variant is a fresh prediction experiment, so comparison changes
can reflect both sample exclusion and model variation. The phone human data is
identical between variants. Five anchors leave just one collected test condition;
diagnostic slope/correlation and a condition-bootstrap interval are undefined.

## Records and reproducibility

`manifest.json` freezes source/data hashes, routes, pricing and inference limits.
`requests.json` contains the exact prompts and repeat IDs. `runs/` stores complete
responses, including failures, with append-only attempts. `spending.json` reserves
funds before a request and settles to the reported API cost. Uncertain charges
retain their conservative reservation. `results/status.json` reports completion.

The `smoke-1/` and `smoke-2/` records preserve the initial format/budget checks, are excluded
from main analysis, and remain counted in spending. Those checks led to JSON
output mode on supported endpoints, an explicit 1,024-token Qwen reasoning
budget, and a different pinned DeepSeek provider. Other reasoning requests use
low effort; these controls are model-specific and do not imply equal compute.
The parser accepts valid prediction JSON surrounded by prose, as the original
core runner did, while strictly checking duplicates, completeness, and numeric
ranges. Such format deviations are noted and the full response is preserved.

Run from `benchmark` with its installed environment:

```sh
.venv/bin/python -m fittsbench.campaign run \
  --folder experiments/rerun-2026-11-05 \
  --budget 22.95
.venv/bin/python -m fittsbench.campaign analyze \
  --folder experiments/rerun-2026-11-05
```

Set `OPENROUTER_API_KEY` in the environment, never in a committed file. Resume
skips successful cells and appends retries, with at most three attempts per cell.
The runner pauses a model after three failures in one invocation. Failed cells
and incomplete configurations are never silently presented as complete results.

Original participant files, earlier model runs, and earlier result folders stay
unchanged. Participant files are not uploaded to the collector repository.
