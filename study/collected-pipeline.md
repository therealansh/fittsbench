> This is the original collected-pipeline guide. For this combined public
> package, use the installation and reproduction commands in the root README.
> Public copies have pseudonymized labels; unchanged raw originals are private.

# FittsBench

This root pipeline analyzes collected browser-session JSON exports and accepts
additional exports incrementally. Its default commands run entirely offline.
The implemented MacKenzie/PDD benchmark, provider adapters, and report/explorer
are in `benchmark/`; they are separate from this root
collected-data extension.
The audited research plan takes precedence over the older `PLAN.md` and design
documents where they conflict.

## Fresh seven-model campaign

The complete November 5 rerun is documented in
`experiments/rerun-2026-11-05/README.md`. Its frozen inputs include 17 sessions
(1,530 attempts) and a second variant excluding P-1GJN7I (16 sessions / 1,440
attempts). That campaign explicitly pools collection versions and purposes
within each device, retaining their provenance and mixed-posture distribution.
The older default root analysis below still produces its original separated
summaries. The campaign's `results/status.json` is the source of truth for model
run completion; the presence of prepared requests does not mean calls completed.

## Run

Python 3.11+ is required. The project uses Matplotlib for PNG/PDF figures; all
loading, validation, fits, caching and tests otherwise use the standard library.

```sh
uv venv .venv
uv pip install --python .venv/bin/python -e .
make test
make all
```

Without uv, use `python3 -m venv .venv` and
`.venv/bin/python -m pip install -e .`.

`make all` cannot contact a model provider and requires no API keys. It writes:

- `sessions.csv`: completion, calibration/schema validation, misses and audit flags.
- `trials.csv`: all distinct recorded attempts in one table, retaining session,
  device, collector/protocol and pilot/study labels; practice is excluded.
- `combined_sessions.json`: one archive of the original session payloads,
  including separately stored practice; no outcomes or labels are rewritten.
- `conditions.csv`: per-session condition statistics, including sensitivity summaries.
- `device_conditions.csv`: separate device/posture summaries with equal participant weighting.
- `reference_fits.csv`: full-data Shannon fits, clearly labeled in-sample references.
- `baseline_scores.csv` and `baseline_predictions.csv`: 3/5-anchor held-out comparisons.
- `collector_audit.json`: starting presses, rendered geometry, practice, and interruptions.
- `anchors.json`: the frozen nested split from `experiments/heldout.toml`.
- `requests.json`: unique prompts, evaluation mappings and pending request IDs.
- `llm_repeats.csv` and `llm_scores.csv`: imported model results, empty until available.
- `pointing_time.png` / `.pdf`, `report.md`, and a provenance `manifest.json`.

Outputs live in `results/heldout/<snapshot-hash>/`. The command prints the folder;
`results/heldout/latest.json` points to the most recently built snapshot.
`make data` or `make models` generates the same tables without rendering figures.
Generated results are ignored by Git; raw session files and future run records
are not. Keep `runs/` when sharing or archiving experiments.

## Add more JSONs

Put unchanged exports in `data/heldout/` (create the directory if necessary), or
keep using root-level `heldout-*.json`, then run `make all` again. Never overwrite
an existing session to add a different participant/session.

Existing session summaries are reused. Only newly added or changed sessions are
summarized again; device aggregates and affected derived results are rebuilt.
Earlier snapshots remain available. Identical duplicate exports count once;
conflicting copies with the same participant/session ID stop the build.
The same condition ID must retain the same geometry across the dataset.

The cache hashes session contents, analysis settings and implementation source.
Code or protocol changes intentionally invalidate derived summaries. Every
snapshot records input-file hashes, configuration, code hashes and model-record
hashes. An unchanged build verifies and reuses its existing output files.

## Timing and analysis rules

The collector source is in `web/public/index.html`. Version 2.0.0 records elapsed
time between successive pointerdown handler timestamps, including misses.
Legacy exports do not identify their collector version, so their historical
implementation remains unverified. Neither dataset is labeled pure movement
time. This pipeline is explicitly exploratory.

- The primary summary includes all recorded attempts, including misses and first
  attempts. No automatic outlier rejection or participant exclusion is applied.
- Audit flags mark intervals over 5,000 ms and sessions over 20% misses. These
  are engineering review thresholds, not eligibility rules or published cutoffs.
- Medians, successful-attempt means, and means excluding the first attempt of
  each condition are exported as sensitivity summaries. They are not secretly
  substituted for the primary mean.
- Collector versions, protocols and pilot/study purpose are kept separate in
  summaries, fits, plots, model requests and scores. Phone and trackpad are kept separate, as are different postures. Multiple
  sessions are averaged within a participant before averaging participants.
  A pooled-trial mean is exported for comparison.
- Shannon ID is `log2(A/W + 1)`. Original Fitts ID is separately implemented as
  `log2(2A/W)`; no code silently swaps them.
- The explicit anchor order in `experiments/heldout.toml` fixes nested sets before
  model responses. The first three span the difficulty range. It depends on
  condition geometry, not human timing or model errors.
- Same-anchor regression fits only the 3 or 5 anchor conditions and scores only
  the others. The full-data fit is an in-sample reference, not a fair predictive
  competitor. One anchor does not identify two regression parameters. Five
  anchors leave only one test condition in the current six-condition design.

The raw files are never changed. Validation rejects incomplete exports, invalid
calibration, unknown schemas, missing consent, invalid times/booleans, duplicate
trial indices and inconsistent geometry rather than silently dropping records.

## Prepare and reuse LLM predictions offline

Live API experiments were deliberately deferred. No provider, exact model ID,
or result is invented. Set exact IDs in `[llm].models` in the TOML before later
experiments, or override them for one command:

```sh
.venv/bin/python -m fittsbench plan --model EXACT_MODEL_ID
```

This writes requests without executing them. Each request records the full
prompt, requested model, parameters, prompt version, repeat ID, anchor IDs and
target IDs. The `requests.json` bundle maps requests back to sessions and truth;
send only a request's `prompt` to a model, never the bundle's `evaluations`.

The request hash includes all prediction inputs and the repeat ID. Zero-shot
requests with identical device/posture/geometry reuse predictions across
sessions. Calibrated predictions are reusable only while their exact examples
remain unchanged. Hidden target timings and newly added participants are not
part of prediction inputs. Changing target truth triggers rescoring, not new
predictions. Repeats remain separate experimental observations.

A future provider runner can consume the unique pending requests. Until then,
an actual response can be recorded without a network call:

```sh
.venv/bin/python -m fittsbench record \
  --bundle results/heldout/SNAPSHOT/requests.json \
  --request-id REQUEST_ID \
  --response response.json
```

The response must be strict JSON with exactly one finite positive prediction for
each requested condition:

```json
{"predictions":[{"cond_id":"A32W8","time_ms":500}]}
```

The example illustrates the schema, not a real observation. Only use it when the
request actually contains that single target. Save raw model text unchanged.
Imports are labeled `offline_import`; they are not independently verified API
records and lack provider token/cost metadata. A future live adapter must capture
provider model IDs, usage, and full responses as well.

Raw responses are append-only under `runs/heldout/<request-hash>/`. Invalid
responses remain auditable and do not count as cache hits. A different successful
response cannot replace an existing one. Rebuild with the same configured model
IDs to score saved responses; old or unrelated request hashes are not scored.
Only configurations with all repeats enter `llm_scores.csv`. Primary MAE is the
mean of per-repeat MAEs; RMSE is also averaged across repeats. Missing results
stay missing. This extension does not yet produce confirmatory statistical
inference or the core benchmark's condition-bootstrap intervals.

## Verification

`make test` checks known Fitts fits, export validation, duplicate handling,
participant weighting, separation of devices, no test-answer leakage, frozen
anchors, incremental rebuilds, cache invalidation, independent repeats, immutable
responses, invalid-response handling, partial-repeat scoring and offline plots.
The integration tests block network sockets and use synthetic data in temporary
directories. Synthetic responses never enter the real `runs/` directory.

## Revised collector and pilot checks

The standalone collector repository lives in `web/`; its deployable page is
`web/public/index.html`. See `web/README.md` for Vercel settings and the exact
phone/trackpad pilot steps. The earlier worktree's `web/tapping.html` is a copy
of this page, not the publishing source.

Run `make test` (Node.js 18+ and the Python environment), then `make all`.
Schema 1 exports remain unchanged. Completed schema 2 exports can be added to
`data/heldout/`. Keep incomplete exports outside the analysis input globs, for
example in `data/heldout-incomplete/`, for review; they are explicitly rejected
rather than treated as completed sessions. No raw file is rewritten.

Version 2 requires a successful starting press, records six practice attempts
separately (repeatable), preserves all 90 measured attempts, and switches after
hits and misses alike. It records interruptions rather than subtracting them
from elapsed time. Width/zoom changes terminate the session with an incomplete
export; height-only viewport changes are recorded as audit events. Study is the
default session purpose. Pilot remains available for equipment checks and is
never pooled with Study or legacy sessions.

The loader validates v2 timing deltas, starting presses, target bounds, the
fixed geometry/order, and interruption references. Model prompts describe the
versioned timing/miss rule. Protocol changes intentionally create new request
hashes; historical responses are not relabeled or reused across protocols.
