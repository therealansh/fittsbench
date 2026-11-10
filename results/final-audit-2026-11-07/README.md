# Final results audit and exploratory touch comparisons

The updated report is `deliverables/FittsBench_Final_Report.docx` and its rendered PDF in the same directory. The canonical paid campaign is `experiments/glm-recheck-2026-11-07`. Earlier campaigns and the old core report remain archived. This finalization uses no model API calls.

## Audit outcome

`audit.json` records the reproducible checks:

- All 4,575 frozen manifest hash entries match.
- All 915 requested cells are represented by one successful final response, in 305 complete three-repeat configurations.
- All 5,568 condition predictions match saved response values and the corresponding condition truth. Anchors are disjoint from scored conditions; request model, prompt and image hashes are verified.
- 372 primary-score table rows and 144 same-anchor Fitts baseline rows are recomputed. The primary-score count includes the 72 zero-shot rows that also appear in the 288-row calibration table.
- The 24 representation-condition errors and 32 error-rate entries are recomputed from individual calls, rather than from an averaged prediction.
- All 24 collected condition means across device and inclusion variants are recomputed from raw session attempts.
- TouchML's 153,600-tap table is reproduced from SQLite and its documented dimensions checked.
- Core tests: 251 passed. Collector tests: 25 passed with 9 subtests. The new analysis script also checks recovery of known synthetic Finger-Fitts and Gaussian parameters.

One Kimi response, run `790195802550`, needs the already documented literal `id ` prefix normalization. Its raw text and numeric predictions are retained. The audit verifies the repair; it does not overwrite the record. The latest-attempt failure table describes the resolved matrix, not historical API reliability. `historical_status_summary.csv` and `historical_run_status.csv` deduplicate archived records by run ID; the latest archived version is used. They do not count every HTTP retry and offline reparsing can change a recorded status. Earlier failure records and rate-limit logs remain in the campaign directories.

## Main findings

Report timing tables average the two prompt versions equally, after per-call scoring. They keep datasets separate and use the all-session collection as the primary variant.

- On the published datasets, LLMs beat same-anchor Fitts in 10 of 48 model-prompt-dataset comparisons at three or five anchors. This is a descriptive configuration count, not 48 independent experiments.
- Model ranking changes across device and calibration level. Anchor curves change the test set as well as the information given to the model.
- GPT-only representation MAE is 111.84 ms for structured data, 128.93 ms for prose and 354.10 ms for rendered interfaces.
- P-1GJN7I exclusion changes trackpad data only. The phone variants have identical source means; their different LLM scores reflect separate calls.
- Error-rate transfer is not a controlled replication of Wobbrock's speed manipulation. Off-grid references are fitted-line proxies, not new human observations. TouchML is spatial-only.

## Exploratory optional comparisons

Both analyses use all 720 phone taps, eight recorded participant codes, six geometries and leave-one-code-out validation. Fits use seven codes, then predict the eighth at already observed geometries. All misses are retained; no endpoint clipping, session removal or selection based on accuracy is applied. Identity independence is limited by the supplied participant codes. These post-campaign extensions are exploratory, not preregistered.

### Finger-Fitts

The implemented empirical comparison is the published nominal-width **Finger-Fitts-W-c** variant (Ko et al., 2021, Equation 10), not the original effective-width model with an independently measured absolute-precision calibration. All eight folds select `c = 0`, reducing to Shannon Fitts. Both have a held-out participant-condition MAE of 258.4126 ms; a training-condition mean baseline has 262.2659 ms. The zero paired difference is a consequence of identical fitted predictions, not proof of population-level equivalence.

Training uses equal-participant condition means. For each candidate `c²`, ordinary least squares fits intercept and slope. A bounded grid/profile search includes zero and keeps `c²` below `min(W)²`. The original calibration-based formulation needs a dedicated precision calibration. The user has deferred this additional collection to **optional future work**, outside the completed benchmark and report scope. The report's Future work subsection proposes paired precision calibration and fresh pointing measurements with matched participants, devices, fingers and postures. No further calibration sessions are required for the present analysis.

### Dual Gaussian

The zero-centred Gaussian variance law is `alpha * W² + variance_floor`, with nonnegative parameters fitted by maximum likelihood to training offsets in millimetres. This is a train-only fitting adaptation. Comparators are a constant-variance zero-centred Gaussian and a training-only empirical width success rate with add-one smoothing. All widths have equal trial counts.

The empirical rate has Brier loss 0.154987; Dual Gaussian has 0.497279, and constant Gaussian has 0.497154. Rate MAE is averaged over held-out participant-by-width rates; it is not the error of the grand-average accuracy curve. The paired Dual Gaussian minus empirical Brier difference is 0.342293, with a descriptive participant-bootstrap interval [0.144632, 0.505442], using 20,000 resamples and seed 518. Shared cross-validation training sets and eight codes limit this interval's interpretation.

All 133 misses are horizontal; vertical success is 100% in the recorded sample. A separate 2D model is not fitted because height is fixed and cannot identify independent height-related variance. The fitted Gaussian variance floors are 108.5–228.0 mm². Two phone sessions contain 31 and 41 offsets exceeding 12 mm, with extremes near 50 mm. These are large off-centre observations, not evidence of ordinary finger precision. The JSON alone does not establish their cause. They remain included, and the report identifies the failure of the centred Gaussian assumptions.

## Reproduce offline

From `/Users/anshtyagi/Desktop/DEV/hci-proj`:

```sh
benchmark/.venv/bin/python scripts/final_audit.py
/Users/anshtyagi/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/build_final_report.py
/Users/anshtyagi/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 /Users/anshtyagi/.codex/plugins/cache/openai-primary-runtime/documents/26.1104.12130/skills/documents/render_docx.py deliverables/FittsBench_Final_Report.docx --output_dir tmp/final-report-render --emit_pdf
```

The bundled document runtime handles DOCX authoring, while the existing scientific environment handles analysis and plots. Math in the DOCX is native OMML. The rendered PDF is copied into `deliverables` only after page inspection. No extra package was installed.

## Evidence files

- `audit.json`: pass status, counts, source hashes, optional results and analysis-script hash.
- `phone_timing_predictions.csv`: 144 participant-condition-model timing predictions.
- `phone_accuracy_predictions.csv`: 72 participant-width-model probability records.
- `phone_fold_parameters.csv`: all eight folds and fitted parameters.
- `phone_session_diagnostics.csv`: retained miss counts and large-offset diagnostics.
- `phone_timing_summary.csv`, `phone_accuracy_summary.csv`: report tables.
- `public_calibration.png`, `phone_comparisons.png`: report figures.
- `report_text.md`: readable text export of the updated report; DOCX/PDF are the formatted deliverables.

## Primary sources for optional analyses

- [Original FFitts, Bi et al. 2013](https://www3.cs.stonybrook.edu/~xiaojun/pdf/FFitts.pdf).
- [Finger-Fitts variants, Ko et al. 2021](https://www3.cs.stonybrook.edu/~xiaojun/pdf/ChineseCHI2021.pdf).
- [Dual Gaussian accuracy, Bi and Zhai 2016](https://doi.org/10.1145/2984511.2984546).
- [On-screen-start validation, Yamanaka and Usuba 2020](https://www.miyashita.com/researches/5IOWK0vLh7zus0TZk7PZNo/assets/%20Rethinking%20the%20Dual%20Gaussian%20Distribution%20Model%20for%20Predicting%20Touch%20Accuracy%20in%20On-screen-start%20Pointing%20Tasks.pdf).
- [Official TouchML dataset and documentation](https://www.medien.ifi.lmu.de/touchml/).

The report does not claim the demo or presentation was refreshed. Local inference was previously replaced by the OpenRouter campaign. Calibration-based FFitts evaluation is explicitly deferred to optional future work, not an outstanding requirement for the current report. Unseen-geometry human validation and a controlled study of the anomalous taps would likewise require separate future collection; none is claimed as completed.
