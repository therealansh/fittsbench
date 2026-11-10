# Final 70 GLM cells

The user authorized completing the remaining 70 cells after the previous run
stopped at 845/915. All completed cells, model/provider settings, prompts, data,
and scoring are retained. Only GLM receives new completion requests.

The transport now spaces starts by at least 10 seconds. On HTTP 429 it waits at
least 30 seconds before the first retry and 60 seconds before the second, honoring
any longer Retry-After value. There are at most three HTTP attempts per cell;
a server-requested wait above 60 seconds pauses the run instead of retrying early.
Other errors still pause immediately. There are no provider substitutions.

Previous spending of $3.5106656598 carries forward. The stricter cumulative
$17.2810980104 ceiling, the $22.95 authorization, and any smaller API-key allowance
remain enforced by the existing reservation ledger. Previous campaign folders
remain unchanged, and locks prevent concurrent runs across the campaign chain.

The background runner regenerates the combined results and sends a macOS
notification when it finishes or stops. No notification starts another run.
See completion.json, results/status.json, execution.log, rate_limits.jsonl, and
spending.json. Keep the Mac awake and connected.
