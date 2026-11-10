# GLM-only resume — November 5, 2026

The user authorized restarting GLM 5.3 Flash with a rate-limit fix. The 767
completed cells are retained, leaving 148 GLM cells. No prompts, data, inference
settings, provider, privacy settings, scoring, or successful results are changed.

`runner.py` reuses the frozen previous runner and wraps its API transport for GLM
completion requests only. Request starts are at least five seconds apart. Only
HTTP 429 responses are retried, with at most three HTTP attempts per cell.
Backoff is at least five seconds then ten seconds, or the server's longer
`Retry-After` value (including HTTP-date and provider metadata forms). A requested
wait longer than 60 seconds pauses the model instead of retrying early. Other
errors and invalid predictions pause it immediately. Exhausted 429 retries also
pause it; no automatic restart or provider substitution follows.

Every 429 response is retained in `rate_limits.jsonl`, keyed by request-body
hash. The request's cost reservation remains held throughout its bounded retries;
only the successful response's reported charge settles it. Unknown costs retain
the existing conservative reservation policy. Previous spending of $3.4618662098
carries forward. The authorization remains $22.95 cumulatively, with the stricter
$17.2810980104 campaign ceiling and any lower current key allowance enforced.

All preceding campaigns remain unchanged. Locks prevent simultaneous runs across
the campaign chain. `background.py` runs the remainder once, regenerates combined
results, and sends the macOS notification. The notification does not trigger the
assistant or another run. Keep the Mac awake and online.
