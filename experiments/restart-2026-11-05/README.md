# Corrected restart — November 5, 2026

The user authorized fixes and restart for DeepSeek V4.1 Flash 1017, GLM 5.3 Flash,
and Kimi K3.1 Pro. The six-model matrix remains 915 cells with unchanged prompts,
data, anchor splits, repetitions, and scoring.

## Corrections

- The parser accepts a literal `id ` prefix only when removing it gives an exact
  requested condition ID. Duplicate IDs after normalization, unknown IDs,
  missing conditions, invalid types, and invalid numeric ranges still fail.
  This rule applies uniformly to every model. Raw responses remain unchanged.
- One Kimi response is reparsed offline in this derived campaign, with its old
  file path/hash and previous validation status recorded. No additional API
  call or charge is needed. Kimi retains its provider and inference settings.
- DeepSeek uses the pinned Fireworks endpoint, reasoning disabled, strict JSON
  schema, and `data_collection: deny`. Account privacy settings stay unchanged.
- GLM uses pinned Fireworks with low reasoning, strict JSON schema, and a
  32,768-token combined reasoning/output limit. It does not advertise an exact
  reasoning-token budget; this is additional headroom, not a guarantee that
  reasoning will finish. The previous four successful GLM calls and one failed
  call are superseded in this campaign's primary analysis; all remain archived.
  All 150 GLM cells are run with the revised provider/settings for consistency.

The restart begins with 520 usable cells: 465 from the original three models
and 55 from Kimi, including its recovered response. It needs 395 new successful
cells: DeepSeek 150, GLM 150, and Kimi 95. Nine predefined validation cells are
listed in the manifest, including the failed DeepSeek/GLM cases, five-anchor
conditions, and off-grid conditions. Valid validation calls count toward the
matrix; no selection uses prediction accuracy.

## Execution and accounting

All prior spending ($3.2722821058) carries forward. The cumulative authorization
is still $22.95, and the runner retains the stricter $17.2810980104 ceiling plus
any smaller current API-key allowance. Reservations happen before requests;
there are no automatic model/provider substitutions or retries.

Only the specifically recorded old failures are acknowledged by this authorized
restart. Any new failure stops that model and remains paused across restarts.
There is one in-flight call per model. Locks cover all three campaigns.

The previous campaign directories remain unchanged. This directory preserves
their raw records and source hashes, adds explicit reparse/supersession metadata,
and uses a separate frozen runner snapshot. Its results and status are separate.

`background.py` runs the remaining requests once, regenerates results, and sends
a macOS notification. The notification does not trigger the assistant or another
run. Keep the Mac awake and connected. Check `completion.json`, `results/status.json`,
`execution.log`, and `spending.json` for status and costs.
