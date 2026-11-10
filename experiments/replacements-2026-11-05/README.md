# Replacement benchmark — November 5, 2026

This revision retains the 465 successful Claude Opus 5.5, GPT-6.1 Sol and Gemini
4 Argon cells and replaces the four paused models with:

- `deepseek/deepseek-v4.1-flash-1017`: DeepSeek provider, reasoning none, 8,192-token limit.
- `z-ai/glm-5.3-flash`: Z.ai provider, reasoning low, 16,384-token limit.
- `moonshotai/kimi-k3.1-pro`: MoonshotAI provider, reasoning none, 8,192-token limit.

There are 150 new cells per model, 450 new calls, and 915 cells in the revised
six-model matrix. Prompts, data, anchors, repeats and scoring match the parent
campaign. The original runs, failures, results and manifest remain unchanged.
The old Nemotron/DeepSeek partial results are archived in the parent campaign;
they are not relabeled as results from replacements. Qwen and Gemma remain paused.

Three predefined cells per new model (PDD, collected phone, PDD off-grid;
zero anchors, first repeat) are run first as validation. Valid responses count
as their planned cells. Selection is based on completion and format, never
prediction accuracy. There are no automatic provider or model substitutions.

The ledger carries all previous spending, including failed requests and smoke
tests. The $22.95 authorization remains cumulative; the runner additionally
retains the earlier, stricter $17.2810980104 ceiling and honors any smaller current
key allowance. Peak advertised prices are reserved before each call. No budget
resets occur when changing models. Final billing depends on provider-reported costs.

`runner.py` is an isolated snapshot of the parent campaign runner with the new
matrix preparation, route-specific token limits, and one request in flight per
model. A first failure pauses that model persistently, including on restart.
Successful cells are reused. Both campaign locks prevent simultaneous old/new runs.
Inference settings differ across models and do not imply equal compute budgets.

`background.py` runs the remaining calls once, generates combined tables/figures,
and requests a macOS notification. It does not trigger an assistant turn or
schedule another run. `completion.json`, `results/status.json`, `execution.log`
and `spending.json` provide the durable status. Keep the Mac awake and online.
