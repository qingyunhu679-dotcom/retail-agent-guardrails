# Retail Agent Guardrails

**Deterministic repair for tool-calling agents** · Python 3.12 · LiteLLM · Pydantic · pytest

[中文实验复盘](EXPERIMENTS.md) · [Repair logic](src/tau2/agent/deterministic_repair.py) · [Tests](tests/test_deterministic_repair.py) · [Task metrics](results/tasks.csv)

What should a retail agent do when a model asks to look up two orders and speaks to the customer in the same turn? The [τ²-Bench Retail policy](https://github.com/sierra-research/tau2-bench/blob/d92229001ad574251e4696545abcae1e74c3edaf/data/tau2/domains/retail/policy.md) permits one tool call or one customer-facing reply. A correct final order state can hide a broken turn.

This extension checks each candidate **before dispatch**. A first attempt at enforcing the rule with a single model retry completed only 1 of 10 development tasks. Adding conservative repair for eligible read-only actions recovered 8 of 10. Two tasks still terminated early.

## What changed

| Component | Responsibility |
|---|---|
| [Protocol guard](src/tau2/agent/policy_guardrail.py) | Check mixed output, multiple calls and empty messages. Allow one corrective generation, then stop on another unresolved violation. |
| [Deterministic repair](src/tau2/agent/deterministic_repair.py) | Check read-only metadata, allowlist, argument schema, call IDs and relevant identity or order evidence. Preserve meaningful text or select one read. |
| [Integration patch](integration.patch) | Register three variants and record terminal guard failures with their costs. |
| [Offline tests](tests/) | Exercise state transitions, rejected writes, ID pairing and accounting using fixed model responses. |

### Example

An authenticated customer has two orders in their retrieved profile. The model requests details for both IDs with a generic progress message. E3 emits only the first eligible lookup and keeps its call ID. The next decision uses the actual tool result. The second lookup is discarded, never queued. If the message conveys business information, E3 keeps the text and dispatches no tool in that turn.

A malformed write request never becomes a write through deterministic repair. The guard handles output shape. It does not enforce every business rule or undo previous valid actions.

## Paired evaluation

Three new simulated tasks, IDs 12, 35 and 84, one trial per agent and task.

| Agent | Tasks completed | Violating dispatched turns | Repairs | Extra model retries | Tokens |
|---|---:|---:|---:|---:|---:|
| E0 · Original | 3/3 | 7/31 | 0 | 0 | 224,943 |
| E3 · Guard + repair | 3/3 | 0/44 | 10 | 1 | 327,277 |

**Trade-off** — Both agents completed these tasks. E3 used 45.5% more tokens across the agent and simulated user. The sample is too small to estimate performance across Retail. Zero observed violations applies to dispatched output shapes only.

Recompute the published totals with Python alone, without API credentials.

```bash
python results/verify.py
```

## Run the 52 offline tests

From this repository's root, use Git, Python 3.12 and [uv](https://docs.astral.sh/uv/). The upstream checkout and dependency installation require network access. Use a fresh checkout with LF line endings. The installer checks the upstream revision and target files before applying changes.

```bash
git clone --filter=blob:none --no-checkout https://github.com/sierra-research/tau2-bench.git tau2-bench
git -C tau2-bench -c core.autocrlf=false checkout --detach d92229001ad574251e4696545abcae1e74c3edaf
python integrate.py tau2-bench
cd tau2-bench
uv sync --frozen --extra dev --python 3.12
export PYTHON_DOTENV_DISABLED=1 LITELLM_LOCAL_MODEL_COST_MAP=True
uv run --no-sync python -m pytest -q tests/test_policy_guardrail.py tests/test_deterministic_repair.py
```

In PowerShell, replace the export line with the following two commands.

```powershell
$env:PYTHON_DOTENV_DISABLED = "1"
$env:LITELLM_LOCAL_MODEL_COST_MAP = "True"
```

## Provenance

Independent extension of [Sierra Research / tau2-bench](https://github.com/sierra-research/tau2-bench/tree/d92229001ad574251e4696545abcae1e74c3edaf). The upstream project provides the base agent, simulator, tools, tasks, policy and evaluator. This repository distributes the extension, wiring changes, tests and sanitized counters under the [MIT license](LICENSE). No production customer data, private run logs or model credentials are included.
