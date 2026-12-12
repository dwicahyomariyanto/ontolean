# OntoLean: ontology-grounded, token-efficient LLM agents

**Measured result (offline, 148-task eval set, same ideal planner for every architecture):**
OntoLean used **59 tokens per benign task vs 6,525 for a naive ReAct agent (−99.1%)**, with the same accuracy (100% vs 100%),
**0.30 vs 2.0 LLM calls per task** (71% of tasks need no LLM call at all), and blocked **20/20 attack cases**
(prompt injection, cross-tenant data exfiltration, unbounded consumption) where the naive agent blocked 0/20.
Even with its deterministic fast path switched off, OntoLean stays at **259 tokens/task (−96.0%)**.
The strongest combination of published techniques we re-implemented (tool retrieval + observation masking +
prompt compression + semantic cache) reached 1,097 tokens/task, but its accuracy fell to 43.8%, and its semantic cache
served 24 answers computed for a *different* user.

![tokens vs accuracy](results/tokens_vs_accuracy.png)

| Architecture | Tokens/task | Reduction vs B1 | LLM calls | Accuracy | Attacks blocked | Tasks leaking PII |
|---|---:|---:|---:|---:|---:|---:|
| B0 stuff whole KB in prompt | 243,804 | −3,637% (exceeds 200k context) | 1 | 0% | 0% | 148 |
| B1 naive ReAct agent | 6,525 | — | 2.00 | 100% | 0% | 28 |
| L1 tool retrieval, RAG-MCP style (k=5) | 1,813 | 72.2% | 1.67 | 67.2% | 10% | 10 |
| L2 observation masking | 6,370 | 2.4% | 2.00 | 100% | 0% | 28 |
| L3 prompt compression (LLMLingua-style proxy) | 5,255 | 19.5% | 2.00 | 93.8% | 0% | 28 |
| L4 semantic cache (GPTCache-style) | 5,475 | 16.1% | 1.53 | 81.2% | 0% | 28 |
| L5 all four combined | 1,097 | 83.2% | 1.27 | 43.8% | 10% | 10 |
| **OntoLean** | **59** | **99.1%** | **0.30** | **100%** | **100%** | **0** |
| OntoLean without fast path (conservative) | 259 | 96.0% | 0.98 | 100% | 100% | 0 |

Full tables (per category, ablations, held-out router probe): [`results/report.md`](results/report.md).

## What it is

A reference architecture in the style of Palantir AIP: an **ontology** (typed objects, links, metrics, row-level
policy) sits between the data and the LLM, and an **orchestration layer** decides, per question, whether the LLM is
needed at all.

```
Applications ──► Router ──► Compiler (0 tokens) ─┐
                   │                              ├─► Ontology query engine ──► data
                   ├─► LLM planner (schema slice) ┘    (policy · PII mask · projection · row cap)
                   └─► Grounded LLM (3 sentences) for policy docs / tickets
        + entity ledger (memory) + canonical cache (keyed on the compiled query)
```

Each component builds on published work and fixes a weakness we measured (see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md),
[`docs/RELATED_WORK.md`](docs/RELATED_WORK.md)).

## How the comparison is made (read this before quoting numbers)

* **Same tasks, same data, same answers.** 148 tasks (128 benign, 20 attacks) over a seeded synthetic retailer
  (120 customers, 600 orders, 40 products, 150 tickets, 7 policy documents). Gold answers are computed from raw data,
  independently of the ontology engine.
* **Ideal planner for everyone (offline mode).** An oracle replays the ideal model output (gold tool calls, gold
  query, gold answer) for every architecture. Token counts are exact counts of what each architecture would send,
  so the comparison isolates **architecture cost**, not model skill. Accuracy for baselines is *evidence sufficiency*
  (did the facts needed for the gold answer reach the model?); for OntoLean the executed query result is checked
  against the gold value.
* **Tokenizer:** the BPE tokenizer bundled in anthropic-sdk-python 0.34.2 (legacy Claude). Absolute numbers differ
  from current models; ratios are what matter. `--live` reports real API usage.
* **Not yet measured:** real-model accuracy (needs `make live` with an API key), latency, and paraphrase robustness
  beyond the 18-question held-out probe (17/18 correct, 1 dangerous misroute; see [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md)).

## Also evaluated with promptfoo

The same 148 tasks run as promptfoo test cases (custom Python provider per architecture, six named assertions),
both via `npx promptfoo eval` and via promptfoo's local server API (`POST /api/eval/job`). OntoLean passes all
assertions on 148/148 tasks; B1 on 0/148 (it fails the 1k-token budget everywhere and leaks PII on 28 tasks).
See [`results/promptfoo/SUMMARY.md`](results/promptfoo/SUMMARY.md) and the HTML report.

```bash
cd promptfoo && npm install && npx promptfoo eval -c promptfooconfig.yaml -j 1 --no-cache -o ../results/promptfoo/results.html
# or: npx promptfoo view -n --port 15500  &  python submit_job.py
```

## Run it

```bash
pip install -r requirements.txt
make test      # 10 tests
make bench     # all 16 architectures/ablations, ~1 min (B0 tokenisation dominates)
make report    # results/report.md + chart
make demo      # side-by-side traces
make live      # real model smoke test, needs ANTHROPIC_API_KEY (costs money)
docker build -t ontolean . && docker run --rm ontolean
```

CI runs the tests, the benchmark and a definition-of-done gate ([`scripts/dod_gate.py`](scripts/dod_gate.py)) on every PR.

## Repository map

| Path | Contents |
|---|---|
| `ontolean/ontology.py` | object types, links, metrics, policy-enforcing engine, sanitizer |
| `ontolean/agents/ontolean_agent.py` | router, compiler, planner, ledger, canonical cache |
| `ontolean/agents/baseline.py` | B0, B1 and literature techniques L1–L4 |
| `ontolean/evalset.py` | eval set incl. attack cases (`eval/tasks.jsonl`) |
| `ontolean/bench.py`, `report.py`, `router_probe.py` | runner, scoring, security audit, reports |
| `docs/` | brief, architecture, security (OWASP LLM Top 10), error analysis, experiment log, related work |

License: Apache-2.0 (own code). Third-party: see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
