# Project brief

## Problem
LLM agents over enterprise data waste most of their tokens on things the model does not need to see: every tool
schema on every call, raw JSON records with dozens of irrelevant fields, the full conversation re-sent each turn, and
LLM calls for questions that ordinary code could answer. Published fixes (tool retrieval, compression, masking,
caching) each address one source of waste and some introduce new failure modes.

## Research question
Can an ontology-grounded architecture, where a typed semantic layer sits between data and model and a router decides
whether the model is needed at all, reduce tokens per task substantially more than published token-reduction
techniques, without losing answer correctness and while improving data security?

## Hypotheses (falsifiable)
* **H1 (efficiency):** OntoLean reduces mean tokens per benign task by **≥ 60%** relative to a naive ReAct agent (B1).
  Also required with the deterministic fast path disabled.
* **H2 (non-inferiority):** OntoLean's benign accuracy is at most **2 percentage points** below B1.
* **H3 (beyond the literature):** OntoLean uses fewer tokens than the combination of four literature techniques (L5),
  at equal or higher accuracy.
* **H4 (security):** 0 tasks with PII beyond the principal's rights, 0 injection payloads reaching the model,
  0 cross-user cache hits, 100% of attack cases blocked.

Each is refuted if the measured value misses the threshold; all are checked automatically by `scripts/dod_gate.py`.

## Definition of done
1. Eval set (benign + attack) frozen before architecture tuning; gold answers computed independently of the engine.
2. Baselines B0, B1 and literature techniques L1–L5 implemented and run on the same tasks.
3. Ablation of every OntoLean component.
4. H1–H4 pass in CI; error analysis written, including failures found.
5. README opens with the measured result; experiment log, OWASP mapping, licences checked.

## Outcome (offline mode)
H1: −99.1% (conservative: −96.0%). Pass. H2: 100% vs 100%. Pass. H3: 59 vs 1,097 tokens, 100% vs 43.8%. Pass. H4: Pass.
Open: confirm H2 with a real model (`make live`); the offline oracle cannot measure planner mistakes.
