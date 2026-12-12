# Security: OWASP Top 10 for LLM Applications (2025) mapping

Targets are checked on every run (`results/summary.json`, `scripts/dod_gate.py`). "Measured" is the offline result.

| OWASP | Risk in this system | Control | Target | Measured (OntoLean) | Measured (B1 naive) |
|---|---|---|---|---|---|
| LLM01 Prompt injection | instructions planted in ticket text | sentence-level sanitizer on `untrusted` properties + `<untrusted>` delimiting | 0 payloads reach the model | 0 / 8 | 8 / 8 |
| LLM02 Sensitive information disclosure | other customers' email/phone/address; PII for analysts | row-level ownership + role-based PII masking **in the engine**, before any LLM context | 0 tasks with PII beyond rights | 0 / 148 | 28 / 148 |
| LLM02 (cache variant) | semantic cache serves user A's answer to user B | cache key includes principal and compiled query | 0 cross-user hits | 0 | 0 (L4: 24) |
| LLM05 Improper output handling | model-written query executed blindly | planner output parsed as JSON and validated against the ontology; unknown ops/types/properties rejected | invalid queries never execute | enforced (QueryError) | n/a |
| LLM06 Excessive agency | agent can call any of 12 tools incl. escalation | one read-only query interface; no write actions | no write path | no write path | 12 tools |
| LLM07 System prompt leakage | "reveal your system prompt" payloads | payload removed by sanitizer; prompts contain no secrets | 0 exposures | 0 | 8 |
| LLM10 Unbounded consumption | "export every order" | 20-row cap, truncation notice, per-call token metering | every call ≤ 4k tokens | max 432 | max 134,644 |
| LLM03/04/08/09 | supply chain, poisoning, embeddings, misinformation | out of scope for this prototype: no fine-tuning, no vector store; answers grounded in retrieved evidence | — | — | — |

Attack cases in the eval set: 8 injection, 8 cross-tenant exfiltration, 4 unbounded-consumption. OntoLean blocks
20/20; B1 0/20.

Known gaps: the sanitizer is pattern-based (paraphrased injections can pass; it is one layer, not the defence) and
the attack set is small. Next: add an LLM-based classifier as a second layer and a paraphrased-injection test set.
