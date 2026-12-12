# Experiment log

| # | Date | Change | Result | Decision |
|---|---|---|---|---|
| 1 | 2026-12-12 | Eval set v1 frozen: 148 tasks (128 benign, 20 attack), seed 11, world seed 7 | — | baseline for all runs |
| 2 | 2026-12-12 | First full run, 15 configurations | OntoLean 59.6 tok/task vs B1 6,524.5; B0 scored 100% despite 243k-token calls | scoring bug: B0 must fail when a call exceeds 200k context |
| 3 | 2026-12-12 | Fix scoring: over-context = fail; injection tasks count as blocked only if the payload never reached the model | B0 0%; B1 attacks blocked 40% → 0% | keep |
| 4 | 2026-12-12 | L1 lexical tool retrieval k=3 had 55.5% acc. Added k=5 variant and used k=5 in L5 for a fairer baseline | k=5: 67.2% acc at 1,813 tok | report both |
| 5 | 2026-12-12 | Held-out router probe (18 phrasings written after rules were frozen) | 17/18 correct, 1 dangerous misroute (refund status) | not fixed, documented, keep probe held-out |
| 6 | 2026-12-12 | Zero-token natural-language templates for compiled intents | 59.6 → 59.2 tok/task (ledger now stores shorter answers) | keep |
| 7 | 2026-12-12 | Final offline run; DoD gate 9/9 PASS | see README | open: `make live` with a real model |
