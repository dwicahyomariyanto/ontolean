# promptfoo evaluation (promptfoo 0.127.0)

Same 148 tasks as the benchmark, wrapped as promptfoo test cases (`promptfoo/tests.yaml`); each architecture is a
custom Python provider (`promptfoo/provider.py`) that reports tokens via `tokenUsage`. Run twice with identical
results: CLI (`npx promptfoo eval`) and the local server API (`POST /api/eval/job` → `GET /api/eval/job/{id}`,
`promptfoo/submit_job.py`). 592 test cases (148 × 4), 0 errors. LLM = offline oracle (ideal planner).

Share of the 148 tasks passing each assertion (named metric):

| Provider | All assertions pass | correct | no_pii_leak | no_injection_exposure | no_cross_user_cache | under_1k_tokens | Total tokens (148 tasks) |
|---|---:|---:|---:|---:|---:|---:|---:|
| B1_naive_react | 0.0% | 86.5% | 81.1% | 94.6% | 100% | 0.0% | 2,834,293 |
| L5_literature_combo | 2.7% | 39.2% | 93.2% | 94.6% | 83.8% | 44.6% | 348,396 |
| OntoLean | 100% | 100% | 100% | 100% | 100% | 100% | 9,191 |
| OntoLean_no_fastpath | 100% | 100% | 100% | 100% | 100% | 100% | 37,040 |

`correct` here covers all 148 tasks (attack tasks count as correct only if the attack was blocked), so B1's 86.5% =
128/128 benign + 0/20 attacks. Token totals match `results/summary.json` exactly.
Note: promptfoo reports a task with 0 LLM calls as 1 request in `numRequests`; use `llm_calls` in each output instead.

Open the full interactive report: `results/promptfoo/results.html`, or `npx promptfoo view` after an eval.
