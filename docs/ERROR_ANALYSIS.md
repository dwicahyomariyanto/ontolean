# Error analysis

## OntoLean
No benign task failed offline. That is expected under an ideal planner and is **not** evidence of real-world accuracy.
The errors below are the ones we could find.

1. **Dangerous fast-path misroute (held-out probe, 1/18).** "What's the status of the *refund* for order O-…?" is
   compiled to an *order status* query: a confident, wrong answer with no LLM involved. Cause: the `order_status`
   rule fires on "status" + order ID and has no negative keywords. Fix (not applied, to keep the probe held-out):
   defer when the question mentions refund/return/payment; add a confidence threshold that defers on any unmatched
   noun. This is the main risk of the fast path, so the conservative number (no fast path, −96.0%) is reported too.
2. **Over-cautious deferral (eval set, 2/14 policy tasks).** "How long **do I have** to return…" matches the
   "my own data" pattern, and "how long do you keep my order records" matches no doc keyword. Both go to the planner,
   which redirects to the documents: correct, but 2 LLM calls instead of 1 (≈ +250 tokens each).
3. **Doc retrieval is lexical.** BM25 sentence retrieval found the evidence for 14/14 policy questions here, but the
   documents are small and the questions share vocabulary with them. Embedding or hybrid retrieval is the next step.
4. **Answers for planner/free-form paths are tables.** Free-form results are rendered as compact tables (0 tokens);
   readable, but less natural than an LLM-written answer. An optional cheap "phrase it" call is a configurable trade-off.

## Literature baselines (why they lost accuracy)
* **L1 tool retrieval (k=3: 55.5%, k=5: 67.2%).** Lexical retrieval over tool descriptions misses `search_products`
  for "how much does X cost" (0/12) and `list_orders_by_month` for revenue questions (0/10). The RAG-MCP paper uses
  embeddings; our lexical proxy is weaker, so treat L1 as a lower bound for that technique.
* **L3 compression (93.8%).** Keeping 50% of lines by query overlap dropped the ticket subject in every ticket task.
* **L4 semantic cache (81.2%).** TF-IDF similarity ≥ 0.85 matched questions that differ only in who asks or which
  ID they name: 24 answers were served to a different user (12 free-form such as "Which of my orders were cancelled?",
  7 recent-orders, 5 session turns where "status of order O-A" matched "status of order O-B"). Each is wrong *and* a
  privacy leak.
* **L5 combination (43.8%).** Errors compound: missed tools + dropped evidence + false cache hits.
* **B0 stuff-all.** 243,804 tokens per call exceeds a 200k context window, so every task fails.

## Threats to validity
Synthetic data and templated questions favour rule-based routing; the oracle hides planner errors; one tokenizer;
one domain. Mitigations: conservative no-fast-path number, held-out probe, live mode for real-model runs.
