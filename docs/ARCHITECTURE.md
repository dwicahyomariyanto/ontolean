# Architecture

Layered in the style of Palantir AIP: data sources at the bottom, an ontology as the semantic core, an
orchestration layer that talks to the LLM only when needed, applications on top, and governance across all layers.

```mermaid
flowchart TB
  subgraph APP[Applications]
    A1[Support chat] --- A2[Analyst Q&A] --- A3[Benchmark / demo]
  end
  subgraph ORCH[Token-efficient orchestration]
    R[Router<br/>intent + IDs] --> C[Compiler<br/>0 LLM tokens]
    R --> P[LLM planner<br/>schema slice]
    R --> G[Grounded LLM<br/>3 sentences]
    L[Entity ledger] -.-> R
    K[Canonical cache<br/>key = compiled query] -.-> C
  end
  subgraph ONT[Ontology - semantic layer]
    O1[Object types<br/>Customer Order OrderLine Product Shipment Ticket]
    O2[Links + metrics<br/>revenue, units]
    O3[Query engine<br/>projection, row cap]
  end
  subgraph DATA[Data sources]
    D1[Orders + shipments] --- D2[Products] --- D3[Tickets - untrusted] --- D4[Policy docs - BM25]
  end
  GOV[Governance: row-level ACL · PII masking · sanitizer · row cap 20 · token meter · eval set]
  APP --> ORCH --> ONT --> DATA
  GOV -.- ORCH
  GOV -.- ONT
```

## Request flow
1. **Ledger** resolves references ("it", "that order") to entity IDs from earlier turns.
2. **Router** (rules, no model) extracts intent and IDs. Unknown or ambiguous phrasing → planner, never a guess.
3. **Compiler** turns a recognised intent into an ontology query. No LLM call.
4. **LLM planner** (only if needed) receives the query grammar plus the schema of the *relevant* object types only,
   and returns one JSON query. Queries are validated against the ontology before execution (unknown types/properties
   are rejected).
5. **Canonical cache**: key = (principal, compiled query). Two differently worded questions that compile to the same
   query share an answer; two similar sentences about different orders never do.
6. **Engine** applies row-level ownership, PII masking by role, projection to the requested properties, and a 20-row cap.
7. **Answer**: structured results are rendered by templates (0 output tokens). Policy questions get one LLM call with
   the 3 best BM25 sentences; ticket summaries get one call with the sanitized ticket inside `<untrusted>` tags.

## Where each component comes from, and what it changes

| Component | Builds on | Weakness of the original we addressed | Measured effect (ablation) |
|---|---|---|---|
| Router + compiler | FrugalGPT LLM cascade | cascade still starts with a model | removing it: 59 → 259 tokens/task |
| Schema slicing | RAG-MCP tool retrieval | lexical/semantic tool retrieval misses tools (L1: 55–67% acc.) | removing it: 259 → 379 tokens/task (planner path) |
| Projection + compact rows | LLMLingua(-2) compression | lossy; dropped ticket subjects (L3: 0% on tickets) | small here (62 vs 59), since few rows reach the model |
| Entity ledger | observation masking | masking loses entities needed for follow-ups | removing it: 59 → 76 tokens/task |
| Canonical cache | GPTCache / semantic cache | false hits across orders and users (L4: 24 cross-user hits) | removing it: 59 → 66 tokens/task, 0 false hits with it |
| Short grounded answers | Chain of Draft (concise outputs) | — | output ≤ 2 sentences |
| Policy + sanitizer | OWASP LLM01/02 guidance | prompt-level rules do not stop data entering context | removing policy: 6 PII leaks; removing sanitizer: 8 injections exposed |
