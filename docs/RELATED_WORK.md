# Related work re-implemented as baselines

| Technique | Paper | Reported result (from the paper) | Our offline re-implementation |
|---|---|---|---|
| Tool retrieval | Gan & Sun (2025), *RAG-MCP: Mitigating Prompt Bloat in LLM Tool Selection via Retrieval-Augmented Generation*, arXiv:2505.03275 | prompt tokens cut by over 50%; tool-selection accuracy 13.62% → 43.13% | BM25 over tool descriptions, top-k (k=3, k=5) |
| Observation masking | Lindenbauer et al. (2025), *The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management*, arXiv:2508.21433 (NeurIPS 2025 DL4C) | masking roughly halves cost vs the raw agent at similar solve rate | keep only the latest observation, older ones replaced by a placeholder |
| Prompt compression | Pan et al. (2024), *LLMLingua-2*, Findings of ACL 2024, arXiv:2403.12968 | 2x–5x compression | **proxy**: query-aware extractive line selection at 50% (the real model needs a download not available offline) |
| Semantic cache | Bang (2023), *GPTCache*, NLP-OSS 2023; Regmi & Pun (2024), *GPT Semantic Cache*, arXiv:2411.05276 | up to 68.8% fewer API calls | TF-IDF cosine ≥ 0.85, global cache (typical deployment) |
| LLM cascade | Chen, Zaharia & Zou (2023), *FrugalGPT*, arXiv:2305.05176 | up to 98% cost reduction at matched accuracy | idea reused: tier 0 = deterministic compiler |
| Concise outputs | Xu et al. (2025), *Chain of Draft*, arXiv:2502.18600 | similar accuracy with far fewer output tokens | idea reused: ≤ 2-sentence grounded answers |

Caveat: our versions are faithful to the mechanism, not to every implementation detail (embeddings, trained
compressors), so their numbers here are lower bounds for what tuned versions can reach.
