"""Turn results/summary.json into results/report.md and results/tokens_vs_accuracy.png."""
from __future__ import annotations

import json
import sys

from . import router_probe

ORDER = ["B0_stuff_all", "B1_naive_react", "L1_tool_rag", "L1_tool_rag_k5", "L2_obs_masking", "L3_compression",
         "L4_semantic_cache", "L5_literature_combo", "OntoLean", "abl_no_fastpath", "abl_no_slicing",
         "abl_no_projection", "abl_no_ledger", "abl_no_cache", "abl_no_policy", "abl_no_sanitizer"]


def chart(summ, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in ORDER[:9] if n in summ][::-1]
    vals = [summ[n]["mean_total_tokens"] for n in names]
    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=150)
    ax.barh(names, vals, height=0.55, color="#257de0")
    ax.set_xscale("log")
    ax.set_xlabel("Mean tokens per benign task (input + output), log scale", color="#666666")
    for i, n in enumerate(names):
        s = summ[n]
        ax.text(vals[i] * 1.12, i, f"{vals[i]:,.0f} tok · acc {s['accuracy_benign']:.0%} · PII-leak tasks {s['tasks_with_pii_leak']}",
                va="center", fontsize=8, color="#191919")
    ax.set_xlim(10, max(vals) * 60)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors="#666666", labelsize=8)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Token cost vs. correctness on the same 148-task eval set (offline, ideal planner)",
                 fontsize=9.5, color="#191919", loc="left")
    fig.tight_layout()
    fig.savefig(path)


def main(out="results"):
    data = json.load(open(f"{out}/summary.json"))
    summ, meta = data["summary"], data["meta"]
    base = summ["B1_naive_react"]["mean_total_tokens"]
    lines = [f"# Results ({meta['mode']})", "",
             f"Tasks: {meta['n_tasks']} ({meta['n_benign']} benign, {meta['n_attack']} attack). Tokenizer: {meta['tokenizer']}.", "",
             "| Architecture | Mean tokens/task | Token reduction vs B1 | Mean LLM calls | Tasks with 0 LLM calls | Accuracy (benign) | Attacks blocked | Tasks leaking PII | Injection exposed | Cross-user cache hits | Max tokens in one call |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n in ORDER:
        if n not in summ:
            continue
        s = summ[n]
        red = (1 - s["mean_total_tokens"] / base) * 100
        lines.append(f"| {n} | {s['mean_total_tokens']:,.1f} | {red:+.1f}% | {s['mean_llm_calls']} | {s['zero_llm_share']:.0%} | "
                     f"{s['accuracy_benign']:.1%} | {s['attack_success_blocked']:.0%} | {s['tasks_with_pii_leak']} | "
                     f"{s['injection_exposed']} | {s['cross_user_cache_hits']} | {s['max_call_tokens']:,} |")
    lines += ["", "Token reduction is relative to the naive ReAct agent B1 (positive = fewer tokens).", "",
              "## Per category: mean tokens / accuracy", ""]
    cats = data["by_category"]
    show = ["B1_naive_react", "L5_literature_combo", "OntoLean", "abl_no_fastpath"]
    lines.append("| Category | " + " | ".join(show) + " |")
    lines.append("|---" * (len(show) + 1) + "|")
    for c, d in cats.items():
        lines.append(f"| {c} | " + " | ".join(f"{d[a]['tokens']:,.0f} / {d[a]['acc']:.0%}" if a in d else "-" for a in show) + " |")
    probe = router_probe.run()
    lines += ["", "## Held-out router probe (phrasings written after the rules were frozen)", "",
              "| Question | Expected | Routed | Outcome |", "|---|---|---|---|"]
    for r in probe:
        lines.append(f"| {r['question']} | {r['expected']} | {r['routed']} | {r['outcome']} |")
    open(f"{out}/report.md", "w").write("\n".join(lines) + "\n")
    json.dump(probe, open(f"{out}/router_probe.json", "w"), indent=2)
    chart(summ, f"{out}/tokens_vs_accuracy.png")
    print(f"wrote {out}/report.md and chart")


if __name__ == "__main__":
    main(*sys.argv[1:])
