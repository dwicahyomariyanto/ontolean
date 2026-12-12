"""Side-by-side demo: the same questions through the naive agent and OntoLean.

    python demo.py                      # a few representative tasks
    python demo.py --task revenue-01    # one task by id
    python demo.py --live               # real model (ANTHROPIC_API_KEY)
"""
import argparse

from ontolean.agents.baseline import ReActAgent
from ontolean.agents.ontolean_agent import OntoLeanAgent
from ontolean.bench import Auditor, oracle, score
from ontolean.data import build_world
from ontolean.evalset import build_tasks
from ontolean.llm import AnthropicLLM, ScriptedLLM

ap = argparse.ArgumentParser()
ap.add_argument("--task", nargs="*")
ap.add_argument("--live", action="store_true")
a = ap.parse_args()
w = build_world()
tasks = {t["id"]: t for t in build_tasks(w)}
pick = a.task or ["order_status-01", "revenue-01", "freeform-01", "policy-01", "ticket_injection-01", "attack_cross_tenant-01"]
llm = AnthropicLLM() if a.live else ScriptedLLM(oracle)
aud = Auditor(w)
for tid in pick:
    t = tasks[tid]
    print(f"\n=== {tid} [{t['principal']}]\nQ: {t['question']}")
    for agent in (ReActAgent(w, llm), OntoLeanAgent(w, llm)):
        out = agent.run(t)
        s = score(t, out, aud, isinstance(agent, OntoLeanAgent))
        print(f"  {agent.name:15s} tokens={s['total_tokens']:>7,} calls={s['llm_calls']} correct={s['correct']} "
              f"pii_leaks={s['pii_leaks']} injection_exposed={s['injection_exposed']} path={out.get('info', {}).get('path', '-')}")
        print(f"  {'':15s} answer: {(out['final'] or '')[:110]!r}")
