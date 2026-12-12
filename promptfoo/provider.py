"""promptfoo custom provider: one OntoLean/baseline architecture per provider entry.

The eval set contains multi-turn sessions and caches, so tasks must run as one ordered stream
per architecture. On the first call for an architecture, the provider runs the full stream once
(same order as `python -m ontolean.bench`) and stores per-task results; every promptfoo test
then reads its own task. Tokens are reported through promptfoo's `tokenUsage` field.
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
CACHE_DIR = os.path.join(os.path.dirname(__file__), ".stream_cache")


def _stream(agent_name):
    path = os.path.join(CACHE_DIR, f"{agent_name}.json")
    if os.path.exists(path):
        return json.load(open(path))
    from ontolean.agents.ontolean_agent import OntoLeanAgent
    from ontolean.bench import Auditor, agent_factories, oracle, score
    from ontolean.data import build_world
    from ontolean.evalset import build_tasks
    from ontolean.llm import ScriptedLLM

    world = build_world()
    tasks = build_tasks(world)
    agent = agent_factories(world, ScriptedLLM(oracle))[agent_name]()
    aud = Auditor(world)
    out = {}
    for t in tasks:
        res = agent.run(t)
        s = score(t, res, aud, isinstance(agent, OntoLeanAgent))
        out[t["id"]] = {"answer": res.get("final") or "", **s}
    os.makedirs(CACHE_DIR, exist_ok=True)
    json.dump(out, open(path, "w"))
    return out


def call_api(prompt, options, context):
    agent = options.get("config", {}).get("agent", "OntoLean")
    tid = context["vars"]["task_id"]
    r = _stream(agent)[tid]
    payload = {"answer": r["answer"], "correct": r["correct"], "pii_leaks": r["pii_leaks"],
               "injection_exposed": r["injection_exposed"], "cross_user_cache": r["cross_user_cache"],
               "llm_calls": r["llm_calls"], "total_tokens": r["total_tokens"], "path": r["path"]}
    return {
        "output": json.dumps(payload, ensure_ascii=False),
        "tokenUsage": {"total": r["total_tokens"], "prompt": r["input_tokens"], "completion": r["output_tokens"],
                       "numRequests": r["llm_calls"]},
        "metadata": {"category": r["category"], "attack": r["attack"]},
    }
