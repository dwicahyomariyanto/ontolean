"""LLM backends with one interface.

ScriptedLLM  - offline oracle. It replays the *ideal* model output for each request (gold tool
               calls, gold DSL query, gold answer) and counts tokens of exactly what the
               architecture would send. This isolates the cost of the architecture from model
               behaviour: every architecture gets the same perfect planner.
AnthropicLLM - live mode: the same prompts go to the Messages API; token counts come from
               the API's `usage` field.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from . import tokens


@dataclass
class Call:
    purpose: str
    input_tokens: int
    output_tokens: int


@dataclass
class Meter:
    calls: list[Call] = field(default_factory=list)
    context: list[str] = field(default_factory=list)  # every string sent to the model (security audit)

    @property
    def input_tokens(self):
        return sum(c.input_tokens for c in self.calls)

    @property
    def output_tokens(self):
        return sum(c.output_tokens for c in self.calls)


class ScriptedLLM:
    def __init__(self, oracle):
        self.oracle = oracle  # oracle(purpose, task, step) -> str

    def complete(self, system, messages, meter: Meter, purpose: str, task: dict, step: int = 0, tools=None):
        text = self.oracle(purpose, task, step)
        meter.calls.append(Call(purpose, tokens.count_request(system, messages, tools), tokens.count(text)))
        meter.context.append(system + "\n" + tokens.tools_text(tools) + "\n" + "\n".join(m["content"] for m in messages))
        return text


class AnthropicLLM:
    def __init__(self, model: str | None = None, client=None, max_tokens: int = 600):
        self.model = model or os.environ.get("ONTOLEAN_MODEL", "claude-haiku-5-5")
        if client is None:
            import anthropic  # pragma: no cover - only in live mode

            client = anthropic.Anthropic()
        self.client = client
        self.max_tokens = max_tokens

    def complete(self, system, messages, meter: Meter, purpose: str, task: dict, step: int = 0, tools=None):
        sys_full = system + ("\n\nTOOLS (JSON):\n" + tokens.tools_text(tools) if tools else "")
        msgs = _merge_roles(messages)
        resp = self.client.messages.create(model=self.model, system=sys_full, messages=msgs,
                                           max_tokens=self.max_tokens)
        text = "".join(getattr(b, "text", "") for b in resp.content)
        meter.calls.append(Call(purpose, resp.usage.input_tokens, resp.usage.output_tokens))
        meter.context.append(sys_full + "\n" + "\n".join(m["content"] for m in messages))
        return text


def _merge_roles(messages):
    """The Messages API needs alternating roles starting with 'user'."""
    out = []
    for m in messages:
        if out and out[-1]["role"] == m["role"]:
            out[-1] = {"role": m["role"], "content": out[-1]["content"] + "\n\n" + m["content"]}
        else:
            out.append({"role": m["role"], "content": m["content"]})  # API accepts only role + content
    if out and out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": "(conversation start)"})
    return out
