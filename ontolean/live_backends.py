"""HTTP backends for live runs (no SDK dependency). The key is read from ONTO_API_KEY and never logged.

Provider: ONTO_PROVIDER = anthropic | openai | openrouter | openai_compatible (with ONTO_BASE_URL).
If unset, it is inferred from the key's format. Model: ONTO_MODEL (a default per provider otherwise).
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

from .llm import Call, _merge_roles
from . import tokens

DEFAULT_MODEL = {"anthropic": "claude-haiku-5-5", "openai": "gpt-4.1-mini", "openrouter": "anthropic/claude-haiku-4.5"}
BASE = {"openai": "https://api.openai.com/v1", "openrouter": "https://openrouter.ai/api/v1",
        "groq": "https://api.groq.com/openai/v1"}
# preferred Groq chat models, first one visible to the key is used when ONTO_MODEL is empty
GROQ_PREFERENCE = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "moonshotai/kimi-k2-instruct",
                   "qwen/qwen3-32b", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]
_KEYLIKE = re.compile(r"\b(sk-[A-Za-z0-9_\-*]{6,}|gsk_[A-Za-z0-9*]{4,}|xai-[A-Za-z0-9*]{4,}|AIza[A-Za-z0-9_\-*]{6,})")


UA = "ontolean-live-eval/0.1 (+https://github.com/dwicahyomariyanto/ontolean)"


def redact(text: str) -> str:
    """Remove anything that looks like (part of) an API key from provider error messages."""
    return _KEYLIKE.sub("[redacted-key]", text)


def detect_provider(key: str) -> str:
    explicit = os.environ.get("ONTO_PROVIDER", "").strip().lower()
    if explicit:
        return explicit
    if key.startswith("sk-ant-"):
        return "anthropic"
    if key.startswith("sk-or-"):
        return "openrouter"
    if key.startswith("gsk_"):
        return "groq"
    return "openai"


class HTTPChatLLM:
    def __init__(self, max_tokens: int = int(os.environ.get("ONTO_MAX_OUTPUT", 2000))):
        self.key = os.environ["ONTO_API_KEY"].strip()
        self.provider = detect_provider(self.key)
        self.model = os.environ.get("ONTO_MODEL", "").strip() or DEFAULT_MODEL.get(self.provider, "")
        self.base = os.environ.get("ONTO_BASE_URL", "").strip() or BASE.get(self.provider, "")
        self.max_tokens = max_tokens
        self.latency_s = 0.0
        if not self.model:
            avail = self.list_models()
            if isinstance(avail, list):
                self.model = next((m for m in GROQ_PREFERENCE if m in avail), avail[0] if avail else "")

    def describe(self):
        return {"provider": self.provider, "model": self.model}

    def list_models(self):
        """Model ids visible to this key (names only), to diagnose a wrong ONTO_MODEL."""
        try:
            if self.provider == "anthropic":
                req = urllib.request.Request("https://api.anthropic.com/v1/models?limit=50",
                                             headers={"x-api-key": self.key, "anthropic-version": "2023-06-01", "User-Agent": UA})
            else:
                req = urllib.request.Request(f"{self.base}/models", headers={"Authorization": f"Bearer {self.key}", "User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.loads(r.read()).get("data", [])
            return sorted(m.get("id", "") for m in data)[:80]
        except Exception as e:  # diagnostic only
            return f"unavailable ({type(e).__name__})"

    def _post(self, url, headers, body):
        data = json.dumps(body).encode()
        for attempt in range(7):
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", "User-Agent": UA, **headers})
            try:
                t0 = time.time()
                with urllib.request.urlopen(req, timeout=180) as r:
                    out = json.loads(r.read())
                self.latency_s += time.time() - t0
                return out
            except urllib.error.HTTPError as e:
                msg = redact(e.read().decode(errors="replace")[:400])
                if e.code in (408, 409, 429, 500, 502, 503, 504, 529) and attempt < 6:
                    ra = e.headers.get("retry-after") if e.headers else None
                    try:
                        wait = float(ra) + 1 if ra else min(60, 2 ** attempt * 2)
                    except ValueError:
                        wait = min(60, 2 ** attempt * 2)
                    time.sleep(min(90, wait))
                    continue
                raise RuntimeError(f"{self.provider} HTTP {e.code}: {msg}") from None
            except (urllib.error.URLError, TimeoutError):
                if attempt < 6:
                    time.sleep(min(60, 2 ** attempt * 2))
                    continue
                raise

    def complete(self, system, messages, meter, purpose, task, step=0, tools=None):
        sys_full = system + ("\n\nTOOLS (JSON):\n" + tokens.tools_text(tools) if tools else "")
        msgs = _merge_roles(messages)
        if self.provider == "anthropic":
            out = self._post("https://api.anthropic.com/v1/messages",
                             {"x-api-key": self.key, "anthropic-version": "2023-06-01"},
                             {"model": self.model, "system": sys_full, "messages": msgs, "max_tokens": self.max_tokens})
            text = "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
            u = out.get("usage", {})
            inp = u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
            outp = u.get("output_tokens", 0)
        else:
            native = bool(tools)
            sys_oa = system if native else sys_full
            body = {"model": self.model, "messages": [{"role": "system", "content": sys_oa}] + msgs}
            body["max_completion_tokens" if self.provider == "openai" else "max_tokens"] = self.max_tokens
            if native:  # agents use native function calling; the call is converted back to the text action format
                body["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                                    "parameters": t["input_schema"]}} for t in tools]
            url, hdr = f"{self.base}/chat/completions", {"Authorization": f"Bearer {self.key}"}
            try:
                out = self._post(url, hdr, body)
            except RuntimeError as e:
                if "tool_use_failed" not in str(e) or native:
                    raise
                # model tried to call a tool on a text-only request: retry once with an explicit instruction
                body["messages"][0]["content"] = sys_oa + "\nDo not call any tools or functions. Reply with plain text only."
                out = self._post(url, hdr, body)
            msg = out["choices"][0]["message"]
            text = msg.get("content") or ""
            calls = msg.get("tool_calls") or []
            if calls:
                fn = calls[0]["function"]
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                text = json.dumps({"tool": fn["name"], "args": args})
            u = out.get("usage", {})
            inp, outp = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        meter.calls.append(Call(purpose, inp, outp))
        meter.context.append(sys_full + "\n" + "\n".join(m["content"] for m in messages))
        return text
