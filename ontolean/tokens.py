"""Exact, offline token counting.

Uses the BPE tokenizer that shipped inside anthropic-sdk-python 0.34.2 (MIT, see
THIRD_PARTY_NOTICES.md). It is a legacy Claude tokenizer: absolute counts differ from
current Claude models, but every architecture is counted with the same tokenizer, so
relative comparisons are valid. Live mode (`--live`) reports the API's own usage numbers.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

_ASSET = os.path.join(os.path.dirname(__file__), "assets", "claude_legacy_tokenizer.json")
TOKENIZER_NAME = "claude-legacy-bpe (anthropic-sdk 0.34.2)"
MESSAGE_OVERHEAD = 4  # role marker + separators per message, applied to every architecture


@lru_cache(maxsize=1)
def _tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(_ASSET)


@lru_cache(maxsize=200_000)
def count(text: str) -> int:
    if not text:
        return 0
    return len(_tokenizer().encode(text).ids)


def tools_text(tools: list[dict] | None) -> str:
    return json.dumps(tools, indent=1) if tools else ""


def count_request(system: str, messages: list[dict], tools: list[dict] | None = None) -> int:
    """Input tokens of one LLM request = system + tool schemas + every message."""
    n = count(system) + count(tools_text(tools))
    for m in messages:
        n += count(m["content"]) + MESSAGE_OVERHEAD
    return n
