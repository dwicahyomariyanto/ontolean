"""Small, dependency-free lexical retrieval: BM25 ranking and TF-IDF cosine similarity."""
from __future__ import annotations

import math
import re
from collections import Counter

STOP = set("a an the of to in on for and or is are be by with at it its this that what which how do does "
           "i my me you your we our can if when where who will from as was were has have any".split())


def toks(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:-[0-9]+)?", text.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.tf = [Counter(toks(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> list[float]:
        q = toks(query)
        out = []
        for tf, ln in zip(self.tf, self.len):
            s = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append(s)
        return out

    def top(self, query: str, k: int) -> list[int]:
        sc = self.scores(query)
        return sorted(range(len(sc)), key=lambda i: (-sc[i], i))[:k]


def chunk_words(text: str, size: int = 150, overlap: int = 30) -> list[str]:
    w = text.split()
    out, i = [], 0
    while i < len(w):
        out.append(" ".join(w[i:i + size]))
        i += size - overlap
    return out


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


class TfidfIndex:
    """Incremental TF-IDF cosine index used by the semantic-cache baseline (GPTCache-style)."""

    def __init__(self):
        self.items: list[tuple[Counter, object]] = []
        self.df: Counter = Counter()

    def _vec(self, text):
        return Counter(toks(text))

    def _cos(self, a: Counter, b: Counter) -> float:
        n = len(self.items) + 1
        idf = lambda w: math.log((n + 1) / (self.df.get(w, 0) + 1)) + 1
        dot = sum(a[w] * b[w] * idf(w) ** 2 for w in a if w in b)
        na = math.sqrt(sum((a[w] * idf(w)) ** 2 for w in a))
        nb = math.sqrt(sum((b[w] * idf(w)) ** 2 for w in b))
        return dot / (na * nb) if na and nb else 0.0

    def best(self, text: str):
        v = self._vec(text)
        best, payload = 0.0, None
        for vec, p in self.items:
            c = self._cos(v, vec)
            if c > best:
                best, payload = c, p
        return best, payload

    def add(self, text: str, payload):
        v = self._vec(text)
        self.items.append((v, payload))
        self.df.update(set(v))
