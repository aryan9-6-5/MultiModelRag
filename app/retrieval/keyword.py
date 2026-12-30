"""BM25 keyword search over chunk text (page text, OCR text, image captions).

CLIP reads at most 77 tokens and is weak on names, codes and numbers, which are
exactly what people ask documents about. BM25 is strong there and needs no model.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an and are as at be by did do does for from how in is it of on or that the this to was were what when where which who why with".split())
K1, B = 1.5, 0.75


def tokenize(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


class KeywordIndex:
    def __init__(self, docs: list[tuple[str, str]]):
        """`docs` is [(chunk_id, text), ...]."""
        self._docs = [(chunk_id, Counter(tokenize(text))) for chunk_id, text in docs]
        self._lengths = [sum(c.values()) for _, c in self._docs]
        self._average = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        self._df = Counter(word for _, counts in self._docs for word in counts)

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """Best matches first. Chunks sharing no word with the query are left out."""
        n, scored = len(self._docs), []
        words = set(tokenize(query))
        for (chunk_id, counts), length in zip(self._docs, self._lengths):
            score = 0.0
            for word in words & counts.keys():
                idf = math.log(1 + (n - self._df[word] + 0.5) / (self._df[word] + 0.5))
                tf = counts[word]
                score += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / self._average))
            if score > 0:
                scored.append((chunk_id, score))
        return sorted(scored, key=lambda pair: -pair[1])[:top_k]
