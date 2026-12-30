"""Ties retrieval evidence to prompt construction to the LLM call, and logs the
generation event to DuckDB (latency, tokens, success/failure) for monitoring."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Optional

from app.database.db import Database
from app.generation.llm_client import GenerationError, OllamaClient, get_llm_client
from app.generation.prompt import build_prompt
from app.retrieval.retriever import RetrievalResult


@dataclass
class GenerationResponse:
    answer: str
    evidence: list[RetrievalResult]
    model: str
    latency_ms: float
    success: bool
    error: Optional[str] = None
    cited: list[int] = field(default_factory=list)  # evidence numbers the answer cites
    invalid_citations: list[int] = field(default_factory=list)  # cited, but no such evidence


def check_citations(answer: str, n_evidence: int) -> tuple[list[int], list[int]]:
    """(numbers that point at real evidence, numbers that do not). This checks that a
    citation exists, not that the evidence supports the sentence."""
    numbers = sorted({int(n) for group in re.findall(r"\[([^\]]*)\]", answer) for n in re.findall(r"\bE(\d+)\b", group)})
    return [n for n in numbers if 1 <= n <= n_evidence], [n for n in numbers if not 1 <= n <= n_evidence]


def generate_answer(
    query: str,
    evidence: list[RetrievalResult],
    db: Optional[Database] = None,
    query_id: Optional[str] = None,
    client: Optional[OllamaClient] = None,
) -> GenerationResponse:
    client = client or get_llm_client()
    prompt = build_prompt(query, evidence)

    start = time.perf_counter()
    try:
        result = client.generate(prompt)
        latency_ms = (time.perf_counter() - start) * 1000
        cited, invalid = check_citations(result["text"], len(evidence))
        response = GenerationResponse(
            answer=result["text"], evidence=evidence, model=result["model"],
            latency_ms=latency_ms, success=True, cited=cited, invalid_citations=invalid,
        )
        if db:
            db.log_generation(
                query_id=query_id, model=result["model"], latency_ms=latency_ms,
                prompt_tokens=result.get("prompt_tokens"), completion_tokens=result.get("completion_tokens"),
                success=True,
            )
        return response
    except GenerationError as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        if db:
            db.log_generation(
                query_id=query_id, model=client.model, latency_ms=latency_ms,
                prompt_tokens=None, completion_tokens=None, success=False, error=str(exc),
            )
        return GenerationResponse(
            answer="", evidence=evidence, model=client.model, latency_ms=latency_ms,
            success=False, error=str(exc),
        )
