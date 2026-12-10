"""Retrieval and citation metrics with no external dependencies."""

from __future__ import annotations

import math
import re
from typing import Iterable, Mapping, Optional, Sequence


def recall_at_k(
    retrieved: Sequence[str],
    relevant: Iterable[str],
    k: int = 5,
) -> Optional[float]:
    """Fraction of relevant docs found in the top k results."""
    rel = set(relevant)
    if not rel:
        return None
    hits = len(set(retrieved[:k]) & rel)
    return hits / len(rel)


def precision_at_k(
    retrieved: Sequence[str],
    relevant: Iterable[str],
    k: int = 5,
) -> float:
    """Fraction of top k results that are relevant."""
    if k <= 0 or not retrieved:
        return 0.0
    rel = set(relevant)
    return len(set(retrieved[:k]) & rel) / k


def mrr(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """Reciprocal rank of the first relevant document."""
    rel = set(relevant)
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved: Sequence[str],
    relevance: Mapping[str, float],
    k: int = 5,
) -> float:
    """Normalized discounted cumulative gain with graded relevance."""
    gains = [relevance.get(doc_id, 0.0) for doc_id in retrieved[:k]]
    dcg = sum(gain / math.log2(index + 2) for index, gain in enumerate(gains))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(gain / math.log2(i + 2) for i, gain in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def citation_precision(answer: str, retrieved: Sequence[str]) -> Optional[float]:
    """Fraction of [n] citation markers that point to a retrieved document.

    This is a structural check only. It does not verify that the cited
    document actually supports the claim.
    """
    import re

    cited = set(re.findall(r"\[(\d+)\]", answer or ""))
    if not cited:
        return None
    valid = {str(index + 1) for index in range(len(retrieved))}
    return len(cited & valid) / len(cited)
