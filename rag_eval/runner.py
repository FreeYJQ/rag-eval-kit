"""Evaluate a retriever against a list of QA samples."""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence

from .dataset import QASample
from .metrics import citation_precision, mrr, ndcg_at_k, precision_at_k, recall_at_k

Retriever = Callable[[str], Sequence[str]]


def evaluate_one(sample: QASample, retriever: Retriever, k: int = 5) -> Dict[str, object]:
    retrieved = list(retriever(sample.query))
    relevance = sample.relevance or {doc_id: 1.0 for doc_id in sample.relevant_ids}

    row: Dict[str, object] = {
        "id": sample.id,
        "query": sample.query,
        "retrieved": retrieved[:k],
        "relevant_ids": sample.relevant_ids,
        "recall@k": recall_at_k(retrieved, sample.relevant_ids, k),
        "precision@k": precision_at_k(retrieved, sample.relevant_ids, k),
        "mrr": mrr(retrieved, sample.relevant_ids),
        "ndcg@k": ndcg_at_k(retrieved, relevance, k),
    }
    if sample.answer:
        row["citation_precision"] = citation_precision(sample.answer, retrieved[:k])
    return row


def evaluate(retriever: Retriever, samples: List[QASample], k: int = 5) -> List[Dict[str, object]]:
    return [evaluate_one(sample, retriever, k) for sample in samples]
