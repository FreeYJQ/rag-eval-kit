"""rag-eval-kit: minimal RAG evaluation primitives."""

from .metrics import (
    citation_precision,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

__all__ = [
    "recall_at_k",
    "precision_at_k",
    "mrr",
    "ndcg_at_k",
    "citation_precision",
]
