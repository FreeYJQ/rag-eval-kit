"""Markdown report generation."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence


def _fmt(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value) or "-"
    return str(value)


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    valid = [v for v in values if isinstance(v, (int, float))]
    return sum(valid) / len(valid) if valid else None


def to_markdown(results: List[Dict[str, object]], k: int = 5) -> str:
    lines = [
        f"# RAG 评测报告（k={k}）",
        "",
        "| id | query | retrieved | recall | precision | mrr | ndcg | citation |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            "| {id} | {q} | {r} | {rec} | {p} | {m} | {n} | {c} |".format(
                id=_fmt(row.get("id")),
                q=_fmt(row.get("query")).replace("|", "\\|"),
                r=_fmt(row.get("retrieved")),
                rec=_fmt(row.get("recall@k")),
                p=_fmt(row.get("precision@k")),
                m=_fmt(row.get("mrr")),
                n=_fmt(row.get("ndcg@k")),
                c=_fmt(row.get("citation_precision")),
            )
        )

    metrics = ["recall@k", "precision@k", "mrr", "ndcg@k", "citation_precision"]
    lines += ["", "## 汇总", "", "| 指标 | 均值 |", "|---|---:|"]
    for metric in metrics:
        values = [row.get(metric) for row in results]
        lines.append(f"| {metric} | {_fmt(_mean(values))} |")
    lines.append("")
    return "\n".join(lines)
