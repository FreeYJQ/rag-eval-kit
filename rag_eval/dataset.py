"""JSONL dataset loader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class QASample:
    id: str
    query: str
    relevant_ids: List[str]
    relevance: Dict[str, float]
    answer: str = ""


def load_jsonl(path: str | Path) -> List[QASample]:
    samples: List[QASample] = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        relevance: Optional[dict] = item.get("relevance")
        samples.append(
            QASample(
                id=str(item["id"]),
                query=str(item["query"]),
                relevant_ids=list(item.get("relevant_ids", [])),
                relevance={k: float(v) for k, v in (relevance or {}).items()},
                answer=str(item.get("answer", "")),
            )
        )
    return samples
