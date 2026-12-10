"""Run a naive keyword retriever over the sample dataset."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_eval.dataset import load_jsonl  # noqa: E402
from rag_eval.report import to_markdown  # noqa: E402
from rag_eval.runner import evaluate  # noqa: E402

DOCS = {
    "d1": "云储物柜标准服务包含柜体、门锁、温控模块与年度巡检。",
    "d2": "数据保留期为 90 天，到期后用户可选择立即删除或续期。",
    "d3": "设备离线超过 30 分钟会触发告警，值班人员需在 15 分钟内响应。",
    "d4": "存储环境温度需保持在 5 至 35 摄氏度，湿度不高于 80%。",
    "d5": "企业版支持单点登录、操作审计与分部门权限管理。",
    "d6": "故障赔付标准为单次故障免当月服务费，年度不超过三个月。",
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]{2}", text.lower())


def naive_retriever(query: str) -> list[str]:
    q = set(tokenize(query))
    scored = []
    for doc_id, text in DOCS.items():
        overlap = len(q & set(tokenize(text)))
        if overlap:
            scored.append((overlap, doc_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [doc_id for _, doc_id in scored]


def main() -> None:
    samples = load_jsonl(ROOT / "data" / "sample_qa.jsonl")
    results = evaluate(naive_retriever, samples, k=3)
    print(to_markdown(results, k=3))


if __name__ == "__main__":
    main()
