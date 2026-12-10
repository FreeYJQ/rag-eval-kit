# rag-eval-kit

**一个原创、轻量的 RAG 评测工具包**：不用框架、不依赖向量库，先把"怎么证明检索变好了"讲清楚。

> 用途：面试作品集。展示你能建立 Bad Case 集、计算 Recall@k / MRR / nDCG、做引用正确性检查，并输出可复现的 Markdown 报告。源码完全原创，使用合成数据。

![评测流程](assets/flow.svg)

## 为什么需要它

很多 RAG 项目只会演示 3 个成功问题，无法回答：

- 改了分块策略，效果到底变好还是变差？
- 答错时是"召回不到"还是"排得太靠后"？
- 引用编号是真的对应检索文档吗？
- 不可回答的问题会不会胡编？

本工具包把这些问题变成**可计算的指标**。

## 功能

- JSONL 评测集加载：`id / query / relevant_ids / relevance / answer`
- 指标：Recall@k、Precision@k、MRR、nDCG@k、引用编号正确率
- 非流式评测 runner：注入任意 `retriever(query) -> list[doc_id]`
- Markdown 报告：逐条结果 + 均值汇总
- 12 条合成 QA 样例（虚构"云储物柜服务条款"场景）
- 4 个单元测试

## 快速开始

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python scripts/demo.py
```

`demo.py` 用一个基于关键词重叠的朴素 retriever 跑通全流程，输出 Markdown 报告。

## 用法

```python
from rag_eval.dataset import load_jsonl
from rag_eval.runner import evaluate
from rag_eval.report import to_markdown

samples = load_jsonl("data/sample_qa.jsonl")

def my_retriever(query: str) -> list[str]:
    # 接你自己的向量库 / BM25 / 混合检索
    return ["d1", "d3"]

results = evaluate(my_retriever, samples, k=5)
print(to_markdown(results, k=5))
```

## 指标口径

| 指标 | 含义 | 适用 |
|---|---|---|
| Recall@k | 相关文档在前 k 条中命中比例 | 判断"能否召回到" |
| MRR | 第一个相关结果排名的倒数 | 判断"排序是否靠前" |
| nDCG@k | 带等级相关性的归一化折损收益 | 多级相关性 |
| Citation Precision | 回答中 `[n]` 编号落在检索列表内的比例 | 引用溯源是否可信 |

注意：本工具只做**评测基础设施**，不训练和微调模型。

## 文档索引

- [指标口径详解](docs/METRICS.md)
- [面试讲解要点](docs/INTERVIEW_NOTES.md)
- [变更记录](CHANGELOG.md)

## 已知限制

- 样例 retriever 是关键词匹配，不是语义检索。
- 引用检查只看编号是否合法，不判断语义是否忠实（Faithfulness 需要 LLM 或人工）。
- 12 条样例只用于演示，不能代表生产效果。

## License

MIT © yjq
