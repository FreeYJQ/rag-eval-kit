from rag_eval.metrics import citation_precision, mrr, ndcg_at_k, precision_at_k, recall_at_k


def test_recall_and_precision():
    retrieved = ["d2", "d1", "d3"]
    relevant = ["d1", "d4"]
    assert recall_at_k(retrieved, relevant, k=3) == 0.5
    assert precision_at_k(retrieved, relevant, k=3) == 1 / 3


def test_mrr():
    assert mrr(["d3", "d1"], ["d1"]) == 0.5
    assert mrr(["d3", "d4"], ["d1"]) == 0.0


def test_ndcg():
    relevance = {"d1": 1.0, "d2": 2.0}
    assert ndcg_at_k(["d2", "d1"], relevance, k=2) == 1.0
    assert 0 < ndcg_at_k(["d1", "d2"], relevance, k=2) < 1.0


def test_citation_precision():
    assert citation_precision("答案 [1] 和 [3]", ["d1", "d2"]) == 0.5
    assert citation_precision("没有引用", ["d1"]) is None
