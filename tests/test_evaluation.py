import pytest

from finance_rag_kaggle.evaluation import compute_metrics

QRELS = {"q1": {"d1"}, "q2": {"d2", "d9"}}


def test_perfect_retrieval():
    m = compute_metrics({"q1": ["d1", "x"], "q2": ["d9", "y"]}, QRELS, ks=(1, 5))
    assert m["recall@1"] == 1.0 and m["recall@5"] == 1.0 and m["mrr"] == 1.0


def test_absent_document_scores_zero():
    m = compute_metrics({"q1": ["a", "b", "c"]}, QRELS, ks=(1, 5))
    assert m["recall@1"] == 0 and m["recall@5"] == 0 and m["mrr"] == 0


def test_rank_positions():
    m = compute_metrics({"q1": ["x", "d1"], "q2": ["a", "b", "c", "d2"]}, QRELS, ks=(1, 2, 5))
    assert m["recall@1"] == 0.0
    assert m["recall@2"] == 0.5
    assert m["recall@5"] == 1.0
    assert m["mrr"] == pytest.approx((1 / 2 + 1 / 4) / 2)


def test_unlabelled_queries_ignored():
    m = compute_metrics({"q1": ["d1"], "unlabelled": ["z"]}, QRELS, ks=(1,))
    assert m["n_queries"] == 1 and m["recall@1"] == 1.0


def test_no_labelled_queries_raises():
    with pytest.raises(ValueError):
        compute_metrics({"unlabelled": ["z"]}, QRELS)
