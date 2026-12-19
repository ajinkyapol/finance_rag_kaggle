import numpy as np

from finance_rag_kaggle import indexing
from finance_rag_kaggle.data import Record


def _recs(n=5, suffix=""):
    return [Record(f"d{i}", f"text {i}{suffix}", "raw") for i in range(n)]


def test_rebuild_unchanged_is_noop_and_changed_text_is_updated(tmp_path):
    client = indexing.get_client(tmp_path)
    vec = np.random.default_rng(0).normal(size=(5, 8)).astype("float32")
    col = indexing.build_index("raw", _recs(), vec, client)
    assert col.count() == 5

    writes = []
    real_upsert = type(col).upsert
    type(col).upsert = lambda self, **kw: (writes.append(len(kw["ids"])), real_upsert(self, **kw))[1]
    try:
        indexing.build_index("raw", _recs(), vec, client)
        assert writes == []  # nothing rewritten, count unchanged
        assert indexing.open_index("raw", client).count() == 5

        changed = _recs()
        changed[2] = Record("d2", "different", "raw")
        indexing.build_index("raw", changed, vec, client)
        assert writes == [1]  # only the changed document
    finally:
        type(col).upsert = real_upsert
