"""End-to-end run: load -> embed -> index -> evaluate."""

from __future__ import annotations

from . import data, evaluation, indexing
from .embedding import Embedder
from .retrieval import Retriever


def run() -> list[dict]:
    variants, queries, qrels = data.load_all()
    embedder = Embedder()
    client = indexing.get_client()
    indexing.build_all(variants, embedder, client)  # cached embeddings + idempotent upsert
    rows = evaluation.run_comparison(variants, queries, qrels, Retriever(variants, client), embedder)
    print(evaluation.format_table(rows))
    print(f"\nsaved: {evaluation.save_report(rows)}")
    return rows
