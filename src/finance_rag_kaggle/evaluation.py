"""Retrieval metrics and the variant x method comparison."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

from . import config
from .data import Query, Record
from .embedding import Embedder
from .retrieval import Retriever


def compute_metrics(
    rankings: dict[str, list[str]],
    qrels: dict[str, set[str]],
    ks: tuple[int, ...] = config.RECALL_KS,
) -> dict[str, float]:
    """recall@k and MRR over the queries in `rankings` that have qrels.

    A query is a hit at k if ANY of its relevant documents is in the top k.
    A relevant document absent from the list contributes 0 to recall and MRR.
    MRR is computed over the retrieved list only (depth = list length).
    """
    scored = [q for q in rankings if q in qrels]
    if not scored:
        raise ValueError("No ranked queries have relevance labels")
    metrics: dict[str, float] = {"n_queries": len(scored)}
    for k in ks:
        hits = sum(1 for q in scored if qrels[q] & set(rankings[q][:k]))
        metrics[f"recall@{k}"] = hits / len(scored)
    rr = 0.0
    for q in scored:
        for rank, doc_id in enumerate(rankings[q], start=1):
            if doc_id in qrels[q]:
                rr += 1.0 / rank
                break
    metrics["mrr"] = rr / len(scored)
    return metrics


def run_comparison(
    variants: dict[str, list[Record]],
    queries: list[Query],
    qrels: dict[str, set[str]],
    retriever: Retriever | None = None,
    embedder: Embedder | None = None,
    ks: tuple[int, ...] = config.RECALL_KS,
) -> list[dict]:
    """Run every (variant, method) pair over the labelled queries; one row each."""
    embedder = embedder or Embedder()
    retriever = retriever or Retriever(variants)
    labelled = [q for q in queries if q.labelled]
    vectors = embedder.embed_texts([q.text for q in labelled])
    depth = max(ks)

    rows = []
    for variant in variants:
        for method in retriever.METHODS:
            rankings = {
                q.id: [d for d, _ in retriever.search(method, variant, q.text, vec, depth)]
                for q, vec in zip(labelled, vectors)
            }
            rows.append({"variant": variant, "method": method, **compute_metrics(rankings, qrels, ks)})
    return rows


def format_table(rows: list[dict]) -> str:
    cols = list(rows[0])
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    widths = {c: max(len(c), *(len(fmt(r[c])) for r in rows)) for c in cols}
    line = lambda vals: "  ".join(str(v).ljust(widths[c]) for c, v in zip(cols, vals))
    out = [line(cols), line(["-" * widths[c] for c in cols])]
    out += [line([fmt(r[c]) for c in cols]) for r in rows]
    return "\n".join(out)


def save_report(rows: list[dict], out_dir: Path = config.RESULTS_DIR, tag: str | None = None) -> Path:
    """Write the table as CSV plus a settings sidecar; returns the CSV path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"comparison_{tag}.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    settings = {
        "embedding_model": config.EMBEDDING_MODEL,
        "recall_ks": list(config.RECALL_KS),
        "mrr_depth": max(config.RECALL_KS),
        "rrf_k": config.RRF_K,
        "candidate_depth": config.CANDIDATE_DEPTH,
        "n_queries": rows[0]["n_queries"],
        "variants": sorted({r["variant"] for r in rows}),
        "methods": sorted({r["method"] for r in rows}),
    }
    (out_dir / f"comparison_{tag}.settings.json").write_text(json.dumps(settings, indent=2))
    return csv_path
