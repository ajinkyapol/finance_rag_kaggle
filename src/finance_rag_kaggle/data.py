"""Load ConvFinQA corpus variants, queries and relevance labels."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from . import config


@dataclass(frozen=True)
class Record:
    id: str
    text: str
    variant: str


@dataclass(frozen=True)
class Query:
    id: str
    text: str
    labelled: bool


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Required data file not found: {path}")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_variant(variant: str) -> list[Record]:
    """Load one document variant. IDs are the original ConvFinQA `_id`s."""
    if variant not in config.VARIANT_PATHS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {config.VARIANTS}")
    records = []
    for row in _read_jsonl(config.VARIANT_PATHS[variant]):
        doc_id, text = row.get("_id"), row.get("text")
        if not doc_id or not text or not text.strip():
            raise ValueError(f"Variant {variant!r} has a record with empty id or text: {doc_id!r}")
        records.append(Record(id=doc_id, text=text, variant=variant))
    return records


def load_variants(variants: tuple[str, ...] = config.VARIANTS) -> dict[str, list[Record]]:
    """Load several variants and verify they cover the same documents."""
    loaded = {v: load_variant(v) for v in variants}
    check_variants(loaded)
    return loaded


def check_variants(loaded: dict[str, list[Record]]) -> None:
    """Fail if variants differ in count or ID set."""
    id_sets = {v: {r.id for r in recs} for v, recs in loaded.items()}
    for v, recs in loaded.items():
        if len(recs) != len(id_sets[v]):
            raise ValueError(f"Variant {v!r} contains duplicate document IDs")
    names = list(id_sets)
    base = names[0]
    for other in names[1:]:
        missing = id_sets[base] - id_sets[other]
        extra = id_sets[other] - id_sets[base]
        if missing or extra:
            raise ValueError(
                f"Variants {base!r} and {other!r} differ: "
                f"{len(missing)} IDs missing from {other!r} (e.g. {sorted(missing)[:3]}), "
                f"{len(extra)} IDs missing from {base!r} (e.g. {sorted(extra)[:3]})"
            )


def load_qrels(corpus_ids: set[str] | None = None) -> dict[str, set[str]]:
    """Map query ID -> set of relevant corpus document IDs (score > 0).

    If `corpus_ids` is given, any row pointing at an unknown document is an error.
    """
    if not config.QRELS_PATH.exists():
        raise FileNotFoundError(f"Required data file not found: {config.QRELS_PATH}")
    qrels: dict[str, set[str]] = {}
    with open(config.QRELS_PATH, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if float(row["score"]) <= 0:
                continue
            cid = row["corpus_id"]
            if corpus_ids is not None and cid not in corpus_ids:
                raise ValueError(f"qrels row {row['query_id']} -> {cid}: unknown corpus document")
            qrels.setdefault(row["query_id"], set()).add(cid)
    return qrels


def load_queries(qrels: dict[str, set[str]]) -> list[Query]:
    """Load all queries, flagging which ones have relevance labels."""
    rows = _read_jsonl(config.QUERIES_PATH)
    queries = [Query(id=r["_id"], text=r["text"], labelled=r["_id"] in qrels) for r in rows]
    unknown = set(qrels) - {q.id for q in queries}
    if unknown:
        raise ValueError(f"qrels reference {len(unknown)} unknown queries, e.g. {sorted(unknown)[:3]}")
    return queries


def load_all() -> tuple[dict[str, list[Record]], list[Query], dict[str, set[str]]]:
    """Convenience: validated variants, queries and qrels."""
    variants = load_variants()
    corpus_ids = {r.id for r in next(iter(variants.values()))}
    qrels = load_qrels(corpus_ids)
    return variants, load_queries(qrels), qrels
