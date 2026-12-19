"""Build and open one persistent Chroma collection per document variant."""

from __future__ import annotations

from pathlib import Path

import chromadb
import numpy as np

from . import config
from .data import Record
from .embedding import Embedder


def get_client(path: Path = config.CHROMA_DIR):
    return chromadb.PersistentClient(path=str(path))


def collection_name(variant: str) -> str:
    if variant not in config.COLLECTION_NAMES:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {config.VARIANTS}")
    return config.COLLECTION_NAMES[variant]


def build_index(variant: str, records: list[Record], vectors: np.ndarray, client=None):
    """Upsert one variant's records into its own cosine-space collection.

    The corpus document ID is the Chroma ID, so re-running never duplicates.
    Other variants' collections are untouched.
    """
    if len(records) != len(vectors):
        raise ValueError(f"{len(records)} records but {len(vectors)} vectors")
    client = client or get_client()
    col = client.get_or_create_collection(
        name=collection_name(variant),
        configuration={"hnsw": {"space": "cosine"}},
    )
    # Only write entries that are new or whose text changed. Re-upserting identical
    # data still mutates Chroma's approximate-NN graph and can reorder results, so an
    # unchanged rebuild must be a true no-op for retrieval to stay reproducible.
    existing = dict(zip(*(lambda g: (g["ids"], g["documents"]))(col.get(include=["documents"]))))
    todo = [i for i, r in enumerate(records) if existing.get(r.id) != r.text]
    step = client.get_max_batch_size()
    for s in range(0, len(todo), step):
        idx = todo[s : s + step]
        col.upsert(
            ids=[records[i].id for i in idx],
            documents=[records[i].text for i in idx],
            embeddings=vectors[idx].tolist(),
            metadatas=[{"doc_id": records[i].id, "variant": variant} for i in idx],
        )
    return col


def open_index(variant: str, client=None):
    """Open an existing variant index; raises if it has not been built."""
    client = client or get_client()
    name = collection_name(variant)
    try:
        return client.get_collection(name)
    except Exception as err:
        raise LookupError(f"No index for variant {variant!r} (collection {name!r}); build it first") from err


def build_all(variants: dict[str, list[Record]], embedder: Embedder | None = None, client=None) -> dict:
    """Embed (cached) and index every variant. Returns variant -> collection."""
    embedder = embedder or Embedder()
    client = client or get_client()
    cols = {}
    for variant, records in variants.items():
        vectors = embedder.embed_texts([r.text for r in records], show_progress=True)
        cols[variant] = build_index(variant, records, vectors, client)
    return cols
