"""Embed texts with one configured model, caching vectors on disk."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from . import config


class EmbeddingError(RuntimeError):
    """Raised when the provider keeps failing for a batch."""


def _text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Embedder:
    """Batched embedder with a persistent cache keyed by (model, text hash).

    `api_calls` counts provider requests so cache behaviour can be verified.
    """

    def __init__(
        self,
        model: str = config.EMBEDDING_MODEL,
        client=None,
        batch_size: int = config.EMBEDDING_BATCH_SIZE,
        cache_dir: Path = config.EMBEDDING_CACHE_DIR,
        max_retries: int = config.EMBEDDING_MAX_RETRIES,
        retry_base_delay: float = 1.0,
    ):
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.api_calls = 0
        self._client = client
        # model name is part of the cache location, so a model change never reuses vectors
        self._cache_file = Path(cache_dir) / f"{model.replace('/', '_')}.npz"
        self._cache: dict[str, np.ndarray] = self._load_cache()

    # ---- cache ---------------------------------------------------------------
    def _load_cache(self) -> dict[str, np.ndarray]:
        if not self._cache_file.exists():
            return {}
        with np.load(self._cache_file) as data:
            return dict(zip(data["keys"].tolist(), data["vectors"]))

    def _save_cache(self) -> None:
        self._cache_file.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(self._cache), dtype=str)
        vectors = np.vstack([self._cache[k] for k in keys.tolist()])
        tmp = self._cache_file.with_name(self._cache_file.name + ".tmp.npz")
        np.savez(tmp, keys=keys, vectors=vectors)
        os.replace(tmp, self._cache_file)  # atomic: never leaves a half-written cache

    # ---- provider ------------------------------------------------------------
    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            # the project's .env key wins over a stale shell variable
            load_dotenv(config.ROOT / ".env", override=True)
            self._client = OpenAI()
        return self._client

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                self.api_calls += 1
                resp = self._get_client().embeddings.create(model=self.model, input=batch)
                items = sorted(resp.data, key=lambda d: d.index)
                if len(items) != len(batch):
                    raise EmbeddingError(f"provider returned {len(items)} vectors for {len(batch)} texts")
                return [d.embedding for d in items]
            except Exception as err:  # provider/network errors; retried with backoff
                last_err = err
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_base_delay * 2**attempt)
        raise EmbeddingError(
            f"embedding failed after {self.max_retries} attempts for a batch of {len(batch)} texts "
            f"(first text starts: {batch[0][:60]!r}): {last_err}"
        ) from last_err

    # ---- public --------------------------------------------------------------
    def embed_texts(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Return an (N, dim) float32 array; row i is the vector for texts[i].

        Only texts missing from the cache are sent to the provider. The cache
        is written once, after every missing text has been embedded.
        """
        keys = [_text_key(t) for t in texts]
        missing: dict[str, str] = {}  # key -> text, de-duplicated, order-preserving
        for k, t in zip(keys, texts):
            if k not in self._cache and k not in missing:
                missing[k] = t

        if missing:
            items = list(missing.items())
            batches = range(0, len(items), self.batch_size)
            if show_progress:
                from tqdm import tqdm

                batches = tqdm(batches, desc=f"embedding ({self.model})")
            new_vectors: dict[str, np.ndarray] = {}
            for i in batches:
                chunk = items[i : i + self.batch_size]
                vecs = self._embed_batch([t for _, t in chunk])
                for (k, _), v in zip(chunk, vecs):
                    new_vectors[k] = np.asarray(v, dtype=np.float32)
            self._cache.update(new_vectors)
            self._save_cache()

        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        return np.vstack([self._cache[k] for k in keys])
