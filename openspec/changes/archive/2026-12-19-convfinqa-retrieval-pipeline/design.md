## Context

See `proposal.md` for motivation. Current state:

- Inputs already exist at the repo root: `convfinqa_raw.jsonl`, `convfinqa_normalized_table.jsonl`, `convfinqa_raw_table.jsonl` (2,066 lines each, shared `_id`). The raw file has no `type` field.
- Queries are at `icaif-24-finance-rag-challenge/convfinqa_queries.jsonl/queries.jsonl` (421) and qrels at `ConvFinQA_qrels.tsv` (126 labelled queries, one relevant document each).
- `src/finance_rag_kaggle/` contains only an empty `__init__.py`. `pyproject.toml` already has `langchain-openai`, `openai`, `numpy`, `tqdm`, `python-dotenv`. `requires-python` is `>=3.14`.
- Each document is about 1.1k tokens at most about 4k, so whole-document embedding fits the embedding model's input limit and no chunking is needed.
- `normalized_table` documents are LLM rewrites of the whole document, and roughly 435 of 2,066 miss more than 10% of the raw table's numbers. This iteration indexes them as-is; fixing them is a later iteration.

## Goals / Non-Goals

**Goals:**
- One module per pipeline step with small, explicit interfaces, so a step can be swapped (new vector store, new embedder, new variant, new dataset) without touching the others.
- Compare three variants x three methods on the 126 labelled queries, and make the results reproducible.
- Embed each text once and reuse it.

**Non-Goals:**
- Rerankers, query expansion, chunking, answer generation, Kaggle submission output.
- Hiding the intermediate rankings behind a framework. Retrieval returns plain ID lists.
- Generalising to other datasets now. Dataset-specific paths live in one place so the next dataset only needs a new loader.

## Decisions

### Module layout

```
src/finance_rag_kaggle/
  config.py       paths, variant names, model name, collection names, k values
  data.py         load variants, queries, qrels; integrity checks
  embedding.py    Embedder: embed_texts(); on-disk cache
  indexing.py     build/open one Chroma collection per variant
  retrieval.py    dense / bm25 / hybrid(RRF) -> ranked doc IDs
  evaluation.py   metrics + comparison table + saved report
```

Dependency direction is one-way: `config` <- `data` <- `embedding` <- `indexing` <- `retrieval` <- `evaluation`. `retrieval` and `evaluation` never read files directly; they go through `data` and the indexes.

### Vector store: ChromaDB, persistent, one collection per variant
Chosen for zero-server setup at 2k documents, which suits a learning iteration. One collection per variant (`cfqa_raw`, `cfqa_normalized_table`, `cfqa_raw_table`) rather than one collection with a `type` filter, so rebuilding or dropping one variant cannot affect another and metrics are cleanly separable. Cosine space is set at collection creation. Alternatives considered: OpenSearch (already in `docker-compose`, but heavier and server-bound), Qdrant or LanceDB (native hybrid, but more to learn up front), in-memory numpy (fastest, but not a store to learn from).

### Precomputed embeddings, passed to the store
We call the embedding provider ourselves and pass vectors to Chroma instead of attaching an embedding function to the collection. This lets the same vectors serve dense search, tests, and later experiments, and keeps the embedding step independently cacheable. Model: OpenAI `text-embedding-3-small`, already available via `langchain-openai`. The model name is a config value and is part of the cache key.

### Embedding cache
Vectors are stored as `.npy` plus an ID/hash index file under a git-ignored `.cache/embeddings/` directory, keyed by model name and a hash of the text. Alternative: let Chroma be the cache. Rejected because query vectors and BM25 experiments also need the vectors, and the Chroma collection is rebuilt when a variant changes.

### Idempotent indexing
Entries use the corpus document ID as the Chroma ID. A rebuild writes only entries that are new or whose text changed; unchanged entries are not touched. Re-running never duplicates. Found during implementation: re-upserting *identical* data still mutates Chroma's approximate-NN graph and reordered dense results for 22 of 126 queries, which made evaluation metrics drift between runs. Skipping unchanged entries makes a no-op rebuild a true no-op. The ID is also stored in metadata (`doc_id`) so the mapping stays explicit if chunking is added later.

### Keyword search: in-memory BM25 built from the same variant texts
Chroma's `where_document` is a filter, not a ranker, so BM25 is done with `rank_bm25` over each variant's texts, built at evaluation time (2k documents, negligible). Tokenisation lowercases and keeps alphabetic words and numbers (including decimals) as tokens, applied identically to documents and queries. Numbers matter here because queries ask for years and values.

### Hybrid: reciprocal rank fusion
Fuse dense and BM25 rankings with RRF, `score = sum(1 / (k + rank))` with `k = 60`, each side limited to its top 100 candidates. RRF needs no score normalisation, which differs between cosine distances and BM25 scores. Weights are equal for this iteration.

### Uniform retrieval interface
Each method has the same signature: `(variant, query_text, query_vector, k) -> list[(doc_id, score)]`, ordered, unique IDs. Evaluation iterates over a registry of methods, so adding a reranker later is one more entry.

### Evaluation
Metrics are computed by us (recall@{1,5,10,50}, MRR), not by a library, because they are a few lines and we want to see exactly what a hit means. Only labelled queries are scored. The report is written as CSV along with the embedding model and settings.

### Dependencies
Add `chromadb` and `rank_bm25` through `uv add`. No `opensearch-py`.

## Risks / Trade-offs

- [`chromadb` or its dependencies may not install on Python 3.14, the version `pyproject.toml` requires] -> The first implementation task verifies install and a tiny add/query round trip. If it fails, lower `requires-python` or pin a supported interpreter for this project, and record that decision here.
- [Only 126 labelled queries, so differences of a few points are noise] -> Report the query count and treat small gaps as inconclusive. Avoid tuning settings against the same 126.
- [`normalized_table` has incomplete numbers for many documents] -> Expected to hurt it. Reported as a result and not patched in this iteration.
- [`raw_table` has no company or narrative context] -> Expected to retrieve poorly on entity-oriented queries. Kept as an ablation.
- [Embedding API cost and rate limits] -> About 6,200 documents plus 421 queries, a few cents. Batched with retries, and the cache makes retries cheap.
- [Qrels list one relevant document per query, so recall@k is sensitive to near-duplicate sibling documents] -> Accept for now. A later iteration can inspect misses.

## Migration Plan

Additive only: new modules, two new dependencies, two git-ignored directories (`chroma_db/`, `.cache/`). Rollback is deleting those and reverting `pyproject.toml`.

## Results (iteration 1)

126 labelled queries, `text-embedding-3-small`, metrics identical across repeated runs. One query is about 0.008, so gaps under about 0.03 (roughly 4 queries) are noise.

| variant | method | recall@1 | recall@5 | recall@10 | recall@50 | MRR |
|---|---|---|---|---|---|---|
| raw | dense | 0.159 | 0.381 | 0.476 | 0.603 | 0.253 |
| raw | bm25 | 0.238 | 0.500 | 0.627 | **0.833** | 0.376 |
| raw | hybrid | 0.254 | 0.516 | 0.563 | **0.833** | 0.374 |
| normalized_table | dense | 0.238 | 0.452 | 0.548 | 0.698 | 0.327 |
| normalized_table | bm25 | 0.238 | 0.524 | 0.611 | 0.778 | 0.365 |
| normalized_table | hybrid | 0.286 | 0.484 | 0.627 | 0.825 | 0.387 |
| raw_table | dense | **0.365** | 0.571 | 0.627 | 0.754 | **0.458** |
| raw_table | bm25 | 0.246 | 0.421 | 0.516 | 0.667 | 0.344 |
| raw_table | hybrid | 0.349 | 0.571 | 0.627 | 0.730 | 0.445 |

Findings:
- Best top-rank quality: `raw_table` with dense search (recall@1 0.365, MRR 0.458). Dense search on the full `raw` documents is the worst (recall@1 0.159): long mixed text dilutes the embedding.
- Best candidate coverage: `raw` with BM25 or hybrid (recall@50 0.833), i.e. exact terms in the full text find the document, but ranks it low. This is the shape a reranker helps with.
- BM25 and dense win on different variants (BM25 on `raw`, dense on `raw_table`), so fusing across variants is a promising next experiment.
- `normalized_table` did not beat `raw_table` in this iteration. Table normalization is not yet shown to help; its incomplete numbers (see Context) are a likely contributor but this was not isolated.
- This contradicts the pre-implementation guess that `raw` would be a strong dense baseline.

Follow-ups for the next iteration:
1. Number-fidelity check on `normalized_table` and a stronger normalization model, then re-evaluate.
2. Cross-variant fusion (e.g. `raw` BM25 + `raw_table` dense).
3. Cross-encoder reranker over the top 30-50.
4. Inspect failure cases (recall@50 misses) for near-duplicate sibling documents.
5. Query expansion, only if 1-3 leave a gap.
