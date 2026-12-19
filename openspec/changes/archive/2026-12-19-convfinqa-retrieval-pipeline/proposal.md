## Why

The ConvFinQA corpus (2,066 documents, one ASCII table each) has been preprocessed into several variants (`convfinqa_raw`, `convfinqa_normalized_table`, `convfinqa_raw_table`), but nothing has been embedded, indexed, searched or evaluated. Experiments so far live in notebooks. We need a modular, repeatable retrieval pipeline so we can measure whether table normalization actually helps, and so the same structure can be reused for the next dataset.

## What Changes

- Add a modular Python package under `src/finance_rag_kaggle/`, one module per pipeline step: data loading, embedding, indexing, retrieval, evaluation.
- Build three ChromaDB collections for ConvFinQA, one per document variant: raw documents, normalized tables, raw tables.
- Provide dense retrieval, BM25 retrieval and RRF hybrid fusion over each collection, returning ranked corpus document IDs.
- Evaluate each variant and retrieval method against `ConvFinQA_qrels.tsv` (126 labelled queries) with recall@k and MRR, and report them in one comparison table.
- Add `chromadb` and `rank_bm25` as dependencies. `opensearch-py` is not added.
- Out of scope for this iteration: answer generation, rerankers, query expansion, chunking, re-running or improving table normalization, other datasets, Kaggle submission file generation.

## Capabilities

### New Capabilities
- `convfinqa-data-loading`: Load the ConvFinQA corpus variants, queries and qrels into typed in-memory structures keyed by corpus document ID.
- `text-embedding`: Embed document and query texts with a single configured embedding model and cache the vectors on disk so they are computed once.
- `vector-indexing`: Create and populate one persistent ChromaDB collection per document variant, idempotently.
- `document-retrieval`: Retrieve ranked corpus document IDs for a query using dense, BM25 or RRF-fused hybrid search over a chosen variant.
- `retrieval-evaluation`: Score retrieval runs against qrels and produce a per-variant, per-method comparison of recall@k and MRR.

### Modified Capabilities

None. `openspec/specs/` has no existing capabilities.

## Impact

- New code: `src/finance_rag_kaggle/` modules (`data`, `embedding`, `indexing`, `retrieval`, `evaluation`), plus an entry notebook or script that runs the evaluation.
- New dependencies in `pyproject.toml`: `chromadb`, `rank_bm25`.
- New on-disk artifacts, git-ignored: `chroma_db/` persistent store and cached embedding arrays.
- External service: OpenAI embeddings API (a few cents for about 6,200 documents plus 421 queries).
- Existing notebooks and generated JSONL files are read-only inputs and are not modified.
