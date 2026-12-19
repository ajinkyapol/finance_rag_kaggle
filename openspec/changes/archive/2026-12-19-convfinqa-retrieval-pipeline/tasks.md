## 1. Setup

- [x] 1.1 Add `chromadb` and `rank_bm25` with `uv add`; confirm both import on the project's Python version and run a tiny Chroma add/query round trip (if install fails on 3.14, record the decision in design.md Risks)
- [x] 1.2 Add `chroma_db/` and `.cache/` to `.gitignore`
- [x] 1.3 Create `src/finance_rag_kaggle/config.py` with paths, variant names (`raw`, `normalized_table`, `raw_table`), collection names, embedding model name, k values, RRF constants

## 2. Data loading (`data.py`)

- [x] 2.1 Implement variant loader returning `{id, text, variant}` records; handle the raw file's missing `type` field
- [x] 2.2 Implement query and qrels loaders; mark the 126 labelled queries; error on qrels rows pointing to unknown documents
- [x] 2.3 Implement the variant integrity check (counts and ID sets agree)
- [x] 2.4 Verify: each variant has 2,066 records, 126 labelled queries, integrity check passes, missing-file error is clear

## 3. Embedding (`embedding.py`)

- [x] 3.1 Implement batched `embed_texts` using the configured OpenAI model with retries; output order matches input
- [x] 3.2 Implement the on-disk cache keyed by model name and text hash under `.cache/embeddings/`; no partial cache write on failure
- [x] 3.3 Verify: second run of the same texts makes zero provider calls; changing model name or a text re-embeds only what changed

## 4. Indexing (`indexing.py`)

- [x] 4.1 Implement build of one persistent Chroma collection per variant with cosine space, corpus ID as entry ID, `doc_id` in metadata, written with upsert
- [x] 4.2 Implement opening an existing collection without re-embedding
- [x] 4.3 Build all three indexes (`raw`, `normalized_table`, `raw_table`)
- [x] 4.4 Verify: each collection has 2,066 entries, rebuild leaves counts unchanged, indexes survive a new process, a document's own vector ranks it first

## 5. Retrieval (`retrieval.py`)

- [x] 5.1 Implement dense retrieval returning ordered unique `(doc_id, score)` pairs
- [x] 5.2 Implement BM25 retrieval with the shared tokenizer (lowercase, words and numbers incl. decimals)
- [x] 5.3 Implement RRF hybrid fusion (k=60, top-100 candidates per side)
- [x] 5.4 Add a method registry and validation errors for unknown variant, unknown method, and k below 1
- [x] 5.5 Verify: rare-term query ranks its document first under BM25; a document found by one method only can appear in the fused list; a spot check of 5 labelled queries returns sensible results

## 6. Evaluation (`evaluation.py`)

- [x] 6.1 Implement recall@{1,5,10,50} and MRR over labelled queries only, reporting the number scored
- [x] 6.2 Implement the comparison run over all 3 variants x 3 methods and the single results table
- [x] 6.3 Save the table as CSV with embedding model name and run settings
- [x] 6.4 Verify: metric unit tests on a tiny hand-made case (perfect retrieval gives 1.0; absent document gives 0), 126 queries reported, repeat run gives identical metrics

## 7. Entry point and wrap-up

- [x] 7.1 Add a thin notebook or script that runs load -> embed -> index -> evaluate end to end
- [x] 7.2 Run it, read the comparison table, and note the findings (which variant and method win, where normalized_table loses) in the change's design.md or a short results note
- [x] 7.3 List follow-ups for the next iteration (number-fidelity check and model change for normalization, reranker, query expansion)
