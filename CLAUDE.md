# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **Finance RAG (Retrieval-Augmented Generation)** research project for the ICAIF'24 Finance RAG Challenge. The project processes financial documents containing ASCII tables and normalizes them for vector embedding, then uses OpenSearch for retrieval.

### Key Goals
- Parse financial documents with embedded ASCII tables
- Normalize tables into self-contained, embedding-friendly representations using LLMs
- Store and retrieve documents using OpenSearch
- Support multiple financial QA datasets: ConvFinQA, FinQA, TATQA, MultiHeiTT, FinDER, FinQABench, and FinanceBench

## Project Structure

### Data Organization
- `icaif-24-finance-rag-challenge/` - Challenge datasets
  - Each dataset has three components:
    - `*_corpus.jsonl/corpus.jsonl` - Document corpus with `_id`, `title`, `text` fields
    - `*_queries.jsonl/queries.jsonl` - Query data with `_id`, `title`, `text` fields
    - `*_qrels.tsv` - Query-document relevance mappings (tab-separated: `query_id`, `corpus_id`, `score`)
  - Datasets: TATQA, FinQA, ConvFinQA, MultiHeiTT, FinDER, FinQABench, FinanceBench

### Generated Data Files
- `convfinqa_raw.jsonl` - Original documents from ConvFinQA corpus
- `convfinqa_modified.jsonl` - Documents with tables replaced by normalized context
- `convfinqa_normalized_table.jsonl` - Standalone normalized table representations
- `convfinqa_raw_table.jsonl` - Extracted raw ASCII tables
- `batch_requests.jsonl` - OpenAI Batch API request file
- `batch_result*.jsonl` - OpenAI Batch API results

### Notebooks
- `test1.ipynb` - Table normalization pipeline development
- `test2.ipynb` - Batch processing with OpenAI API for large-scale table normalization

## Architecture & Key Concepts

### Table Normalization Pipeline

The core innovation is converting ASCII tables in financial documents into self-contained, embedding-friendly text:

1. **Table Detection**: Uses regex pattern `(?:^.*\|.*$\n?)+` with MULTILINE flag to find pipe-delimited tables
2. **Table Validation**: Confirms tables have separator rows with pattern `(?:-+\s\|\s?)`
3. **LLM Normalization**: Sends documents to OpenAI (gpt-4.1-nano or gpt-4.1-mini) with structured prompt
4. **Output Structure**: LLM returns XML-tagged sections:
   - `<context>` - Brief narrative explaining the table (2-3 sentences)
   - `<table_metadata>` - Structured metadata (topic, metric, units, time period, assumptions)
   - `<normalized_representation>` - Row-wise bullet points binding all numeric values to entities, columns, and units

### Document Types

After processing, each original document generates up to 4 document variants:
- **Original** (`type` field absent) - Unmodified corpus document
- **Modified** (`type: "modified_doc"`) - Original text with table replaced by context + metadata
- **Normalized Table** (`type: "normalized_table_doc"`) - Context + metadata + normalized representation only
- **Raw Table** (`type: "raw_table_doc"`) - Just the extracted ASCII table text

### OpenAI Batch API Usage

For large-scale processing (2000+ documents), the code uses OpenAI's Batch API:
- Creates batch request file with all table normalization requests
- Uploads to OpenAI and polls for completion (24h window)
- Downloads results and processes in parallel with original documents
- Handles segmented batches (e.g., 0-999, 1000-1499, 1500-2065) that are merged later

## Development Commands

### OpenSearch Infrastructure

Start OpenSearch cluster (2 nodes + dashboards):
```bash
docker-compose up -d
```

Access points:
- OpenSearch node 1: https://localhost:9200
- OpenSearch dashboards: http://localhost:5601
- Admin credentials: `admin` / `Opensearch@83822` (from `.env`)

Stop OpenSearch:
```bash
docker-compose down
```

### Jupyter Notebooks

Activate virtual environment:
```bash
myenv\Scripts\activate  # Windows
# or
source myenv/bin/activate  # Linux/Mac
```

Launch Jupyter:
```bash
jupyter notebook
```

### Python Environment

The project uses a virtual environment in `myenv/` with dependencies including:
- `langchain-core`, `langchain-community` - Document processing and text splitting
- `opensearch-py` - OpenSearch client
- `openai` - OpenAI API client
- `sentence-transformers` - Embeddings (if used)
- `tiktoken` - Token counting
- `python-dotenv` - Environment variable management

## API Keys & Configuration

API keys are stored in `.env` (not version controlled):
- `OPENSEARCH_INITIAL_ADMIN_PASSWORD` - OpenSearch admin password
- `OPENAI_API_KEY` - OpenAI API key for table normalization
- `GOOGLE_API_KEY` - Google API key (if using Gemini)
- `ANTHROPIC_API_KEY` - Anthropic API key (if using Claude)
- `OPENROUTER_API_KEY` - OpenRouter API key (if using)

## Key Implementation Details

### Text Splitter Configuration
```python
RecursiveCharacterTextSplitter(
    chunk_size=800-1200,  # Varies by experiment
    chunk_overlap=100-200,
    separators=["\n\n"]
)
```

### Table Normalization Prompt Structure
The system prompt enforces:
- No pronouns or implicit references
- Numeric accuracy is critical
- All values bound to entity + column + unit
- XML tags must be lowercase, no spaces
- 2-3 sentence context maximum

### Batch Processing Pattern
```python
# 1. Create requests
batch_requests = [{"custom_id": doc["_id"], "method": "POST", ...} for doc in docs]

# 2. Upload and create batch
batch_file = openai.files.create(file=open("batch_requests.jsonl", "rb"), purpose="batch")
batch = openai.batches.create(input_file_id=batch_file.id, ...)

# 3. Poll until complete
while batch.status not in ["completed", "failed", "expired", "cancelled"]:
    time.sleep(60)
    batch = openai.batches.retrieve(batch.id)

# 4. Download results
result = openai.files.content(batch.output_file_id)
```

### Document Reconstruction Pattern
When processing normalized tables, the code:
1. Matches original corpus document with batch API result by `custom_id` == `_id`
2. Uses regex to extract table position in original text (`m.start()`, `m.end()`)
3. Splits text into `narrative_before`, `table_text`, `narrative_after`
4. Reconstructs document variants by recombining with normalized components

## Important Constraints

- **Token limits**: Monitor token usage with `tiktoken` before API calls
- **Table detection**: Regex assumes pipe-delimited tables with dash separators
- **LLM accuracy**: Normalized tables may have minor transcription errors - validate critical data
- **Batch API limits**: 24-hour processing window, check quotas
- **Memory**: Loading full corpus (8000+ docs) can consume significant RAM

## Common Workflows

### Processing a New Dataset
1. Load corpus from `icaif-24-finance-rag-challenge/{dataset}_corpus.jsonl/corpus.jsonl`
2. Detect tables with regex pattern
3. Create batch requests for documents with tables
4. Submit to OpenAI Batch API
5. Poll and download results
6. Reconstruct document variants
7. Save to separate JSONL files by type

### Experimenting with Chunking
1. Load normalized documents
2. Create `RecursiveCharacterTextSplitter` with desired parameters
3. Split documents with `splitter.split_text(doc['text'])`
4. Evaluate chunk sizes with `len(encoding.encode(chunk))`

### Testing Retrieval
1. Ensure OpenSearch is running
2. Index document variants (likely in separate indices by type)
3. Load queries from `*_queries.jsonl/queries.jsonl`
4. Use `*_qrels.tsv` to evaluate retrieval accuracy
