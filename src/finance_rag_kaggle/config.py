"""Central configuration for the ConvFinQA retrieval pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# --- inputs -----------------------------------------------------------------
CHALLENGE_DIR = ROOT / "icaif-24-finance-rag-challenge"
QUERIES_PATH = CHALLENGE_DIR / "convfinqa_queries.jsonl" / "queries.jsonl"
QRELS_PATH = CHALLENGE_DIR / "ConvFinQA_qrels.tsv"

VARIANT_PATHS = {
    "raw": ROOT / "convfinqa_raw.jsonl",
    "normalized_table": ROOT / "convfinqa_normalized_table.jsonl",
    "raw_table": ROOT / "convfinqa_raw_table.jsonl",
}
VARIANTS = tuple(VARIANT_PATHS)

# --- embedding --------------------------------------------------------------
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_BATCH_SIZE = 100
EMBEDDING_MAX_RETRIES = 5
EMBEDDING_CACHE_DIR = ROOT / ".cache" / "embeddings"

# --- vector store -----------------------------------------------------------
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAMES = {v: f"cfqa_{v}" for v in VARIANTS}

# --- retrieval --------------------------------------------------------------
RRF_K = 60
CANDIDATE_DEPTH = 100  # candidates taken from each ranker before fusion

# --- evaluation -------------------------------------------------------------
RECALL_KS = (1, 5, 10, 50)
RESULTS_DIR = ROOT / "eval_results"
