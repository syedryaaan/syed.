"""Configuration for the Image-to-Text RAG Pipeline."""

from pathlib import Path
import os

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PAGES_DIR = DATA_DIR / "extracted_pages"
PDF_PATH = DATA_DIR / "meridian_ops_handbook_scanned.pdf"
CHROMA_DIR = ROOT_DIR / "chroma_db"
GOLDEN_TEST_PATH = ROOT_DIR / "golden_test_set.csv"
RESULTS_PATH = ROOT_DIR / "results.csv"
TERMINAL_OUTPUT_PATH = ROOT_DIR / "terminal_output.txt"

# Metadata for STEP 0
STUDENT_TEAM = os.environ.get("STUDENT_TEAM", "Safak Ali")
CASE_STUDY_LABEL = "Image-to-Text Pipeline (Meridian Cloud Ops Handbook)"

# Embedding & Vector Store
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHROMA_COLLECTION_NAME = "meridian_ops_handbook"

# Semantic Chunking parameters
SEMANTIC_BREAKPOINT_PERCENTILE = 20.0
SEMANTIC_SIMILARITY_FLOOR = 0.28
MIN_CHUNK_CHARS = 280
MAX_CHUNK_CHARS = 900

# Retrieval parameters (Step 6)
TOP_K = 3
RRF_K = 60
HYBRID_CANDIDATE_POOL = 12
DENSE_RELEVANCE_THRESHOLD = 0.30

# LLM configuration (Step 7 & Step 8)
ANTHROPIC_BASE_URL = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
ANTHROPIC_AUTH_TOKEN = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5.5")

# Refusal marker
REFUSAL_PHRASE = "I cannot answer this based on the provided document"
