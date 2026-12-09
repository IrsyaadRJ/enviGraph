"""Central configuration for the enviBioSynth synthetic reaction pipeline."""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency
    def load_dotenv(*args, **kwargs):
        return False


# Load optional environment variables from a local .env file without requiring one.
load_dotenv()

# ─── Project Paths ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
DATASET_DIR = PROJECT_ROOT / "dataset"

# Tokenizer vocabulary shared with enviGraph / enviFormer diagnostics
DEFAULT_TOKENIZER_PATH = DATA_DIR / "tokenizers_stereo.json"

# Default inputs and cached intermediates
PESTICIDE_JSON_PATH = DATASET_DIR / "Pubchem" / "PubChem_compound_Pesticides.json"
CLEANED_PESTICIDES_PATH = DATA_DIR / "pesticides_cleaned.csv"
RULES_CACHE_PATH = DATA_DIR / "rules.json"
RULE_VALIDATION_LOG = DATA_DIR / "rule_validation.log"

# ─── enviPath API ─────────────────────────────────────────────────────────────
ENVIPATH_BASE_URL = os.getenv("ENVIPATH_BASE_URL", "https://envipath.org")
ENVIPATH_NEW_API = os.getenv("ENVIPATH_NEW_API", "true").lower() == "true"

if ENVIPATH_NEW_API:
    ENVIPATH_API_URL = ENVIPATH_BASE_URL.rstrip("/") + "/api/legacy/"
else:
    ENVIPATH_API_URL = ENVIPATH_BASE_URL

BBD_PACKAGE_URI = "https://envipath.org/package/32de3cf4-e3e6-4168-956e-32fa5ddb0ce1"

ENVIPATH_USERNAME = os.getenv("ENVIPATH_USERNAME", "")
ENVIPATH_PASSWORD = os.getenv("ENVIPATH_PASSWORD", "")

# ─── Pipeline Parameters ─────────────────────────────────────────────────────
MAX_GENERATION_DEPTH = 3  # Recursive metabolism depth limit
MIN_HEAVY_ATOMS = 4       # Stop queueing intermediates smaller than this

# Reaction generation preserves RDKit canonical SMILES (isomeric=True), while
# deterministic Phase 1A curation (envibiosynth.build_depth1_corpus_variants)
# applies non-isomeric canonicalization ("non_isomeric") by default.
DEFAULT_CURATION_STEREO_POLICY = "non_isomeric"

# ─── Default Output Paths ────────────────────────────────────────────────────
OUTPUT_CSV_PATH = OUTPUT_DIR / "biotransformation_dataset.csv"
OUTPUT_JSONL_PATH = OUTPUT_DIR / "biotransformation_dataset.jsonl"
USPTO_OUTPUT_PATH = OUTPUT_DIR / "biotrans_pubchem_pesticides.txt"


def ensure_dirs() -> None:
    """Create the default data and output directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
