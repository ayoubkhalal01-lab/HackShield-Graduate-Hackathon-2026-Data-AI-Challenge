"""Configuration and repository paths for VeriClaim."""

from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = ROOT_DIR / "contracts"
DATA_DIR = ROOT_DIR / "data"
EVIDENCE_STORE_SCHEMA_PATH = CONTRACTS_DIR / "evidence-store.schema.json"
SAMPLE_CLAIM_DIR = DATA_DIR / "sample-claim"
SYNTHETIC_DATASET_DIR = DATA_DIR / "synthetic-dataset"

load_dotenv(ROOT_DIR / ".env")
