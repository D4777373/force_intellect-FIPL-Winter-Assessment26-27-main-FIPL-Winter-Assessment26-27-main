import os
from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parent.parent

load_dotenv(dotenv_path=ROOT_DIR / ".env")

DATA_DIR = ROOT_DIR / "data"
MODULES_DIR = DATA_DIR / "modules"
SCHEMA_DIR = DATA_DIR / "schema"
INDEX_DIR = ROOT_DIR / "index"

CANDIDATE_NAME = os.getenv(
    "CANDIDATE_NAME", "Unknown Candidate"
)

MODEL_PROVIDER = os.getenv(
    "MODEL_PROVIDER", "local"
)

MODEL_NAME = os.getenv(
    "MODEL_NAME", "baseline-v0"
)

VALID_MODULES = {
    "finance",
    "inventory",
    "sales",
    "procurement",
    "hr_payroll",
    "other",
}
