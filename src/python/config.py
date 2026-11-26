from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "Data" / "raw"
DERIVED_DIR = PROJECT_ROOT / "Data" / "derived"

DERIVED_DIR.mkdir(parents=True, exist_ok=True)
