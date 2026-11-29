from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODEL = ROOT / "models" / "steelscan.keras"
RESULTS = ROOT / "results"
GRAPHS = RESULTS / "graphs"
DATABASE = ROOT / "data" / "inspections.sqlite3"
LABELS = ("No Crack Detected", "Crack Detected")
SEED = 321
SIZE = 224
DECISION_THRESHOLD = 0.5
DATASET_URL = "https://zenodo.org/records/18731788"

# The app serves the newer independently evaluated checkpoint. The original
# training and evaluation commands still write the reproducible pilot run.
APP_MODEL = ROOT / "models" / "steelscan_texture.keras"
APP_RESULTS = RESULTS / "texture"
APP_SPLITS = APP_RESULTS / "holdout.csv"
APP_GRAPHS = APP_RESULTS / "graphs"
