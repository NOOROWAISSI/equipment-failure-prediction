from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT_DIR / 'data' / 'raw'
PROCESSED_DATA_DIR = ROOT_DIR / 'data' / 'processed'
RESULTS_DIR = ROOT_DIR / 'results'
ARTIFACTS_DIR = ROOT_DIR / 'artifacts'
RANDOM_STATE = 42
