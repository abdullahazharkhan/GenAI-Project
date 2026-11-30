"""Shared file locations and defaults. Every script imports from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
OUTPUTS = ROOT / "outputs"

# Raw inputs (written by scripts/01_download_data.py)
MORPH_FILE = RAW / "quran-morphology.txt"
WBW_DIR = RAW / "wbw"
TRANS_DIR = RAW / "translations"

# Processed data (written by scripts/02_build_dataset.py)
VERSES = PROCESSED / "verses.jsonl"
LEXICON = PROCESSED / "lexicon.json"
TRAIN = PROCESSED / "train.jsonl"
DEV = PROCESSED / "dev.jsonl"
TEST = PROCESSED / "test.jsonl"

# Hand-written inputs that ship with the repository
CONTESTED_TERMS = DATA / "contested_terms.json"
OOD_SAMPLES = DATA / "ood" / "classical_samples.tsv"

DEFAULT_MODEL = r"C:\Users\23K-0691\Desktop\GenAI-Project\models\qwen3.5-9b"
ADAPTER_DIR = OUTPUTS / "adapter"

# Chunking: how many words the model glosses per request, and how many
# neighbouring words on each side it sees as context.
CHUNK_SIZE = 10
CONTEXT_PAD = 15
