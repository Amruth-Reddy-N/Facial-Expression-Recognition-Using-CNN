
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
TRAIN_DIR = DATA_PROCESSED / "train"
VAL_DIR = DATA_PROCESSED / "val"

ARTIFACTS = ROOT / "artifacts"
WEIGHTS_PATH = ARTIFACTS / "fer_cnn.h5"
LABELS_PATH = ARTIFACTS / "labels.json"
HISTORY_PATH = ARTIFACTS / "history.json"
REPORT_PATH = ARTIFACTS / "report.txt"

# Training hyperparameters
IMG_SIZE = (48, 48)
BATCH_SIZE = 64
EPOCHS = 25
VAL_SPLIT = 0.15  # used only when splitting from CSV
AUGMENT = True
