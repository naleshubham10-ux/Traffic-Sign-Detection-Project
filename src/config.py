"""
Central configuration for the PRAICP-1002 Traffic Sign Detection project.

Author : Keshav Waghmode, Sandip University, Nashik
Project: DataMites AI Capstone - PRAICP-1002-TrafSignDetc
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
# Extract PRAICP-1002-TrafSignDetc.zip so that the class folders sit somewhere
# under data/raw/  (any nesting depth works - the loader searches recursively).
RAW_DATA_DIR = DATA_DIR / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for _d in (RAW_DATA_DIR, MODELS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Image preprocessing
# ----------------------------------------------------------------------------
IMG_SIZE = 32                 # every image is resized to IMG_SIZE x IMG_SIZE
IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".ppm", ".pgm", ".tif", ".tiff", ".webp"}
USE_CLAHE = True              # contrast-limited histogram equalisation
MIN_IMAGES_PER_CLASS = 2      # classes with fewer images are dropped (cannot be split)

# ----------------------------------------------------------------------------
# Train / validation / test split
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20              # used only when the dataset has no separate test folder
VAL_SIZE = 0.15               # fraction of the training data used for validation

# ----------------------------------------------------------------------------
# Data augmentation (applied to the training set only)
# ----------------------------------------------------------------------------
AUGMENT = True
AUGMENT_TARGET_PER_CLASS = 300   # minority classes are augmented up to this count
MAX_ROTATION_DEG = 12
MAX_SHIFT_PX = 3
BRIGHTNESS_RANGE = (0.7, 1.3)
SCALE_RANGE = (0.9, 1.1)
# NOTE: no horizontal flips - flipping changes the meaning of many signs
# (e.g. "turn left" becomes "turn right").

# ----------------------------------------------------------------------------
# Feature extraction (classical ML)
# ----------------------------------------------------------------------------
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2),
                  block_norm="L2-Hys")
COLOR_HIST_BINS = 16           # bins per HSV channel
PCA_VARIANCE = 0.95            # keep components explaining 95 % of variance

# ----------------------------------------------------------------------------
# CNN (deep learning) settings
# ----------------------------------------------------------------------------
CNN_EPOCHS = 30
CNN_BATCH_SIZE = 64
CNN_LEARNING_RATE = 1e-3

# ----------------------------------------------------------------------------
# Saved artefacts
# ----------------------------------------------------------------------------
BEST_ML_MODEL_PATH = MODELS_DIR / "best_ml_pipeline.joblib"
CNN_MODEL_PATH = MODELS_DIR / "traffic_sign_cnn.keras"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
MODEL_COMPARISON_CSV = REPORTS_DIR / "model_comparison.csv"
