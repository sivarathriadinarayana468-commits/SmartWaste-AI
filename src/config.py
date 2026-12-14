from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_RAW_DIR = BASE_DIR / "dataset" / "raw" / "dataset-resized"
DATASET_PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "project_report" / "figures"

IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)

BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-3
RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

CONFIDENCE_THRESHOLD = 0.55
PLASTIC_CONDITION_THRESHOLD = 0.60

TARGET_CATEGORIES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]

PLASTIC_CONDITION_CLASSES = [
    "Clean Plastic",
    "Dirty Plastic",
]

WASTE_MODEL_PATH = MODELS_DIR / "waste_classifier.keras"
MOBILENET_MODEL_PATH = MODELS_DIR / "waste_classifier_mobilenetv2_improved.keras"

PLASTIC_MODEL_PATH = MODELS_DIR / "plastic_condition_classifier.keras"
CLASS_LABELS_PATH = MODELS_DIR / "class_labels.json"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
