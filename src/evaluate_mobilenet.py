import json
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix
)
from src.config import (
    DATASET_PROCESSED_DIR, CLASS_LABELS_PATH
)
from src.preprocessing import build_tf_dataset

MODEL_PATH = "models/waste_classifier_mobilenetv2_improved.keras"

with open(CLASS_LABELS_PATH, "r", encoding="utf-8") as f:
    label_map = json.load(f)

class_names = [label_map[str(i)] for i in range(len(label_map))]

test_ds = build_tf_dataset(
    DATASET_PROCESSED_DIR / "test",
    class_names,
    augment=False,
    shuffle=False
)

model = tf.keras.models.load_model(MODEL_PATH)

y_true = []
y_pred = []

for images, labels in test_ds:
    predictions = model.predict(images, verbose=0)
    y_true.extend(tf.argmax(labels, axis=1).numpy())
    y_pred.extend(predictions.argmax(axis=1))

accuracy = accuracy_score(y_true, y_pred)
report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)
matrix = confusion_matrix(y_true, y_pred)

print("\nTEST ACCURACY:", round(accuracy * 100, 2), "%")
print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_true, y_pred,
    target_names=class_names,
    zero_division=0
))
print("\nCONFUSION MATRIX:")
print(matrix)

with open("models/mobilenetv2_improved_test_metrics.json", "w") as f:
    json.dump({
        "test_accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": matrix.tolist()
    }, f, indent=2)

print("\nEvaluation results saved successfully!")
