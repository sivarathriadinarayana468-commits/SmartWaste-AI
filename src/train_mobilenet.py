import json
import tensorflow as tf
from tensorflow.keras import layers, models

from src.config import (
    BATCH_SIZE, CLASS_LABELS_PATH, DATASET_PROCESSED_DIR,
    WASTE_MODEL_PATH, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS
)
from src.preprocessing import build_tf_dataset

NEW_MODEL_PATH = WASTE_MODEL_PATH.parent / "waste_classifier_mobilenetv2.keras"

def build_transfer_model(num_classes):
    inputs = layers.Input(
        shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)
    )

    # Dataset images are already scaled to 0-1.
    # MobileNetV2 expects -1 to +1.
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)

    base_model = tf.keras.applications.MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)
    )

    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="SmartWaste_MobileNetV2")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def main():
    with CLASS_LABELS_PATH.open("r", encoding="utf-8") as f:
        label_map = json.load(f)

    class_names = [label_map[str(i)] for i in range(len(label_map))]

    train_ds = build_tf_dataset(
        DATASET_PROCESSED_DIR / "train",
        class_names,
        batch_size=BATCH_SIZE,
        augment=True,
        shuffle=True
    )

    val_ds = build_tf_dataset(
        DATASET_PROCESSED_DIR / "val",
        class_names,
        batch_size=BATCH_SIZE,
        augment=False,
        shuffle=False
    )

    model = build_transfer_model(len(class_names))
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(NEW_MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        callbacks=callbacks
    )

    with (NEW_MODEL_PATH.parent / "mobilenetv2_training_history.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(history.history, f, indent=2)

    print("\nTraining completed!")
    print("New model saved at:", NEW_MODEL_PATH)


if __name__ == "__main__":
    main()
