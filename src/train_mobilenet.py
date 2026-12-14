
import json
import tensorflow as tf
from tensorflow.keras import layers, models

from src.config import (
    BATCH_SIZE, CLASS_LABELS_PATH, DATASET_PROCESSED_DIR,
    WASTE_MODEL_PATH, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS
)
from src.preprocessing import build_tf_dataset

# Save as a separate model. Existing model is safe.
NEW_MODEL_PATH = (
    WASTE_MODEL_PATH.parent /
    "waste_classifier_mobilenetv2_improved.keras"
)


def calculate_class_weights(class_names, train_dir):
    counts = []

    for class_name in class_names:
        class_dir = train_dir / class_name

        count = sum(
            1 for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in
            {".jpg", ".jpeg", ".png"}
        )

        counts.append(count)

    if any(count == 0 for count in counts):
        raise ValueError("One or more classes have no training images.")

    total = sum(counts)

    weights = [
        total / (len(class_names) * count)
        for count in counts
    ]

    print("\nTraining image counts:")
    print(dict(zip(class_names, counts)))

    print("\nClass weights:")
    print(dict(zip(class_names, weights)))

    return tf.constant(weights, dtype=tf.float32)


def build_transfer_model(num_classes):
    inputs = layers.Input(
        shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)
    )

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

    model = models.Model(
        inputs, outputs, name="SmartWaste_MobileNetV2_Improved"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def main():
    with CLASS_LABELS_PATH.open("r", encoding="utf-8") as f:
        label_map = json.load(f)

    class_names = [
        label_map[str(i)] for i in range(len(label_map))
    ]

    train_dir = DATASET_PROCESSED_DIR / "train"

    train_ds = build_tf_dataset(
        train_dir,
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

    # Calculate weights to give more importance to smaller classes.
    class_weights = calculate_class_weights(
        class_names, train_dir
    )

    # Add sample weights to the training dataset.
    def add_sample_weights(images, labels):
        class_ids = tf.argmax(
            labels, axis=1, output_type=tf.int32
        )
        sample_weights = tf.gather(class_weights, class_ids)

        return images, labels, sample_weights

    train_ds = train_ds.map(
        add_sample_weights,
        num_parallel_calls=tf.data.AUTOTUNE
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

    history_path = (
        NEW_MODEL_PATH.parent /
        "mobilenetv2_improved_training_history.json"
    )

    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history.history, f, indent=2)

    print("\nImproved training completed!")
    print("New model saved at:", NEW_MODEL_PATH)


if __name__ == "__main__":
    main()
