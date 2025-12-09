"""
Satellite Image Classifier (EuroSAT RGB)

End-to-end TensorFlow project to classify satellite land-use images
using a Convolutional Neural Network.

- Loads the EuroSAT dataset via tensorflow_datasets
- Splits into train/validation/test
- Builds and trains a CNN with data augmentation
- Evaluates on a held-out test set
- Saves the trained model
- Supports prediction on custom images

Author: Sahiya Surampudi s
"""

import os
import pathlib
from typing import Tuple, List

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow import keras
from tensorflow.keras import layers


# -----------------------------
# Configuration
# -----------------------------
IMG_SIZE = 64          # EuroSAT RGB images are 64x64
BATCH_SIZE = 64
EPOCHS = 20
MODEL_PATH = "satellite_classifier.h5"
RANDOM_SEED = 42


# -----------------------------
# Data loading & preprocessing
# -----------------------------

def load_eurosat_dataset() -> Tuple[tf.data.Dataset, tfds.core.DatasetInfo]:
    """
    Load the EuroSAT dataset (RGB version) from tensorflow_datasets.

    Returns:
        dataset: tf.data.Dataset with (image, label) pairs.
        info:    DatasetInfo object with metadata (including class names).
    """
    dataset, info = tfds.load(
        "eurosat",
        split="train",
        as_supervised=True,
        with_info=True
    )
    return dataset, info


def split_dataset(
    dataset: tf.data.Dataset,
    info: tfds.core.DatasetInfo,
    train_frac: float = 0.7,
    val_frac: float = 0.15
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    Split the dataset into train, validation, and test splits.

    Args:
        dataset:   Original tf.data.Dataset.
        info:      DatasetInfo, used to get number of examples.
        train_frac: Fraction of data for training.
        val_frac:   Fraction of data for validation.

    Returns:
        train_ds, val_ds, test_ds
    """
    num_examples = info.splits["train"].num_examples
    num_train = int(train_frac * num_examples)
    num_val = int(val_frac * num_examples)

    dataset = dataset.shuffle(num_examples, seed=RANDOM_SEED, reshuffle_each_iteration=False)

    train_ds = dataset.take(num_train)
    val_ds = dataset.skip(num_train).take(num_val)
    test_ds = dataset.skip(num_train + num_val)

    return train_ds, val_ds, test_ds


def preprocess_image(image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Resize and normalize the image.

    Args:
        image: [H, W, 3] uint8 tensor.
        label: scalar int32 label.

    Returns:
        (image, label) with image float32 in [0, 1].
    """
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def prepare_dataset(
    dataset: tf.data.Dataset,
    shuffle: bool = False
) -> tf.data.Dataset:
    """
    Apply preprocessing, shuffle (optional), batch, and prefetch.

    Args:
        dataset: tf.data.Dataset of (image, label).
        shuffle: Whether to shuffle the dataset.

    Returns:
        Prepared dataset ready for model.fit.
    """
    ds = dataset.map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(1000, seed=RANDOM_SEED)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


# -----------------------------
# Model definition
# -----------------------------

def build_model(num_classes: int) -> keras.Model:
    """
    Build a CNN model with data augmentation for satellite image classification.

    Args:
        num_classes: Number of target classes.

    Returns:
        Compiled Keras model.
    """
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = data_augmentation(inputs)

    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="satellite_image_classifier")

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# -----------------------------
# Training & evaluation helpers
# -----------------------------

def plot_training_history(history: keras.callbacks.History) -> None:
    """
    Plot training & validation accuracy and loss curves.

    Args:
        history: History object returned by model.fit().
    """
    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])

    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 4))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Train Accuracy")
    plt.plot(epochs_range, val_acc, label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training & Validation Accuracy")
    plt.legend()

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Train Loss")
    plt.plot(epochs_range, val_loss, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss")
    plt.legend()

    plt.tight_layout()
    plt.show()


def evaluate_on_test_set(
    model: keras.Model,
    test_ds: tf.data.Dataset,
    class_names: List[str]
) -> None:
    """
    Evaluate the model on the test set and optionally show a confusion matrix.

    Args:
        model: Trained Keras model.
        test_ds: Prepared test dataset.
        class_names: List of class names corresponding to label indices.
    """
    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    # Build confusion matrix
    y_true = []
    y_pred = []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=len(class_names)).numpy()

    plt.figure(figsize=(8, 8))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=90)
    plt.yticks(tick_marks, class_names)

    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()


# -----------------------------
# Inference on custom images
# -----------------------------

def load_and_preprocess_image(path: str) -> np.ndarray:
    """
    Load an image from disk and preprocess it for prediction.

    Args:
        path: Path to the image file.

    Returns:
        Numpy array of shape (1, IMG_SIZE, IMG_SIZE, 3) ready for model.predict().
    """
    img = keras.utils.load_img(path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = keras.utils.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def predict_image(
    model: keras.Model,
    img_path: str,
    class_names: List[str]
) -> None:
    """
    Predict the class of a single image and print the result.

    Args:
        model: Trained Keras model.
        img_path: Path to the image file.
        class_names: List of class names.
    """
    if not os.path.exists(img_path):
        print(f"Image not found: {img_path}")
        return

    img_array = load_and_preprocess_image(img_path)
    preds = model.predict(img_array)
    predicted_idx = np.argmax(preds[0])
    predicted_label = class_names[predicted_idx]
    confidence = preds[0][predicted_idx]

    print(f"Image: {img_path}")
    print(f"Predicted class: {predicted_label} (confidence: {confidence:.2f})")


# -----------------------------
# Main entry point
# -----------------------------

def main():
    # 1. Load dataset and metadata
    dataset, info = load_eurosat_dataset()
    class_names = info.features["label"].names
    num_classes = len(class_names)

    print("Loaded EuroSAT dataset.")
    print(f"Number of classes: {num_classes}")
    print("Classes:", class_names)

    # 2. Split data
    train_raw, val_raw, test_raw = split_dataset(dataset, info)
    train_ds = prepare_dataset(train_raw, shuffle=True)
    val_ds = prepare_dataset(val_raw, shuffle=False)
    test_ds = prepare_dataset(test_raw, shuffle=False)

    # 3. Build model
    model = build_model(num_classes)
    model.summary()

    # 4. Train model
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    # 5. Visualize training history
    plot_training_history(history)

    # 6. Evaluate on test set
    evaluate_on_test_set(model, test_ds, class_names)

    # 7. Save model
    model.save(MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")

    # 8. Optional: run a demo prediction
    example_image = "example_satellite_image.jpg"  # replace with your own path
    if os.path.exists(example_image):
        predict_image(model, example_image, class_names)
    else:
        print(
            "\nTo test custom predictions, place an image on disk and call:\n"
            "    predict_image(model, 'path/to/image.jpg', class_names)\n"
        )


if __name__ == "__main__":
    main()
