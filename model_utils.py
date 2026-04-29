"""
Model and preprocessing helpers for the emotion detector.
"""

from __future__ import annotations

import os

import cv2
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tf_keras as keras  # noqa: E402  (import after env vars are set)

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
EMOTION_COLORS = {
    "Angry": (0, 0, 220),
    "Disgust": (0, 140, 0),
    "Fear": (180, 0, 180),
    "Happy": (0, 200, 255),
    "Sad": (220, 100, 0),
    "Surprise": (0, 200, 200),
    "Neutral": (150, 150, 150),
}
EMOTION_EMOJIS = {
    "Angry": "😠",
    "Disgust": "🤢",
    "Fear": "😨",
    "Happy": "😄",
    "Sad": "😢",
    "Surprise": "😲",
    "Neutral": "😐",
}
INPUT_SIZE = (32, 32)


def build_and_load(weights_path: str) -> keras.Model:
    """Reconstruct the CNN architecture and load weights from an h5 file."""
    from tf_keras import layers

    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=(32, 32, 1), name="conv2d_1"),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2d_2"),
        layers.MaxPooling2D(2, 2, name="max_pooling2d_1"),
        layers.Dropout(0.25, name="dropout_1"),
        layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="conv2d_3"),
        layers.MaxPooling2D(2, 2, name="max_pooling2d_2"),
        layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="conv2d_4"),
        layers.MaxPooling2D(2, 2, name="max_pooling2d_3"),
        layers.Dropout(0.25, name="dropout_2"),
        layers.Flatten(name="flatten_1"),
        layers.Dense(1024, activation="relu", name="dense_1"),
        layers.Dropout(0.5, name="dropout_3"),
        layers.Dense(7, activation="softmax", name="dense_2"),
    ])
    model.load_weights(weights_path)
    return model


def preprocess_face(face_gray: np.ndarray) -> np.ndarray:
    resized = cv2.resize(face_gray, INPUT_SIZE)
    normalized = resized.astype("float32") / 255.0
    return normalized.reshape(1, 32, 32, 1)