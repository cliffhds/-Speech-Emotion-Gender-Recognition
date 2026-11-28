"""Model loading and inference helpers compatible with TF 2.10+ and Keras 3."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from src.audio_pipeline import PreprocessingArtifacts


def build_emotion_gender_cnn(
    input_shape: tuple[int, int, int] = (40, 94, 3),
    num_emotions: int = 3,
    num_genders: int = 2,
) -> keras.Model:
    """
    Reconstruct the exact 2D multi-output CNN defined in DeepLearning(EDA+MODEL).ipynb.
    Used as a clean fallback if Keras 3 encounters Keras 2 HDF5 deserialization differences.
    """
    inputs = keras.Input(shape=input_shape, name="mfcc_input")
    x = layers.GaussianNoise(0.03, name="feature_noise")(inputs)

    for filters, dropout_rate in [(16, 0.20), (32, 0.25), (64, 0.30)]:
        x = layers.Conv2D(
            filters=filters,
            kernel_size=(3, 3),
            padding="same",
            use_bias=False,
            kernel_regularizer=regularizers.l2(1e-4),
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(pool_size=(2, 2))(x)
        x = layers.Dropout(dropout_rate)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.40)(x)

    emotion_output = layers.Dense(
        num_emotions, activation="softmax", name="emotion_output"
    )(x)
    gender_output = layers.Dense(
        num_genders, activation="softmax", name="gender_output"
    )(x)

    return keras.Model(
        inputs=inputs,
        outputs={"emotion_output": emotion_output, "gender_output": gender_output},
        name="speech_emotion_gender_cnn",
    )


def load_cnn_model(
    model_path: Path,
    artifacts: PreprocessingArtifacts,
) -> tuple[keras.Model, str]:
    """
    Load the trained Keras HDF5 model.
    Returns (model, load_mode) so diagnostics know whether direct load or weight reload ran.
    """
    try:
        model = keras.models.load_model(str(model_path), compile=False)
        return model, "direct_load_model"
    except Exception:
        expected_shape = tuple(
            int(dim) for dim in artifacts.config["expected_feature_shape"]
        )
        model = build_emotion_gender_cnn(
            input_shape=expected_shape,
            num_emotions=len(artifacts.id_to_emotion),
            num_genders=len(artifacts.id_to_gender),
        )
        model.load_weights(str(model_path))
        return model, "rebuilt_architecture_load_weights"


def predict_emotion_and_gender(
    model: keras.Model,
    model_input: np.ndarray,
    artifacts: PreprocessingArtifacts,
) -> dict[str, Any]:
    """Run inference on a normalized (1, 40, 94, 3) tensor and format probabilities."""
    output = model.predict(model_input, verbose=0)
    if isinstance(output, dict):
        emotion_probs = np.asarray(output["emotion_output"][0], dtype=np.float32)
        gender_probs = np.asarray(output["gender_output"][0], dtype=np.float32)
    else:
        output_map = dict(zip(model.output_names, output))
        emotion_probs = np.asarray(output_map["emotion_output"][0], dtype=np.float32)
        gender_probs = np.asarray(output_map["gender_output"][0], dtype=np.float32)

    emotion_id = int(np.argmax(emotion_probs))
    gender_id = int(np.argmax(gender_probs))

    return {
        "emotion_prediction": artifacts.id_to_emotion[emotion_id],
        "emotion_confidence": float(emotion_probs[emotion_id]),
        "gender_prediction": artifacts.id_to_gender[gender_id],
        "gender_confidence": float(gender_probs[gender_id]),
        "emotion_probabilities": {
            artifacts.id_to_emotion[i]: float(emotion_probs[i])
            for i in range(len(emotion_probs))
        },
        "gender_probabilities": {
            artifacts.id_to_gender[i]: float(gender_probs[i])
            for i in range(len(gender_probs))
        },
        "tf_version": tf.__version__,
    }
