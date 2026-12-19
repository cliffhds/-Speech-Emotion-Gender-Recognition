"""Gender prediction with the MFCC-only gender CNN trained in the modelling notebook.

The notebook trains this model on the same 697 clips and the same group-based split as the
emotion model, with its own train-only z-score statistics. Files in `artifacts/gender_model/`:
`gender_cnn_best.keras` and `gender_mfcc_normalization.npz`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from src.audio_pipeline import PreprocessedAudio

GENDER_ID_TO_LABEL = {0: "female", 1: "male"}
MODEL_FILENAME = "gender_cnn_best.keras"
NORM_FILENAME = "gender_mfcc_normalization.npz"


@dataclass(frozen=True)
class GenderBundle:
    model: keras.Model
    mean: np.ndarray  # shape (1, 1, 1, 3)
    std: np.ndarray
    load_mode: str


def _build_architecture(input_shape=(40, 94, 3)) -> keras.Model:
    """Rebuild the gender CNN; used only if direct loading fails in another Keras version."""
    inputs = keras.Input(shape=input_shape, name="mfcc_input")
    x = layers.GaussianNoise(0.03)(inputs)
    for filters, dropout_rate in [(16, 0.20), (32, 0.25), (64, 0.30)]:
        x = layers.Conv2D(
            filters, 3, padding="same", use_bias=False,
            kernel_regularizer=regularizers.l2(1e-4),
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(dropout_rate)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.40)(x)
    out = layers.Dense(2, activation="softmax", name="gender_output")(x)
    return keras.Model(inputs, out, name="gender_cnn")


def load_gender_bundle(gender_dir: Path) -> GenderBundle:
    """Load the gender model and its own z-score statistics."""
    model_path = gender_dir / MODEL_FILENAME
    try:
        model = keras.models.load_model(str(model_path), compile=False)
        mode = "direct_load_model"
    except Exception:
        model = _build_architecture()
        model.load_weights(str(model_path))
        mode = "rebuilt_architecture_load_weights"
    with np.load(gender_dir / NORM_FILENAME) as norm:
        mean = norm["mfcc_mean"].astype(np.float32)
        std = norm["mfcc_std"].astype(np.float32)
    return GenderBundle(model=model, mean=mean, std=std, load_mode=mode)


def predict_gender(bundle: GenderBundle, prep: PreprocessedAudio) -> dict[str, Any]:
    """Predict gender from the un-normalised MFCC/delta/delta-delta of the same audio.

    The gender model has its own normalisation statistics, so the raw features are
    re-normalised here instead of reusing the emotion model's input.
    """
    feats = np.stack([prep.mfcc, prep.delta, prep.delta_delta], axis=-1)[np.newaxis, ...]
    x = ((feats - bundle.mean) / bundle.std).astype(np.float32)
    probs = np.asarray(bundle.model.predict(x, verbose=0)[0], dtype=np.float32)
    gid = int(np.argmax(probs))
    return {
        "gender_prediction": GENDER_ID_TO_LABEL[gid],
        "gender_confidence": float(probs[gid]),
        "gender_probabilities": {GENDER_ID_TO_LABEL[i]: float(probs[i]) for i in range(len(probs))},
    }
