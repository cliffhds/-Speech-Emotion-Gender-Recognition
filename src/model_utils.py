"""Model loading and inference for the emotion-only multi-input CNN."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.audio_pipeline import PreprocessedAudio, PreprocessingArtifacts


def load_cnn_model(model_path: Path) -> keras.Model:
    """Load the saved native-Keras (.keras) model. Needs Keras 3.x (see requirements.txt)."""
    return keras.models.load_model(str(model_path), compile=False)


def predict_emotion(
    model: keras.Model,
    prep: PreprocessedAudio,
    artifacts: PreprocessingArtifacts,
) -> dict[str, Any]:
    """Run inference on the two model inputs (MFCC tensor and prosodic vector)."""
    probs = np.asarray(
        model.predict([prep.mfcc_input, prep.prosodic_input], verbose=0)[0],
        dtype=np.float32,
    )
    emotion_id = int(np.argmax(probs))
    return {
        "emotion_prediction": artifacts.id_to_emotion[emotion_id],
        "emotion_confidence": float(probs[emotion_id]),
        "emotion_probabilities": {
            artifacts.id_to_emotion[i]: float(probs[i]) for i in range(len(probs))
        },
        "tf_version": tf.__version__,
    }
