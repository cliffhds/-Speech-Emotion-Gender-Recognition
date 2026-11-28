"""Audio preprocessing and MFCC feature extraction matching the training pipeline."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np


@dataclass(frozen=True)
class PreprocessingArtifacts:
    """Loaded preprocessing configuration, label maps, and z-score statistics."""

    config: dict[str, Any]
    label_maps: dict[str, Any]
    mean: np.ndarray
    std: np.ndarray
    id_to_emotion: dict[int, str]
    id_to_gender: dict[int, str]


@dataclass
class PreprocessedAudio:
    """Container holding the model input tensor plus diagnostic audio/feature arrays."""

    raw_duration_sec: float
    trimmed_duration_sec: float
    was_padded: bool
    was_cropped: bool
    sample_rate: int
    raw_audio: np.ndarray
    processed_audio: np.ndarray
    mfcc: np.ndarray
    delta: np.ndarray
    delta_delta: np.ndarray
    model_input: np.ndarray


def load_preprocessing_artifacts(artifacts_dir: Path) -> PreprocessingArtifacts:
    """Load preprocessing_config.json, label_maps.json, and mfcc_normalization.npz."""
    with open(artifacts_dir / "preprocessing_config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    with open(artifacts_dir / "label_maps.json", "r", encoding="utf-8") as f:
        label_maps = json.load(f)
    with np.load(artifacts_dir / "mfcc_normalization.npz") as norm_data:
        mean = norm_data["mean"].astype(np.float32)
        std = norm_data["std"].astype(np.float32)

    id_to_emotion = {int(v): k for k, v in label_maps["emotion_to_id"].items()}
    id_to_gender = {int(v): k for k, v in label_maps["gender_to_id"].items()}

    return PreprocessingArtifacts(
        config=config,
        label_maps=label_maps,
        mean=mean,
        std=std,
        id_to_emotion=id_to_emotion,
        id_to_gender=id_to_gender,
    )


def _load_audio_from_bytes(audio_bytes: bytes, suffix: str, target_sr: int) -> np.ndarray:
    """Write uploaded/recorded bytes to a temporary file so librosa can decode any format."""
    clean_suffix = suffix if suffix.startswith(".") else f".{suffix}" if suffix else ".wav"
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=clean_suffix) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        audio, _ = librosa.load(tmp_path, sr=target_sr, mono=True)
        return audio
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def preprocess_audio(
    audio_source: str | Path | bytes,
    artifacts: PreprocessingArtifacts,
    filename_hint: str = "audio.wav",
) -> PreprocessedAudio:
    """
    Apply the exact training-time audio & MFCC pipeline:
    1. Load as mono at 16,000 Hz
    2. Trim leading/trailing silence (top_db=30)
    3. Pad with zeros (<3.0s) or center-crop (>3.0s) to 48,000 samples
    4. Peak normalize to [-1, 1]
    5. Extract 40 MFCCs + delta + delta-delta -> (40, 94, 3)
    6. Apply training-set z-score normalization -> (1, 40, 94, 3)
    """
    cfg = artifacts.config
    sr = int(cfg["sample_rate"])
    duration_sec = float(cfg["duration_seconds"])
    n_samples = int(sr * duration_sec)
    n_mfcc = int(cfg["n_mfcc"])
    n_fft = int(cfg["n_fft"])
    hop_length = int(cfg["hop_length"])
    top_db = int(cfg["top_db"])
    expected_shape = tuple(int(dim) for dim in cfg["expected_feature_shape"])

    if isinstance(audio_source, (str, Path)):
        raw_audio, _ = librosa.load(str(audio_source), sr=sr, mono=True)
    elif isinstance(audio_source, (bytes, bytearray)):
        suffix = Path(filename_hint).suffix or ".wav"
        raw_audio = _load_audio_from_bytes(bytes(audio_source), suffix=suffix, target_sr=sr)
    else:
        raise TypeError(f"Unsupported audio source type: {type(audio_source)}")

    if raw_audio.size == 0:
        raise ValueError("Audio file is empty or could not be decoded.")

    raw_duration_sec = float(len(raw_audio) / sr)

    trimmed_audio, _ = librosa.effects.trim(raw_audio, top_db=top_db)
    if trimmed_audio.size == 0:
        raise ValueError("Audio contains only silence after trimming (top_db=30).")

    trimmed_duration_sec = float(len(trimmed_audio) / sr)

    was_padded = len(trimmed_audio) < n_samples
    was_cropped = len(trimmed_audio) > n_samples

    if was_padded:
        processed_audio = np.pad(trimmed_audio, (0, n_samples - len(trimmed_audio)))
    else:
        start = (len(trimmed_audio) - n_samples) // 2
        processed_audio = trimmed_audio[start : start + n_samples]

    peak = float(np.max(np.abs(processed_audio)))
    if peak > 0:
        processed_audio = processed_audio / peak
    processed_audio = processed_audio.astype(np.float32)

    mfcc = librosa.feature.mfcc(
        y=processed_audio,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    delta = librosa.feature.delta(mfcc)
    delta_delta = librosa.feature.delta(mfcc, order=2)

    features = np.stack([mfcc, delta, delta_delta], axis=-1).astype(np.float32)
    if tuple(features.shape) != expected_shape:
        raise ValueError(
            f"Unexpected MFCC tensor shape {features.shape}; expected {expected_shape}."
        )

    model_input = ((features[np.newaxis, ...] - artifacts.mean) / artifacts.std).astype(
        np.float32
    )

    return PreprocessedAudio(
        raw_duration_sec=raw_duration_sec,
        trimmed_duration_sec=trimmed_duration_sec,
        was_padded=was_padded,
        was_cropped=was_cropped,
        sample_rate=sr,
        raw_audio=raw_audio.astype(np.float32),
        processed_audio=processed_audio,
        mfcc=mfcc.astype(np.float32),
        delta=delta.astype(np.float32),
        delta_delta=delta_delta.astype(np.float32),
        model_input=model_input,
    )
