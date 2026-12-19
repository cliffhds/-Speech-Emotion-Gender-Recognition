"""Audio preprocessing and feature extraction matching the training notebook
(`DeepLearning(modelling).ipynb`): MFCC + delta + delta-delta and 12 prosodic features."""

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
    """Loaded preprocessing configuration, label map, and train-set z-score statistics."""

    config: dict[str, Any]
    label_maps: dict[str, Any]
    mfcc_mean: np.ndarray  # shape (1, 1, 1, 3): one value per channel
    mfcc_std: np.ndarray
    pro_mean: np.ndarray  # shape (1, 12)
    pro_std: np.ndarray
    id_to_emotion: dict[int, str]


@dataclass
class PreprocessedAudio:
    """Model inputs plus diagnostic arrays for plotting."""

    raw_duration_sec: float
    trimmed_duration_sec: float
    was_padded: bool
    was_cropped: bool
    pad_ratio: float
    sample_rate: int
    raw_audio: np.ndarray
    processed_audio: np.ndarray
    mfcc: np.ndarray
    delta: np.ndarray
    delta_delta: np.ndarray
    prosodic: np.ndarray  # un-normalised 12 features, for display
    mfcc_input: np.ndarray  # (1, 40, 94, 3), normalised
    prosodic_input: np.ndarray  # (1, 12), normalised


def load_preprocessing_artifacts(artifacts_dir: Path) -> PreprocessingArtifacts:
    """Load preprocessing_config.json, label_maps.json, and feature_normalization.npz."""
    with open(artifacts_dir / "preprocessing_config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    with open(artifacts_dir / "label_maps.json", "r", encoding="utf-8") as f:
        label_maps = json.load(f)
    with np.load(artifacts_dir / "feature_normalization.npz") as norm:
        mfcc_mean = norm["mfcc_mean"].astype(np.float32)
        mfcc_std = norm["mfcc_std"].astype(np.float32)
        pro_mean = norm["pro_mean"].astype(np.float32)
        pro_std = norm["pro_std"].astype(np.float32)
    id_to_emotion = {int(v): k for k, v in label_maps["emotion_to_id"].items()}
    return PreprocessingArtifacts(
        config=config,
        label_maps=label_maps,
        mfcc_mean=mfcc_mean,
        mfcc_std=mfcc_std,
        pro_mean=pro_mean,
        pro_std=pro_std,
        id_to_emotion=id_to_emotion,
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


def extract_prosodic(audio: np.ndarray, sr: int, n_fft: int, hop_length: int) -> np.ndarray:
    """12 prosodic features, identical to the training notebook.

    [f0_mean, f0_std, f0_min, f0_max, f0_range, f0_median, f0_slope,
     voiced_ratio, rms_mean, rms_std, zcr_mean, segments_per_sec]
    """
    f0, voiced_flag, _ = librosa.pyin(
        audio,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C6")),
        sr=sr,
        frame_length=n_fft,
        hop_length=hop_length,
    )
    f0 = np.asarray(f0, dtype=np.float32)
    voiced_flag = np.asarray(voiced_flag, dtype=bool)
    voiced_f0 = f0[voiced_flag & ~np.isnan(f0)]

    if voiced_f0.size > 0:
        f0_mean = float(np.mean(voiced_f0))
        f0_std = float(np.std(voiced_f0))
        f0_min = float(np.min(voiced_f0))
        f0_max = float(np.max(voiced_f0))
        f0_range = f0_max - f0_min
        f0_median = float(np.median(voiced_f0))
        diffs = np.diff(voiced_f0)
        f0_slope = float(np.mean(np.abs(diffs))) if diffs.size > 0 else 0.0
    else:
        f0_mean = f0_std = f0_min = f0_max = f0_range = f0_median = f0_slope = 0.0

    voiced_ratio = float(np.mean(voiced_flag.astype(float)))
    rms = librosa.feature.rms(y=audio, frame_length=n_fft, hop_length=hop_length)[0]
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))
    zcr = librosa.feature.zero_crossing_rate(
        audio, frame_length=n_fft, hop_length=hop_length
    )[0]
    zcr_mean = float(np.mean(zcr))

    n_segments = int(np.sum(np.diff(voiced_flag.astype(int)) == 1))
    duration_sec = len(audio) / sr
    segments_per_sec = float(n_segments) / duration_sec if duration_sec > 0 else 0.0

    return np.array(
        [f0_mean, f0_std, f0_min, f0_max, f0_range, f0_median, f0_slope,
         voiced_ratio, rms_mean, rms_std, zcr_mean, segments_per_sec],
        dtype=np.float32,
    )


def preprocess_audio(
    audio_source: str | Path | bytes,
    artifacts: PreprocessingArtifacts,
    filename_hint: str = "audio.wav",
) -> PreprocessedAudio:
    """Apply the exact training-time pipeline.

    1. Load mono 16 kHz  2. Trim silence (top_db=30)  3. Zero-pad or center-crop to 3 s
    4. Peak normalise  5. MFCC(40)+delta+delta-delta -> (40, 94, 3)  6. 12 prosodic features
    7. Z-score both with the TRAIN statistics (not statistics of the new clip).
    """
    cfg = artifacts.config
    sr = int(cfg["sample_rate"])
    n_samples = int(sr * float(cfg["duration_seconds"]))
    n_mfcc = int(cfg["n_mfcc"])
    n_fft = int(cfg["n_fft"])
    hop_length = int(cfg["hop_length"])
    top_db = int(cfg.get("trim_top_db", cfg.get("top_db", 30)))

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
        raise ValueError(f"Audio contains only silence after trimming (top_db={top_db}).")
    trimmed_duration_sec = float(len(trimmed_audio) / sr)

    was_padded = len(trimmed_audio) < n_samples
    was_cropped = len(trimmed_audio) > n_samples
    if was_padded:
        processed_audio = np.pad(trimmed_audio, (0, n_samples - len(trimmed_audio)))
    else:
        start = (len(trimmed_audio) - n_samples) // 2
        processed_audio = trimmed_audio[start : start + n_samples]
    pad_ratio = max(0, n_samples - len(trimmed_audio)) / n_samples

    peak = float(np.max(np.abs(processed_audio)))
    if peak > 0:
        processed_audio = processed_audio / peak
    processed_audio = processed_audio.astype(np.float32)

    mfcc = librosa.feature.mfcc(
        y=processed_audio, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length
    )
    delta = librosa.feature.delta(mfcc)
    delta_delta = librosa.feature.delta(mfcc, order=2)
    features = np.stack([mfcc, delta, delta_delta], axis=-1).astype(np.float32)

    expected_shape = tuple(int(d) for d in cfg.get("expected_feature_shape", (40, 94, 3)))
    if tuple(features.shape) != expected_shape:
        raise ValueError(f"Unexpected MFCC tensor shape {features.shape}; expected {expected_shape}.")

    prosodic = extract_prosodic(processed_audio, sr, n_fft, hop_length)

    mfcc_input = ((features[np.newaxis, ...] - artifacts.mfcc_mean) / artifacts.mfcc_std).astype(np.float32)
    prosodic_input = ((prosodic[np.newaxis, :] - artifacts.pro_mean) / artifacts.pro_std).astype(np.float32)

    return PreprocessedAudio(
        raw_duration_sec=raw_duration_sec,
        trimmed_duration_sec=trimmed_duration_sec,
        was_padded=was_padded,
        was_cropped=was_cropped,
        pad_ratio=float(pad_ratio),
        sample_rate=sr,
        raw_audio=raw_audio.astype(np.float32),
        processed_audio=processed_audio,
        mfcc=mfcc.astype(np.float32),
        delta=delta.astype(np.float32),
        delta_delta=delta_delta.astype(np.float32),
        prosodic=prosodic,
        mfcc_input=mfcc_input,
        prosodic_input=prosodic_input,
    )
