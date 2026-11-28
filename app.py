"""Streamlit deployment app for Multi-Task Speech Emotion & Gender Recognition."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.audio_pipeline import (
    PreprocessedAudio,
    load_preprocessing_artifacts,
    preprocess_audio,
)
from src.model_utils import load_cnn_model, predict_emotion_and_gender
from src.visualizations import (
    EMOTION_COLORS,
    GENDER_COLORS,
    plot_mfcc_channels,
    plot_probability_bars,
    plot_waveforms,
)

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
SAMPLES_DIR = ROOT_DIR / "sample_audio"

EMOTION_BADGES = {
    "angry": "😠 Angry",
    "happy": "😊 Happy",
    "sad": "😢 Sad",
}

GENDER_BADGES = {
    "female": "👩 Female",
    "male": "👨 Male",
}

st.set_page_config(
    page_title="Speech Emotion & Gender Recognition | Group 8",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .metric-card {
        background: rgba(100, 116, 139, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 12px;
        padding: 1rem 1.2rem;
    }
    .pred-title {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.75;
        margin-bottom: 0.25rem;
    }
    .pred-value {
        font-size: 1.85rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading CNN model & preprocessing artifacts...")
def get_runtime_bundle():
    artifacts = load_preprocessing_artifacts(ARTIFACTS_DIR)
    model, _ = load_cnn_model(ARTIFACTS_DIR / "emotion_gender_cnn.h5", artifacts)
    return artifacts, model


@st.cache_data
def load_app_metadata():
    with open(ARTIFACTS_DIR / "test_metrics.json", "r", encoding="utf-8") as f:
        test_metrics = json.load(f)
    with open(SAMPLES_DIR / "samples_manifest.json", "r", encoding="utf-8") as f:
        samples_manifest = json.load(f)
    return test_metrics, samples_manifest


artifacts, model = get_runtime_bundle()
test_metrics, samples_manifest = load_app_metadata()


def render_sidebar():
    with st.sidebar:
        st.title("🎙️ SER Multi-Output CNN")
        st.caption("IS794 Deep Learning — Group 8 (Emotion), Class A")

        st.divider()
        st.subheader("Model Snapshot")
        c1, c2 = st.columns(2)
        c1.metric(
            "Emotion Acc",
            f"{test_metrics['emotion_test_accuracy'] * 100:.1f}%",
            f"+{(test_metrics['emotion_test_accuracy'] - test_metrics['majority_class_baseline_train']) * 100:.1f}% vs base",
        )
        c2.metric("Gender Acc", "82.0%", f"n={test_metrics['test_samples']}")

        st.markdown(
            """
            **Pipeline Specs:**
            - Sample Rate: `16,000 Hz` (mono)
            - Window: `3.0 s` (`48,000` samples)
            - Features: `40 MFCC + Δ + ΔΔ` → `(40, 94, 3)`
            - Silence Trim: `top_db = 30`
            - Normalization: Train-set z-score
            """
        )

        st.divider()
        st.subheader("Bilingual Dataset Context")
        st.info(
            "Trained on **699 WAV clips** across **28 unique speakers**: "
            "24 English RAVDESS studio actors (`82.4%`) and 4 Indonesian manual "
            "recordings (`17.6%`, *friend_dataset*)."
        )

        with st.expander("Team Members (Group 8)"):
            st.markdown(
                """
                - **Ranita Ivana Kols** (`00000133120`)
                - **Annisa Illiyina** (`00000135962`)
                - **Clifford Henry Daniel Sumampouw** (`00000124470`)
                - **Gabriela Zahrafani** (`00000128080`)
                - **Nadine Febrianti** (`00000136270`)
                """
            )


def render_inference_result(
    prep: PreprocessedAudio,
    result: dict,
    ground_truth: dict | None = None,
):
    emo_label = result["emotion_prediction"]
    gen_label = result["gender_prediction"]

    c1, c2, c3 = st.columns([1.2, 1.2, 1.0])
    with c1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="pred-title">Predicted Emotion</div>
                <div class="pred-value">{EMOTION_BADGES.get(emo_label, emo_label.title())}</div>
                <div>Confidence: <strong>{result['emotion_confidence'] * 100:.1f}%</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="pred-title">Predicted Gender</div>
                <div class="pred-value">{GENDER_BADGES.get(gen_label, gen_label.title())}</div>
                <div>Confidence: <strong>{result['gender_confidence'] * 100:.1f}%</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        window_note = (
            "Zero-padded to 3.0s"
            if prep.was_padded
            else "Center-cropped to 3.0s"
            if prep.was_cropped
            else "Exact 3.0s"
        )
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="pred-title">Audio Preprocessing</div>
                <div class="pred-value" style="font-size:1.35rem;">{prep.raw_duration_sec:.2f}s → 3.00s</div>
                <div>After trim: {prep.trimmed_duration_sec:.2f}s ({window_note})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if ground_truth is not None:
        emo_match = emo_label == ground_truth["true_emotion"]
        gen_match = gen_label == ground_truth["true_gender"]
        lang_text = "English (Studio)" if ground_truth["language"] == "en" else "Indonesian (Manual)"
        msg = (
            f"**Ground Truth:** Emotion = `{ground_truth['true_emotion'].title()}` "
            f"({'✅ Match' if emo_match else '❌ Mismatch'}) | "
            f"Gender = `{ground_truth['true_gender'].title()}` "
            f"({'✅ Match' if gen_match else '❌ Mismatch'}) | "
            f"Source: `{ground_truth['speaker_id']}` ({lang_text})"
        )
        if emo_match and gen_match:
            st.success(msg)
        else:
            st.info(msg)

    p1, p2 = st.columns(2)
    with p1:
        st.plotly_chart(
            plot_probability_bars(
                result["emotion_probabilities"],
                EMOTION_COLORS,
                "Emotion Probability Distribution",
            ),
            use_container_width=True,
        )
    with p2:
        st.plotly_chart(
            plot_probability_bars(
                result["gender_probabilities"],
                GENDER_COLORS,
                "Gender Probability Distribution",
            ),
            use_container_width=True,
        )

    st.subheader("Acoustic Signal & 3-Channel CNN Input Features")
    st.plotly_chart(
        plot_waveforms(prep.raw_audio, prep.processed_audio, prep.sample_rate),
        use_container_width=True,
    )
    st.plotly_chart(
        plot_mfcc_channels(prep.mfcc, prep.delta, prep.delta_delta),
        use_container_width=True,
    )


def render_live_inference():
    st.title("🎙️ Live Speech Emotion & Gender Inference")
    st.markdown(
        "Test the trained 2D multi-output CNN (`speech_emotion_gender_cnn`) using a curated "
        "test clip, an uploaded audio file, or a live microphone recording."
    )

    input_mode = st.radio(
        "Choose Audio Source",
        options=[
            "🎧 Try Built-in Test Set Samples",
            "📁 Upload Audio File",
            "🎤 Record from Microphone",
        ],
        horizontal=True,
    )

    audio_bytes: bytes | None = None
    audio_path: Path | None = None
    filename_hint = "audio.wav"
    ground_truth: dict | None = None

    if input_mode == "🎧 Try Built-in Test Set Samples":
        sample_labels = [s["label"] for s in samples_manifest]
        selected_label = st.selectbox(
            "Select a held-out Test Set clip (unseen speaker during training):",
            options=sample_labels,
        )
        selected_sample = next(s for s in samples_manifest if s["label"] == selected_label)
        audio_path = SAMPLES_DIR / selected_sample["filename"]
        filename_hint = selected_sample["filename"]
        ground_truth = selected_sample
        st.audio(str(audio_path))

    elif input_mode == "📁 Upload Audio File":
        uploaded = st.file_uploader(
            "Upload speech audio (`.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a`)",
            type=["wav", "mp3", "ogg", "flac", "m4a"],
        )
        if uploaded is not None:
            audio_bytes = uploaded.getvalue()
            filename_hint = uploaded.name
            st.audio(audio_bytes)

    else:
        if hasattr(st, "audio_input"):
            recorded = st.audio_input(
                "Record a short spoken phrase (3+ seconds of clear speech works best)"
            )
            if recorded is not None:
                audio_bytes = recorded.getvalue()
                filename_hint = "mic_recording.wav"
                st.audio(audio_bytes)
        else:
            st.warning(
                "Microphone recording requires Streamlit >= 1.39.0. "
                "Please upload a `.wav` file or use the built-in test samples."
            )

    if audio_path is not None or audio_bytes is not None:
        try:
            with st.spinner("Extracting 40 MFCC + Δ + ΔΔ features and running CNN inference..."):
                source = audio_path if audio_path is not None else audio_bytes
                prep = preprocess_audio(
                    audio_source=source,
                    artifacts=artifacts,
                    filename_hint=filename_hint,
                )
                result = predict_emotion_and_gender(model, prep.model_input, artifacts)
            render_inference_result(prep, result, ground_truth=ground_truth)
        except Exception as exc:
            st.error(f"Could not process this audio clip: {exc}")
    else:
        st.info("Provide or record an audio clip above to run emotion & gender prediction.")

    with st.expander("How preprocessing works (Notebook Pipeline Notes / Catatan Pipeline)"):
        st.markdown(
            """
            1. **Resampling & Mono Conversion:** Audio is loaded at `16,000 Hz` mono.
            2. **Silence Trimming (`top_db=30`):** Leading and trailing silence is removed (`librosa.effects.trim`).
            3. **Fixed 3.0s Window (`48,000` samples):** Clips shorter than 3 seconds are zero-padded; longer clips are **center-cropped** (*pemotongan di bagian tengah*).
            4. **Peak Normalization:** Amplitude is scaled by `1 / max(|audio|)` so recording volume differences are reduced.
            5. **3D Acoustic Tensor `(40, 94, 3)`:** Extracts `40` MFCCs (`n_fft=1024`, `hop_length=512`), first-order **delta** (velocity), and second-order **delta-delta** (acceleration), then applies training-set z-score normalization (`mfcc_normalization.npz`).
            """
        )


render_sidebar()
render_live_inference()
