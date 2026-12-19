"""Streamlit app for Speech Emotion Recognition (angry / happy / sad), multi-input 2D CNN."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.audio_pipeline import (
    PreprocessedAudio,
    load_preprocessing_artifacts,
    preprocess_audio,
)
from src.model_utils import load_cnn_model, predict_emotion
from src.visualizations import (
    EMOTION_COLORS,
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

st.set_page_config(
    page_title="Speech Emotion Recognition | Group 8",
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
    model = load_cnn_model(ARTIFACTS_DIR / "emotion_cnn_best.keras")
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
        st.title("🎙️ Speech Emotion CNN")
        st.caption("IS794 Deep Learning — Group 8 (Emotion), Class A")

        st.divider()
        st.subheader("Model Snapshot")
        acc = test_metrics["emotion_test_accuracy_mean_3_seeds"]
        st.metric(
            "Test accuracy (mean of 3 seeds)",
            f"{acc * 100:.1f}%",
            f"+{(acc - test_metrics['chance_level']) * 100:.1f} pts vs chance (33.3%)",
        )
        st.caption(
            f"Macro-F1 {test_metrics['emotion_test_macro_f1_mean_3_seeds']:.3f} "
            f"± {test_metrics['emotion_test_macro_f1_std']:.3f}. "
            "Weak on non-studio recordings; see the About tab."
        )

        st.markdown(
            """
            **Pipeline Specs:**
            - Sample Rate: `16,000 Hz` (mono)
            - Window: `3.0 s` (`48,000` samples)
            - Features: `40 MFCC + Δ + ΔΔ` → `(40, 94, 3)`, plus `12` prosodic features
            - Silence Trim: `top_db = 30`
            - Normalization: train-set z-score
            """
        )

        st.divider()
        st.subheader("Dataset Context")
        st.info(
            f"**{test_metrics['n_clips']} WAV clips**: 575 English RAVDESS studio clips "
            "(24 actors) and 122 non-studio clips (Indonesian and English). "
            "Splits are made by actor or recording batch."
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

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="pred-title">Predicted Emotion</div>
                <div class="pred-value">{EMOTION_BADGES.get(emo_label, emo_label.title())}</div>
                <div>Model confidence: <strong>{result['emotion_confidence'] * 100:.1f}%</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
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

    st.caption(
        "Confidence is the model's own softmax output, not a measure of how likely it is "
        "to be right. On non-studio recordings the model is only slightly better than chance."
    )
    if prep.pad_ratio > 0.5:
        st.warning(
            f"{prep.pad_ratio * 100:.0f}% of the 3-second window is silence added by padding. "
            "Very short clips give less reliable predictions."
        )

    if ground_truth is not None:
        emo_match = emo_label == ground_truth["true_emotion"]
        lang_text = "English (studio)" if ground_truth["language"] == "en" else "Indonesian (manual recording)"
        msg = (
            f"**Ground Truth:** Emotion = `{ground_truth['true_emotion'].title()}` "
            f"({'✅ Match' if emo_match else '❌ Mismatch'}) | "
            f"Split: `{ground_truth['split']}` | "
            f"Source: `{ground_truth['speaker_id']}` ({lang_text})"
        )
        if emo_match:
            st.success(msg)
        else:
            st.info(msg)

    st.plotly_chart(
        plot_probability_bars(
            result["emotion_probabilities"],
            EMOTION_COLORS,
            "Emotion Probability Distribution",
        ),
        width="stretch",
    )

    st.subheader("Acoustic Signal & 3-Channel CNN Input Features")
    st.plotly_chart(
        plot_waveforms(prep.raw_audio, prep.processed_audio, prep.sample_rate),
        width="stretch",
    )
    st.plotly_chart(
        plot_mfcc_channels(prep.mfcc, prep.delta, prep.delta_delta),
        width="stretch",
    )


def render_live_inference():
    st.title("🎙️ Live Speech Emotion Inference")
    st.markdown(
        "Test the trained multi-input 2D CNN (MFCC + prosodic features) using a built-in "
        "clip, an uploaded audio file, or a live microphone recording. The model predicts "
        "**emotion only** (angry, happy or sad); it does not predict gender or transcribe speech."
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
            "Select a built-in clip (the label shows whether it is a held-out test clip):",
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
                "Microphone recording requires a recent Streamlit version. "
                "Please upload a `.wav` file or use the built-in test samples."
            )

    if audio_path is not None or audio_bytes is not None:
        try:
            with st.spinner("Extracting MFCC and prosodic features and running CNN inference..."):
                source = audio_path if audio_path is not None else audio_bytes
                prep = preprocess_audio(
                    audio_source=source,
                    artifacts=artifacts,
                    filename_hint=filename_hint,
                )
                result = predict_emotion(model, prep, artifacts)
            render_inference_result(prep, result, ground_truth=ground_truth)
        except Exception as exc:
            st.error(f"Could not process this audio clip: {exc}")
    else:
        st.info("Provide or record an audio clip above to run emotion prediction.")

    with st.expander("How preprocessing works (Notebook Pipeline Notes / Catatan Pipeline)"):
        st.markdown(
            """
            1. **Resampling & Mono Conversion:** Audio is loaded at `16,000 Hz` mono.
            2. **Silence Trimming (`top_db=30`):** Leading and trailing silence is removed (`librosa.effects.trim`).
            3. **Fixed 3.0s Window (`48,000` samples):** Clips shorter than 3 seconds are zero-padded; longer clips are **center-cropped** (*pemotongan di bagian tengah*).
            4. **Peak Normalization:** Amplitude is scaled by `1 / max(|audio|)` so recording volume differences are reduced.
            5. **3D Acoustic Tensor `(40, 94, 3)`:** Extracts `40` MFCCs (`n_fft=1024`, `hop_length=512`), first-order **delta** and second-order **delta-delta**.
            6. **12 Prosodic Features:** pitch (F0 mean, std, min, max, range, median, slope), voiced ratio, RMS mean and std, zero-crossing rate, and voiced segments per second.
            7. **Z-score Normalization:** MFCC channels and prosodic features are normalized with the **training-set** mean and std (`feature_normalization.npz`), not with statistics of the new clip.
            """
        )


def render_about():
    st.title("About the Model and Its Limits")
    tm = test_metrics
    st.markdown(
        f"""
        The model is a small multi-input CNN (about 6.5k parameters). One branch reads the
        `(40, 94, 3)` MFCC tensor and another reads 12 prosodic features. It outputs
        **three emotion classes** and nothing else.

        | Test result ({tm['test_samples']} clips, mean of 3 seeds) | Value |
        | --- | --- |
        | Accuracy overall | {tm['emotion_test_accuracy_mean_3_seeds'] * 100:.1f}% ± {tm['emotion_test_accuracy_std'] * 100:.1f} |
        | Macro-F1 overall | {tm['emotion_test_macro_f1_mean_3_seeds']:.3f} ± {tm['emotion_test_macro_f1_std']:.3f} |
        | Accuracy on unseen RAVDESS actors (96 clips) | {tm['ravdess_test_accuracy_mean'] * 100:.1f}% |
        | Accuracy on one non-studio batch (60 clips) | {tm['non_studio_test_accuracy_mean'] * 100:.1f}% |
        | Chance level (3 balanced classes) | 33.3% |
        """
    )
    cv = tm["cv_macro_f1"]
    st.markdown(
        f"""
        **How to read this**

        - Accuracy on unseen studio actors is about {tm['ravdess_test_accuracy_mean'] * 100:.0f}%, so
          the model is only moderately better than guessing.
        - On non-studio recordings it is weaker. The non-studio test set is a single batch, and
          there is **no Indonesian test set**, so performance on Indonesian speech is only
          measured on a small validation batch where the model never predicted "angry".
        - In leave-one-batch-out cross-validation the CNN reached macro-F1
          {cv['CNN']['mean']:.3f}, below an SVM on summary features ({cv['SVM-RBF']['mean']:.3f}).
        - Results change by a point or two between runs and seeds, so small differences between
          clips or configurations should not be over-interpreted.
        - Built-in Indonesian clips are from the validation split, not held-out test clips.
        """
    )
    st.image(str(ARTIFACTS_DIR / "plots" / "cm_overall.png"), caption="Confusion matrix on the test set (seed 42)")


tab_live, tab_about = st.tabs(["🎙️ Live Inference", "ℹ️ About the Model"])
render_sidebar()
with tab_live:
    render_live_inference()
with tab_about:
    render_about()
