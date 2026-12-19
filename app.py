"""Streamlit app for Speech Emotion and Gender Recognition.

Emotion (angry / happy / sad): multi-input 2D CNN (MFCC + prosodic features).
Gender (female / male): a separate MFCC-only 2D CNN trained on the same split.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.audio_pipeline import (
    PreprocessedAudio,
    load_preprocessing_artifacts,
    preprocess_audio,
)
from src.gender_model import load_gender_bundle, predict_gender
from src.model_utils import load_cnn_model, predict_emotion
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


@st.cache_resource(show_spinner="Loading CNN models & preprocessing artifacts...")
def get_runtime_bundle():
    artifacts = load_preprocessing_artifacts(ARTIFACTS_DIR)
    model = load_cnn_model(ARTIFACTS_DIR / "emotion_cnn_best.keras")
    gender_bundle = load_gender_bundle(ARTIFACTS_DIR / "gender_model")
    return artifacts, model, gender_bundle


@st.cache_data
def load_app_metadata():
    with open(ARTIFACTS_DIR / "test_metrics.json", "r", encoding="utf-8") as f:
        test_metrics = json.load(f)
    with open(SAMPLES_DIR / "samples_manifest.json", "r", encoding="utf-8") as f:
        samples_manifest = json.load(f)
    return test_metrics, samples_manifest


artifacts, model, gender_bundle = get_runtime_bundle()
test_metrics, samples_manifest = load_app_metadata()


def render_sidebar():
    with st.sidebar:
        st.title("🎙️ Speech Emotion & Gender CNN")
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
        gm = test_metrics["gender_model"]
        st.metric(
            "Gender accuracy (test, 156 clips)",
            f"{gm['gender_accuracy'] * 100:.1f}%",
            f"studio {gm['gender_accuracy_studio_ravdess'] * 100:.0f}% | non-studio {gm['gender_accuracy_non_studio'] * 100:.0f}%",
            delta_color="off",
        )
        st.caption(
            f"Gender comes from a separate MFCC-only CNN. 3-seed mean {gm['seed_mean_test_accuracy'] * 100:.1f}% "
            f"± {gm['seed_std_test_accuracy'] * 100:.1f}. It is weak on non-studio audio and tends to label female voices as male."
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

    gender_label = result["gender_prediction"]

    c1, c2, c3 = st.columns([1.0, 1.0, 1.0])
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
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="pred-title">Predicted Gender</div>
                <div class="pred-value">{GENDER_BADGES.get(gender_label, gender_label.title())}</div>
                <div>Model confidence: <strong>{result['gender_confidence'] * 100:.1f}%</strong></div>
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

    st.caption(
        "Confidence is each model's own softmax output, not a measure of how likely it is "
        "to be right. Emotion is predicted by the multi-input CNN and gender by a separate "
        "MFCC-only CNN. On non-studio recordings emotion is only slightly better than chance, and "
        "gender is unreliable, especially for female voices (see the About tab)."
    )
    if prep.pad_ratio > 0.5:
        st.warning(
            f"{prep.pad_ratio * 100:.0f}% of the 3-second window is silence added by padding. "
            "Very short clips give less reliable predictions."
        )

    if ground_truth is not None:
        emo_match = emo_label == ground_truth["true_emotion"]
        lang_text = "English (studio)" if ground_truth["language"] == "en" else "Indonesian (manual recording)"
        gender_match = gender_label == ground_truth["true_gender"]
        gender_note = "" if ground_truth.get("gender_label_verified", True) else ", label unverified"
        msg = (
            f"**Ground Truth:** Emotion = `{ground_truth['true_emotion'].title()}` "
            f"({'✅ Match' if emo_match else '❌ Mismatch'}) | "
            f"Gender = `{ground_truth['true_gender'].title()}` "
            f"({'✅ Match' if gender_match else '❌ Mismatch'}{gender_note}) | "
            f"Split: `{ground_truth['split']}` | "
            f"Source: `{ground_truth['speaker_id']}` ({lang_text})"
        )
        if emo_match:
            st.success(msg)
        else:
            st.info(msg)

    p1, p2 = st.columns(2)
    with p1:
        st.plotly_chart(
            plot_probability_bars(
                result["emotion_probabilities"], EMOTION_COLORS, "Emotion Probability Distribution"
            ),
            width="stretch",
        )
    with p2:
        st.plotly_chart(
            plot_probability_bars(
                result["gender_probabilities"], GENDER_COLORS, "Gender Probability Distribution"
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
    st.title("🎙️ Live Speech Emotion & Gender Inference")
    st.markdown(
        "Test the trained CNNs using a built-in clip, an uploaded audio file, or a live "
        "microphone recording. **Emotion** (angry, happy or sad) comes from the multi-input 2D CNN "
        "(MFCC + prosodic features). **Gender** (female or male) comes from a separate "
        "MFCC-only CNN. The app does not transcribe speech."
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
            with st.spinner("Extracting features and running both CNNs..."):
                source = audio_path if audio_path is not None else audio_bytes
                prep = preprocess_audio(
                    audio_source=source,
                    artifacts=artifacts,
                    filename_hint=filename_hint,
                )
                result = predict_emotion(model, prep, artifacts)
                result.update(predict_gender(gender_bundle, prep))
            render_inference_result(prep, result, ground_truth=ground_truth)
        except Exception as exc:
            st.error(f"Could not process this audio clip: {exc}")
    else:
        st.info("Provide or record an audio clip above to run emotion and gender prediction.")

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
            8. **Gender model:** the same audio and raw MFCC features are normalized with the gender model's train-only statistics (`artifacts/gender_model/gender_mfcc_normalization.npz`) and passed to a separate MFCC-only CNN (`gender_cnn_best.keras`).
            """
        )


def render_about():
    st.title("About the Model and Its Limits")
    tm = test_metrics
    st.markdown(
        f"""
        **Emotion** is predicted by a small multi-input CNN (about 6.5k parameters). One branch
        reads the `(40, 94, 3)` MFCC tensor and another reads 12 prosodic features. It outputs
        three emotion classes.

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
    st.image(str(ARTIFACTS_DIR / "plots" / "cm_overall.png"), caption="Emotion confusion matrix on the test set (seed 42)")

    gm = tm["gender_model"]
    st.subheader("Gender recognition")
    st.markdown(
        f"""
        Gender comes from a **separate MFCC-only CNN** trained in the modelling notebook on the
        same 697 clips and the same group-based split as the emotion model (seeds 42, 43, 44; the
        saved model is the one with the lowest validation loss).

        | Gender result ({gm['test_samples']} test clips, saved model) | Accuracy |
        | --- | --- |
        | Overall | {gm['gender_accuracy'] * 100:.1f}% |
        | Overall, mean of 3 seeds | {gm['seed_mean_test_accuracy'] * 100:.1f}% ± {gm['seed_std_test_accuracy'] * 100:.1f} |
        | Studio RAVDESS ({gm['n_studio']} clips) | {gm['gender_accuracy_studio_ravdess'] * 100:.1f}% |
        | Non-studio recordings ({gm['n_non_studio']} clips) | {gm['gender_accuracy_non_studio'] * 100:.1f}% |
        | Female recall / male recall | {gm['female_recall'] * 100:.0f}% / {gm['male_recall'] * 100:.0f}% |
        | Chance level (2 classes) | 50% |

        - Almost all errors are female voices predicted as male. The non-studio training data has
          only 30 clips (22 female, 8 male), and every non-studio validation clip is labelled male.
        - The test set has only five speakers (four RAVDESS actors and one non-studio batch), so
          one difficult actor or batch moves the accuracy by several points.
        - Gender labels of the non-studio recordings are not independently verified, so the
          non-studio figure is uncertain in itself.
        - Gender is predicted from voice acoustics only. It is not a statement about anyone's
          identity, and the model should not be used to make decisions about people.
        """
    )
    st.image(
        str(ARTIFACTS_DIR / "gender_model" / "confusion_matrix_gender_test.png"),
        caption="Gender confusion matrix on the 156-clip test set (saved model)",
    )


tab_live, tab_about = st.tabs(["🎙️ Live Inference", "ℹ️ About the Model"])
render_sidebar()
with tab_live:
    render_live_inference()
with tab_about:
    render_about()
