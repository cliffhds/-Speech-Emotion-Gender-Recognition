"""Streamlit deployment app for Multi-Task Speech Emotion & Gender Recognition."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.audio_pipeline import (
    PreprocessedAudio,
    PreprocessingArtifacts,
    load_preprocessing_artifacts,
    preprocess_audio,
)
from src.model_utils import load_cnn_model, predict_emotion_and_gender
from src.visualizations import (
    EMOTION_COLORS,
    GENDER_COLORS,
    plot_eda_distributions,
    plot_emotion_by_gender_and_split,
    plot_gender_bias_comparison,
    plot_mfcc_channels,
    plot_probability_bars,
    plot_training_history,
    plot_waveforms,
)

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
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
    model, load_mode = load_cnn_model(
        ARTIFACTS_DIR / "emotion_gender_cnn.h5", artifacts
    )
    return artifacts, model, load_mode


@st.cache_data
def load_dashboard_data():
    metadata = pd.read_csv(ARTIFACTS_DIR / "metadata.csv")
    training_log = pd.read_csv(ARTIFACTS_DIR / "training_log.csv")
    with open(ARTIFACTS_DIR / "test_metrics.json", "r", encoding="utf-8") as f:
        test_metrics = json.load(f)
    with open(SAMPLES_DIR / "samples_manifest.json", "r", encoding="utf-8") as f:
        samples_manifest = json.load(f)
    return metadata, training_log, test_metrics, samples_manifest


artifacts, model, load_mode = get_runtime_bundle()
metadata, training_log, test_metrics, samples_manifest = load_dashboard_data()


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


def render_live_inference_tab():
    st.header("🎙️ Live Speech Emotion & Gender Inference")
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


def render_eda_tab():
    st.header("📊 Dataset Exploration & Acoustic Insights")
    st.markdown(
        "The dataset combines **RAVDESS studio actors (English)** and **manual friend recordings "
        "(Indonesian / *rekaman manual*)**, organized across 3 target emotions and 2 genders."
    )

    n_total = len(metadata)
    n_speakers = metadata["speaker_id"].nunique()
    n_studio = metadata.loc[metadata["source"] == "studio", "speaker_id"].nunique()
    n_friend = metadata.loc[metadata["source"] == "friend_dataset", "speaker_id"].nunique()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total WAV Files", f"{n_total}")
    k2.metric("Unique Speakers", f"{n_speakers}", f"{n_studio} Studio + {n_friend} Manual")
    k3.metric("Languages", "EN (82.4%) / ID (17.6%)")
    k4.metric("Speaker Split", "488 / 72 / 139", "Train / Val / Test")

    st.plotly_chart(plot_eda_distributions(metadata), use_container_width=True)

    c1, c2 = st.columns([1, 1.4])
    with c1:
        fig_stacked, fig_split = plot_emotion_by_gender_and_split(metadata)
        st.plotly_chart(fig_stacked, use_container_width=True)
    with c2:
        st.plotly_chart(fig_split, use_container_width=True)

    st.subheader("Key EDA Reflections & Context Notes")
    r1, r2 = st.columns(2)
    with r1:
        st.markdown(
            """
            - **Balanced Target Classes:** `sad` (237), `happy` (232), and `angry` (230) differ by at most 7 clips, so standard cross-entropy requires no class reweighting.
            - **Bilingual Mix (*Bahasa Inggris & Indonesia*):** `576` English studio files (`studio`) + `123` Indonesian manual clips (`friend_dataset`). Combining studio & real-world mic recordings tests acoustic generalization beyond clean studio booths.
            - **Duration Variability:** Average clip lengths in the notebook EDA were **Angry 3.71s** (SD 0.66s), **Happy 3.49s** (SD 0.72s), and **Sad 4.12s** (SD 3.82s, including a `53.15s` outlier), motivating the fixed 3.0s window.
            """
        )
    with r2:
        st.markdown(
            """
            - **Speaker-Independent Splitting:** Splits were assigned by `speaker_id` rather than random file sampling so the same speaker does not leak across splits (note: in raw folder metadata, manual speaker names appearing in both gender subfolders were assigned per-gender speaker lists).
            - **Potential Gender-Emotion Shortcut:** Because vocal pitch and loudness correlate strongly with gender, the notebook specifically flags checking **per-gender emotion metrics** to detect stereotyping (e.g., loud male voices = angry, soft female voices = sad).
            """
        )

    with st.expander("Original Notebook EDA Plots (Matplotlib / Seaborn Exports)"):
        eda_plots = [
            ("eda_distribusi.png", "Emotion, Gender & Language Distributions"),
            ("eda_stacked_emosi_gender.png", "Stacked Emotion × Gender Distribution"),
            ("eda_split_emosi_gender.png", "Train / Val / Test Split Distribution"),
            ("eda_durasi.png", "Audio Duration Boxplot (Showing 53.15s Sad Outlier)"),
            ("eda_waveform_mfcc.png", "Sample Waveform & MFCC Signature per Emotion"),
        ]
        for fname, caption in eda_plots:
            p = PLOTS_DIR / fname
            if p.exists():
                st.image(str(p), caption=caption, use_container_width=True)


def render_performance_tab():
    st.header("📈 Model Performance & Gender Bias Evaluation")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Emotion Test Accuracy",
        f"{test_metrics['emotion_test_accuracy'] * 100:.2f}%",
        f"+{(test_metrics['emotion_test_accuracy'] - test_metrics['majority_class_baseline_train']) * 100:.2f}% over majority baseline",
    )
    k2.metric(
        "Emotion Macro-F1",
        f"{test_metrics['emotion_test_macro_f1'] * 100:.2f}%",
    )
    k3.metric("Gender Test Accuracy", "82.01%", "Macro-F1: 80.56%")
    k4.metric("Majority Baseline (Train)", f"{test_metrics['majority_class_baseline_train'] * 100:.2f}%")

    st.subheader("Training Dynamics (41 Epochs with EarlyStopping & ReduceLROnPlateau)")
    st.plotly_chart(plot_training_history(training_log), use_container_width=True)

    st.subheader("Test Set Confusion Matrices (n = 139)")
    cm1, cm2 = st.columns(2)
    with cm1:
        emo_cm_path = PLOTS_DIR / "confusion_matrix_emotion_test.png"
        if emo_cm_path.exists():
            st.image(
                str(emo_cm_path),
                caption="Emotion Confusion Matrix (Test Set, n=139)",
                use_container_width=True,
            )
    with cm2:
        gen_cm_path = PLOTS_DIR / "confusion_matrix_gender_test.png"
        if gen_cm_path.exists():
            st.image(
                str(gen_cm_path),
                caption="Gender Confusion Matrix (Test Set, n=139)",
                use_container_width=True,
            )

    st.subheader("Classification Reports & Per-Gender Fairness Check")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Overall Emotion Classification Report (Test Set)**")
        emo_report_df = pd.DataFrame(
            [
                {"Class": "Angry", "Precision": 1.0000, "Recall": 0.1111, "F1-Score": 0.2000, "Support": 45},
                {"Class": "Happy", "Precision": 0.4746, "Recall": 0.6087, "F1-Score": 0.5333, "Support": 46},
                {"Class": "Sad", "Precision": 0.5200, "Recall": 0.8125, "F1-Score": 0.6341, "Support": 48},
            ]
        )
        st.dataframe(emo_report_df, hide_index=True, use_container_width=True)

        st.markdown("**Overall Gender Classification Report (Test Set)**")
        gen_report_df = pd.DataFrame(
            [
                {"Class": "Female", "Precision": 0.8000, "Recall": 0.9268, "F1-Score": 0.8588, "Support": 82},
                {"Class": "Male", "Precision": 0.8636, "Recall": 0.6667, "F1-Score": 0.7525, "Support": 57},
            ]
        )
        st.dataframe(gen_report_df, hide_index=True, use_container_width=True)

    with t2:
        st.plotly_chart(plot_gender_bias_comparison(test_metrics), use_container_width=True)

    st.warning(
        "**Key Diagnostic Findings:**\n"
        "- **Angry Recall Bottleneck (`11.1%` recall, `100%` precision):** The model is overly conservative predicting `angry` on unseen test speakers, frequently confusing `angry` with `happy` or `sad`.\n"
        "- **Gender Performance Gap:** Emotion recognition is ~10.5 percentage points higher for female test clips (`56.10%`, Macro-F1 `0.493`) than male test clips (`45.61%`, Macro-F1 `0.393`, where male `sad` recall reaches `94.4%` at `44.7%` precision).\n"
        "- **Small-Data Generalization Gap:** Training accuracy reached `~70.5%` while validation/test stabilized around `~47–52%`, highlighting the challenge of generalizing across 28 speakers with 488 training clips."
    )

    with st.expander("CNN Architecture & Training Configuration"):
        st.markdown(
            """
            - **Input:** `(40, 94, 3)` MFCC + Δ + ΔΔ tensor → `GaussianNoise(0.03)`
            - **Feature Extractor:** 3 Conv2D blocks (`16 → 32 → 64` filters, `3×3`, `L2=1e-4`), each followed by `BatchNormalization`, `ReLU`, `MaxPooling2D(2×2)`, and `Dropout(0.20 / 0.25 / 0.30)`
            - **Head:** `GlobalAveragePooling2D` → `Dense(64, ReLU, L2=1e-4)` → `Dropout(0.40)`
            - **Multi-Output Heads:** `emotion_output` (3-class softmax, loss weight `1.0`) + `gender_output` (2-class softmax, loss weight `0.30`)
            - **Optimizer & Callbacks:** `Adam(lr=1e-3)`, `ReduceLROnPlateau(factor=0.5, patience=4)`, `EarlyStopping(patience=12, restore_best_weights=True)`
            """
        )


def render_project_tab():
    st.header("ℹ️ Project Overview, Literature Context & Team")

    st.markdown(
        """
        ### Emotion Classification Based on Gender Using MFCC Audio Features and Neural Networks
        **Course:** IS794 — Deep Learning (Class A) | **Group:** Group 8 (Emotion)

        #### Background & Motivation
        Speech Emotion Recognition (SER) must contend with strong acoustic differences across
        speaker gender (fundamental frequency/pitch, vocal tract resonances, intensity) as well as
        recording quality and language differences. This project trains a lightweight **Multi-Output 2D CNN**
        on 3-channel acoustic representations (**MFCC + Delta + Delta-Delta**) to jointly predict
        **3 emotions** (`angry`, `happy`, `sad`) and **2 genders** (`female`, `male`) across combined
        English studio speech (RAVDESS) and Indonesian manual recordings.
        """
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            #### Team Members (Group 8)
            | Name | NIM |
            | --- | --- |
            | Ranita Ivana Kols | `00000133120` |
            | Annisa Illiyina | `00000135962` |
            | Clifford Henry Daniel Sumampouw | `00000124470` |
            | Gabriela Zahrafani | `00000128080` |
            | Nadine Febrianti | `00000136270` |
            """
        )
    with c2:
        st.markdown(
            """
            #### Runtime & Deployment Info
            - **Model Artifact:** `artifacts/emotion_gender_cnn.h5` (trained in TF 2.10, loaded via `{}`)
            - **Config Files:** `preprocessing_config.json`, `label_maps.json`, `mfcc_normalization.npz`
            - **Recommended Next Improvements:** Audio augmentation (time-stretch, pitch-shift, additive noise), speaker-level normalization, and pretrained audio backbones (e.g., wav2vec 2.0 / HuBERT / YAMNet) to boost `angry` recall and cross-gender robustness.
            """.format(load_mode)
        )

    st.markdown(
        """
        #### Key Literature References (from `IS794_Group8.docx`)
        - **Begazo et al. (2024):** Combined CNN1D, CNN2D, and MLP architecture exploiting spectral acoustic information for SER.
        - **Pardede et al. (2023):** CNN-based deep learning feature extractors on MFCC and FBANK for Indonesian speech under limited data.
        - **Zaman et al. (2023):** Comprehensive survey on CNN, RNN, Autoencoder, and Transformer architectures for audio classification.
        - **Mountzouris et al. (2023):** Demonstrated CNN with Attention Mechanism (CNN-ATN) outperforming DBN, SDNN, LSTM, and plain CNN in SER.
        - **Ullah et al. (2023):** Parallel CNN + Multi-Head Convolutional Transformer on MFCC features for RAVDESS speech emotion recognition.
        """
    )


render_sidebar()

tab_infer, tab_eda, tab_perf, tab_about = st.tabs(
    [
        "🎙️ Live Audio Inference",
        "📊 Dataset & EDA Insights",
        "📈 Model Performance & Bias",
        "ℹ️ Project & Team",
    ]
)

with tab_infer:
    render_live_inference_tab()

with tab_eda:
    render_eda_tab()

with tab_perf:
    render_performance_tab()

with tab_about:
    render_project_tab()
