"""Plotly and Matplotlib visualization builders for inference, EDA, and model metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

EMOTION_COLORS = {
    "angry": "#E45756",
    "happy": "#F2A93B",
    "sad": "#4C78A8",
}

GENDER_COLORS = {
    "female": "#E69FAD",
    "male": "#5B8FF9",
}

LANGUAGE_COLORS = {
    "en": "#4E79A7",
    "id": "#59A14F",
}


def plot_probability_bars(
    probs: dict[str, float],
    color_map: dict[str, str],
    title: str,
) -> go.Figure:
    """Horizontal bar chart of softmax probabilities."""
    labels = list(probs.keys())
    values = [probs[k] * 100.0 for k in labels]
    colors = [color_map.get(k, "#6C757D") for k in labels]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=[lbl.title() for lbl in labels],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="auto",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Confidence (%)",
        xaxis=dict(range=[0, 105]),
        yaxis=dict(autorange="reversed"),
        height=230,
        margin=dict(l=15, r=15, t=42, b=30),
    )
    return fig


def plot_waveforms(
    raw_audio: np.ndarray,
    processed_audio: np.ndarray,
    sample_rate: int,
) -> go.Figure:
    """Plot raw waveform alongside the trimmed, 3.0s standardized waveform."""
    # Downsample slightly for fast browser rendering if very long
    max_pts = 4000
    step_raw = max(1, len(raw_audio) // max_pts)
    t_raw = np.linspace(0, len(raw_audio) / sample_rate, len(raw_audio))[::step_raw]
    y_raw = raw_audio[::step_raw]

    step_proc = max(1, len(processed_audio) // max_pts)
    t_proc = np.linspace(0, len(processed_audio) / sample_rate, len(processed_audio))[
        ::step_proc
    ]
    y_proc = processed_audio[::step_proc]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Raw Waveform ({len(raw_audio) / sample_rate:.2f}s)",
            "Standardized 3.0s Window (Trimmed + Peak Normalized)",
        ),
    )
    fig.add_trace(
        go.Scatter(x=t_raw, y=y_raw, mode="lines", line=dict(color="#64748B", width=1), name="Raw"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t_proc,
            y=y_proc,
            mode="lines",
            line=dict(color="#3B82F6", width=1),
            name="Processed (3.0s)",
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Time (s)", row=1, col=1)
    fig.update_xaxes(title_text="Time (s)", row=1, col=2)
    fig.update_yaxes(title_text="Amplitude", row=1, col=1)
    fig.update_yaxes(title_text="Amplitude", range=[-1.05, 1.05], row=1, col=2)
    fig.update_layout(
        height=300,
        showlegend=False,
        margin=dict(l=20, r=20, t=45, b=35),
    )
    return fig


def plot_mfcc_channels(
    mfcc: np.ndarray,
    delta: np.ndarray,
    delta_delta: np.ndarray,
) -> go.Figure:
    """Plot the 3 input CNN channels: MFCC, Delta, and Delta-Delta."""
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "Channel 0: Base MFCC (40×94)",
            "Channel 1: Delta / Velocity (Δ)",
            "Channel 2: Delta-Delta / Accel (ΔΔ)",
        ),
    )
    fig.add_trace(
        go.Heatmap(z=mfcc, colorscale="Magma", showscale=False),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Heatmap(z=delta, colorscale="RdBu", zmid=0, showscale=False),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Heatmap(z=delta_delta, colorscale="RdBu", zmid=0, showscale=False),
        row=1,
        col=3,
    )
    for col in (1, 2, 3):
        fig.update_xaxes(title_text="Time Frame (0–93)", row=1, col=col)
    fig.update_yaxes(title_text="MFCC Coefficient (0–39)", row=1, col=1)
    fig.update_layout(
        height=330,
        margin=dict(l=20, r=20, t=45, b=35),
    )
    return fig


def plot_eda_distributions(metadata: pd.DataFrame) -> go.Figure:
    """3-panel overview of Emotion, Gender, and Language counts."""
    emo_order = ["angry", "happy", "sad"]
    gen_order = ["female", "male"]
    lang_order = ["en", "id"]

    emo_counts = metadata["emotion"].value_counts().reindex(emo_order, fill_value=0)
    gen_counts = metadata["gender"].value_counts().reindex(gen_order, fill_value=0)
    lang_counts = metadata["language"].value_counts().reindex(lang_order, fill_value=0)

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "Emotion Distribution",
            "Gender Distribution",
            "Language Distribution (EN Studio vs ID Manual)",
        ),
    )
    fig.add_trace(
        go.Bar(
            x=[e.title() for e in emo_counts.index],
            y=emo_counts.values,
            marker_color=[EMOTION_COLORS[e] for e in emo_counts.index],
            text=emo_counts.values,
            textposition="outside",
            name="Emotion",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=[g.title() for g in gen_counts.index],
            y=gen_counts.values,
            marker_color=[GENDER_COLORS[g] for g in gen_counts.index],
            text=gen_counts.values,
            textposition="outside",
            name="Gender",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            x=["English (en)", "Indonesian (id)"],
            y=lang_counts.values,
            marker_color=[LANGUAGE_COLORS[l] for l in lang_counts.index],
            text=lang_counts.values,
            textposition="outside",
            name="Language",
        ),
        row=1,
        col=3,
    )
    fig.update_yaxes(title_text="Audio Samples", row=1, col=1)
    fig.update_layout(
        height=360,
        showlegend=False,
        margin=dict(l=20, r=20, t=50, b=35),
    )
    return fig


def plot_emotion_by_gender_and_split(metadata: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    """Build stacked Emotion x Gender chart and Speaker-Independent Split chart."""
    ct = (
        pd.crosstab(metadata["emotion"], metadata["gender"])
        .reindex(index=["angry", "happy", "sad"], columns=["female", "male"], fill_value=0)
        .reset_index()
        .melt(id_vars="emotion", var_name="gender", value_name="count")
    )
    ct["emotion_title"] = ct["emotion"].str.title()
    ct["gender_title"] = ct["gender"].str.title()

    fig_stacked = px.bar(
        ct,
        x="emotion_title",
        y="count",
        color="gender_title",
        barmode="stack",
        text="count",
        color_discrete_map={"Female": GENDER_COLORS["female"], "Male": GENDER_COLORS["male"]},
        title="Emotion × Gender Breakdown (Full Dataset)",
        labels={"emotion_title": "Emotion", "count": "Samples", "gender_title": "Gender"},
    )
    fig_stacked.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=35))

    split_df = (
        metadata.groupby(["split", "emotion", "gender"])
        .size()
        .reset_index(name="count")
    )
    split_df["split"] = pd.Categorical(
        split_df["split"], categories=["train", "val", "test"], ordered=True
    )
    split_df = split_df.sort_values(["split", "emotion", "gender"])
    split_df["emotion_title"] = split_df["emotion"].str.title()
    split_df["gender_title"] = split_df["gender"].str.title()
    split_df["split_label"] = split_df["split"].map(
        {"train": "Train (488)", "val": "Validation (72)", "test": "Test (139)"}
    )

    fig_split = px.bar(
        split_df,
        x="emotion_title",
        y="count",
        color="gender_title",
        barmode="group",
        facet_col="split_label",
        text="count",
        color_discrete_map={"Female": GENDER_COLORS["female"], "Male": GENDER_COLORS["male"]},
        title="Speaker-Independent Split Distribution (Train / Val / Test)",
        labels={"emotion_title": "Emotion", "count": "Samples", "gender_title": "Gender"},
    )
    fig_split.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig_split.update_layout(height=370, margin=dict(l=20, r=20, t=60, b=35))
    return fig_stacked, fig_split


def plot_training_history(training_log: pd.DataFrame) -> go.Figure:
    """Interactive Loss & Accuracy curves from Model_Artifacts/training_log.csv."""
    epochs = training_log["epoch"] + 1
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "Total Multi-Task Loss",
            "Emotion Classification Accuracy",
            "Gender Classification Accuracy",
        ),
    )

    fig.add_trace(
        go.Scatter(x=epochs, y=training_log["loss"], name="Train Loss", line=dict(color="#2563EB")),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=training_log["val_loss"],
            name="Val Loss",
            line=dict(color="#EA580C", dash="dash"),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=training_log["emotion_output_accuracy"] * 100,
            name="Train Emotion Acc",
            line=dict(color="#16A34A"),
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=training_log["val_emotion_output_accuracy"] * 100,
            name="Val Emotion Acc",
            line=dict(color="#DC2626", dash="dash"),
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=training_log["gender_output_accuracy"] * 100,
            name="Train Gender Acc",
            line=dict(color="#7C3AED"),
        ),
        row=1,
        col=3,
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=training_log["val_gender_output_accuracy"] * 100,
            name="Val Gender Acc",
            line=dict(color="#DB2777", dash="dash"),
        ),
        row=1,
        col=3,
    )

    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_xaxes(title_text="Epoch", row=1, col=2)
    fig.update_xaxes(title_text="Epoch", row=1, col=3)
    fig.update_yaxes(title_text="Loss", row=1, col=1)
    fig.update_yaxes(title_text="Accuracy (%)", row=1, col=2)
    fig.update_yaxes(title_text="Accuracy (%)", row=1, col=3)
    fig.update_layout(
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=-0.30, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=45, b=70),
    )
    return fig


def plot_gender_bias_comparison(test_metrics: dict) -> go.Figure:
    """Compare Emotion Accuracy and Macro-F1 across Female vs Male test subsets."""
    per_gender = test_metrics["per_gender_emotion_metrics"]
    rows = []
    for gender_key in ["female", "male"]:
        if gender_key in per_gender:
            stats = per_gender[gender_key]
            rows.append(
                {
                    "Subset": f"{gender_key.title()} (n={stats['n_samples']})",
                    "Metric": "Accuracy",
                    "Score (%)": stats["accuracy"] * 100,
                }
            )
            rows.append(
                {
                    "Subset": f"{gender_key.title()} (n={stats['n_samples']})",
                    "Metric": "Macro-F1",
                    "Score (%)": stats["macro_f1"] * 100,
                }
            )

    df = pd.DataFrame(rows)
    fig = px.bar(
        df,
        x="Subset",
        y="Score (%)",
        color="Metric",
        barmode="group",
        text=df["Score (%)"].map(lambda v: f"{v:.1f}%"),
        color_discrete_map={"Accuracy": "#3B82F6", "Macro-F1": "#F59E0B"},
        title="Per-Gender Emotion Performance (Bias Check on Test Set)",
    )
    fig.add_hline(
        y=test_metrics["majority_class_baseline_train"] * 100,
        line_dash="dot",
        line_color="#64748B",
        annotation_text=f"Majority Baseline ({test_metrics['majority_class_baseline_train']*100:.1f}%)",
    )
    fig.update_yaxes(range=[0, 75])
    fig.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=35))
    return fig
