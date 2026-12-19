"""Plotly visualization builders for the inference page."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

EMOTION_COLORS = {
    "angry": "#E45756",
    "happy": "#F2A93B",
    "sad": "#4C78A8",
}

GENDER_COLORS = {
    "female": "#E56B9A",
    "male": "#4C86F0",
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
