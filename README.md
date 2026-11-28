# Speech Emotion & Gender Recognition (Multi-Output 2D CNN)

**IS794 Deep Learning — Group 8 (Emotion), Class A**

Streamlit web application for real-time **Speech Emotion Recognition (`angry`, `happy`, `sad`)** and **Gender Classification (`female`, `male`)** using 3-channel **MFCC + Delta + Delta-Delta** acoustic features and a Multi-Output 2D Convolutional Neural Network.

## Features
- **Live Audio Inference:** Upload `.wav`/`.mp3`/`.ogg`/`.flac`/`.m4a` clips, record directly from your microphone, or test held-out Test Set samples (English RAVDESS studio & Indonesian manual recordings) with real-time waveform and 3-channel MFCC heatmaps.
- **Dataset & EDA Insights:** Interactive breakdowns of the 699-clip bilingual dataset (28 speakers), emotion × gender distribution, and speaker-independent Train/Val/Test splits (`488 / 72 / 139`).
- **Model Performance & Gender Bias Analysis:** Training curves across 41 epochs, test set confusion matrices (`51.80%` emotion accuracy, `82.01%` gender accuracy), and per-gender fairness metrics (`female` vs `male`).
- **Project & Team:** Architecture summary, literature benchmarks, and Group 8 roster.

## Project Structure
```text
.
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies (Streamlit Cloud + local)
├── packages.txt                # System audio libraries for Streamlit Cloud (libsndfile1, ffmpeg)
├── .streamlit/
│   └── config.toml             # Theme & upload settings
├── .gitignore                  # Excludes Reference/ raw data & local caches
├── src/
│   ├── __init__.py
│   ├── audio_pipeline.py       # 16 kHz trim, 3s window, MFCC+Δ+ΔΔ, z-score normalization
│   ├── model_utils.py          # TF/Keras 2 & 3 compatible HDF5 CNN loader & inference
│   └── visualizations.py       # Plotly charts for waveforms, MFCCs, EDA & metrics
├── artifacts/
│   ├── emotion_gender_cnn.h5   # Trained Multi-Output 2D CNN weights/model
│   ├── label_maps.json
│   ├── mfcc_normalization.npz
│   ├── preprocessing_config.json
│   ├── test_metrics.json
│   ├── training_log.csv
│   ├── metadata.csv
│   └── plots/                  # Notebook EDA & confusion matrix PNGs
└── sample_audio/               # 6 held-out Test Set WAV samples + samples_manifest.json
```

## Run Locally
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy to GitHub & Streamlit Community Cloud
See [DEPLOYMENT_GUIDE.md](./DEPLOYMENT_GUIDE.md) for the complete step-by-step walkthrough.
