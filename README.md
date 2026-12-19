# Speech Emotion and Gender Recognition Using MFCC Features and 2D CNNs

**IS794 Deep Learning — Group 8 Inside Out, Class A**  
**Information Systems Study Program, Universitas Multimedia Nusantara (UMN)**

> **Version note:** The deployed app uses **two models**. **Emotion** (Angry, Happy, Sad) is predicted by the newer multi-input CNN (MFCC + prosodic features, 697 clips, group-based split). **Gender** (Female, Male) is predicted by a separate MFCC-only CNN, trained in the same notebook on the same 697 clips and the same group-based split. The research poster in `assets/` describes the earlier multi-output version, so its numbers (including its 82% gender accuracy) are superseded by this README.

## Research Poster (earlier version)

<p align="center">
  <img src="assets/research-poster.png" alt="Research poster of the earlier multi-output version" width="850">
</p>

<p align="center">
  <a href="assets/research-poster.pdf">View or download the poster as PDF</a>
</p>

This project classifies the vocal emotion and the gender of a speaker from audio. For emotion it combines Mel-Frequency Cepstral Coefficients (MFCC) with Delta and Delta-Delta features and 12 prosodic features (pitch, energy, voicing and speaking-rate measures) as inputs to a small multi-input 2D Convolutional Neural Network (CNN). For gender it uses a separate MFCC-only CNN trained on the same split. A Streamlit application provides audio upload, microphone recording, prediction and feature visualisation.

**Research title (Indonesian):** *Klasifikasi Emosi Suara Berdasarkan Fitur MFCC dan Prosodi Menggunakan Multi-Input 2D CNN.*

## 📋 Overview

Speech Emotion Recognition (SER) aims to identify emotional expression from the acoustic characteristics of speech. Recordings vary with the speaker, language and recording conditions, which makes generalisation hard.

The experiment uses **697 audio clips**: 575 English studio clips from **RAVDESS** (24 actors) and 122 non-studio clips (Indonesian and English recordings in four batches). The data is split by actor or recording batch, so no actor or batch appears in more than one split.

The emotion model predicts three classes: **Angry, Happy and Sad**. The gender model predicts **Female or Male** from voice acoustics only. Neither model transcribes speech.

### Key Features

- **Emotion prediction** and **gender prediction**, each with class probabilities.
- **Audio input options:** upload, microphone recording, or built-in sample clips. Supported formats: `.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a`.
- **Feature visualisation:** waveform before and after preprocessing, and MFCC, Delta and Delta-Delta heatmaps.
- **Model information tab** with test results and limitations.
- **Group-based evaluation of the emotion model:** train, validation and test splits share no actor or batch. The gender model is trained and tested on the same split.

### Honest Summary of Results

- Mean test accuracy over three seeds is **53.85% ± 1.92** (macro-F1 0.531), where chance is 33.3%.
- The model reaches about **57.6%** on unseen RAVDESS actors and about **47.8%** on one non-studio batch of 60 clips.
- There is **no Indonesian test set**. On the Indonesian validation batch the model never predicted "angry".
- In leave-one-batch-out cross-validation the CNN (macro-F1 0.534) did not beat an SVM on summary features (0.613).

- **Gender** (156 test clips, saved model): **80.8%** overall, **90.6%** on studio RAVDESS clips (96) and **65.0%** on non-studio recordings (60), where chance is 50% and the gender labels are not independently verified. Across three seeds the overall accuracy is **76.1% ± 4.5**. Almost all errors are female voices predicted as male.

The models are course project results and are not reliable for recordings outside studio-like conditions.

## Project Architecture / Research Workflow

```mermaid
flowchart TD
    A[Audio input: upload, microphone, or sample] --> B[Load audio as mono at 16 kHz]
    B --> C[Trim leading and trailing silence, top_db 30]
    C --> D[Pad or center-crop to 3 seconds / 48,000 samples]
    D --> E[Peak normalization]
    E --> F[40 MFCC + Delta + Delta-Delta: 40 x 94 x 3]
    E --> G[12 prosodic features]
    F --> H[Z-score with training-set statistics]
    G --> H
    H --> I[Multi-input 2D CNN]
    I --> J[Emotion: Angry, Happy, Sad]
    F --> L[Z-score with the gender model's train-only statistics]
    L --> M[MFCC-only gender CNN]
    M --> N[Gender: Female, Male]
    J --> K[Streamlit results and visualizations]
    N --> K
```

### Model Architecture

The deployed model is the "small" variant (6,547 parameters):

1. **MFCC branch:** input `(40, 94, 3)` → Conv2D 16 (3×3, ReLU) → MaxPool 2×2 → SpatialDropout 0.2 → Conv2D 32 (3×3, ReLU) → MaxPool 2×2 → Global Average Pooling → Dropout 0.3.
2. **Prosodic branch:** input 12 → Dense 16 (ReLU) → Dropout 0.2.
3. **Merge:** concatenate both branches → Dense 24 (ReLU) → Dropout 0.3 → Dense 3 (softmax, `emotion_output`).

L2 regularisation (1e-4) is applied to the Conv2D and Dense layers.

### Gender Model (MFCC-only CNN)

Gender is predicted by `artifacts/gender_model/gender_cnn_best.keras`, trained in `notebooks/DeepLearning_modelling.ipynb` on the same 697 clips and the same split as the emotion model. It takes the `(40, 94, 3)` MFCC tensor, z-scored with the train-only statistics (`artifacts/gender_model/gender_mfcc_normalization.npz`): Gaussian noise (0.03) → three Conv2D blocks (16, 32, 64 filters, batch norm, ReLU, max pooling, dropout 0.20/0.25/0.30) → Global Average Pooling → Dense 64 → Dropout 0.40 → softmax over two classes (female = 0, male = 1). It has 28,210 parameters. Training uses Adam (1e-3), batch size 32, up to 100 epochs, early stopping on validation loss (patience 15) and learning-rate reduction on plateau. Three seeds (42, 43, 44) were trained; the saved model is the one with the lowest validation loss (seed 44).

### Tools and Technologies

- **Language:** Python
- **Deep learning:** TensorFlow and Keras 3
- **Audio processing:** Librosa and SoundFile
- **Data processing:** NumPy, Pandas and SciPy
- **Web application:** Streamlit
- **Visualisation:** Plotly
- **Model format:** native Keras (`.keras`) for both models

## 🚀 Installation

### Requirements

- Python compatible with TensorFlow 2.20 to 2.22.
- pip.
- The dependencies in `requirements.txt` (TensorFlow is pinned below 2.23 because both models are Keras 3 `.keras` files).
- System audio libraries `libsndfile1` and `ffmpeg` on Linux (listed in `packages.txt` for Streamlit deployment).

### Setup

1. **Clone the repository.**

   ```bash
   git clone https://github.com/cliffhds/-Speech-Emotion-Gender-Recognition.git speech-emotion-recognition
   cd speech-emotion-recognition
   ```

2. **Create and activate a virtual environment.**

   Windows PowerShell:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   macOS / Linux:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. **Install the dependencies.**

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Install system audio packages on Ubuntu/Debian if needed.**

   ```bash
   sudo apt-get update
   sudo apt-get install -y libsndfile1 ffmpeg
   ```

5. **Run the Streamlit application.**

   ```bash
   streamlit run app.py
   ```

6. Open the local URL shown by Streamlit (usually `http://localhost:8501`).

### Online Application

Deployed app: [Speech Emotion & Gender Recognition — Streamlit](https://speech-emotion-gender-recognition-app.streamlit.app/).

## 📊 Dataset Preparation

### Dataset Sources

| Dataset source | Clips | Language | Recording condition | Role in split |
|---|---:|---|---|---|
| RAVDESS | 575 | English | Studio, 24 actors | 384 train, 95 validation, 96 test |
| Non-studio batch 01 | 32 | Indonesian | Manual recordings | Validation |
| Non-studio batch 02 | 60 | English (CREMA-D-style filenames; origin not yet confirmed) | Non-studio | Test |
| Non-studio batch 03 | 19 | Indonesian | Manual recordings | Train |
| Non-studio batch 04 | 11 | Indonesian | Manual recordings | Train |

**Important:** RAVDESS is an existing dataset, so the combined dataset is not entirely primary data. The manually recorded Indonesian clips are the primary-data component. Batches are anonymous groups of recordings, not verified individual speakers.

### Dataset Summary

| Item | Description |
|---|---|
| Total audio clips | 697 (230 angry, 230 happy, 237 sad) |
| Emotion labels | Angry, Happy, Sad |
| Gender labels | Female (340), Male (357); non-studio gender labels are not independently verified, and batches 03 and 04 contain both labels |
| Audio format | WAV |
| Evaluation approach | Split by actor (RAVDESS) or batch (non-studio) |

### Dataset Split

| Split | Groups | Clips | RAVDESS | Non-studio |
|---|---:|---:|---:|---:|
| Training | 18 | 414 | 384 | 30 |
| Validation | 5 | 127 | 95 | 32 |
| Test | 5 | 156 | 96 | 60 |
| **Total** | **28** | **697** | **575** | **122** |

### Dataset Metadata

[`artifacts/metadata.csv`](artifacts/metadata.csv) has one row per clip with: `speaker_id` (actor or batch ID), `gender`, `gender_id`, `emotion`, `emotion_id`, `language`, `source` (`ravdess` or `friend_dataset`) and `split`. This is the split of the emotion model. File paths are not included.

### Download and File Availability

The repository contains the code, model, normalisation statistics, metadata, the training notebook and six example clips in [`sample_audio/`](sample_audio/). **It does not contain the full audio dataset.** Six example clips (three female and three male) are held-out RAVDESS test clips. The three Indonesian example clips come from the **validation** split, not the test split, and their gender labels are unverified. To reproduce the training notebook, obtain RAVDESS and the project recordings separately and place them under `dataset_final/{emotion}/{gender}/`.

### Preprocessing Pipeline

1. Load audio as mono at 16,000 Hz.
2. Trim leading and trailing silence with `top_db=30`.
3. Zero-pad or center-crop to three seconds (48,000 samples).
4. Peak-normalise.
5. Extract 40 MFCC coefficients with Delta and Delta-Delta, giving a `(40, 94, 3)` tensor, and 12 prosodic features.
6. Apply z-score normalisation with **training-set** statistics from `artifacts/feature_normalization.npz` (one mean and std per MFCC channel, and per prosodic feature).

Not done: pre-emphasis, noise reduction, per-coefficient or per-speaker normalisation. About 94% of clips are shorter than three seconds after trimming and are zero-padded, and about 23% of non-studio clips are longer and get cropped; both are known weaknesses.

## 🏋️ Training

Training is documented in [`notebooks/DeepLearning_modelling.ipynb`](notebooks/DeepLearning_modelling.ipynb) (executed output included). It needs the dataset, which is not in this repository.

| Parameter | Value |
|---|---|
| Input shapes | MFCC `(40, 94, 3)` and prosodic `(12,)` |
| Optimizer | Adam, learning rate 1e-3 |
| Loss | Categorical cross-entropy |
| Batch size / max epochs | 32 / 100 |
| Early stopping | Validation loss, patience 15, restore best weights (no `start_from_epoch`) |
| Learning-rate schedule | ReduceLROnPlateau: factor 0.5, patience 5, minimum 1e-5 |
| Class weights | Inverse class frequency |

The notebook compares seven configurations (small and medium CNN, with and without augmentation, one learning-rate change, one source-weighted variant, and one excluding clips over 10 s) with three seeds each. The configuration is chosen on validation only. The model in `artifacts/emotion_cnn_best.keras` is the seed with the best validation score (seed 42), not the best test score. Results vary by a point or two between runs and machines.

## 📊 Results

### Emotion: Test Set Performance

156 held-out test clips; mean and standard deviation over three seeds.

| Metric | Result |
|---|---:|
| Accuracy | **53.85% ± 1.92** |
| Macro-F1 | **0.531 ± 0.024** |
| Accuracy on unseen RAVDESS actors (96 clips) | 57.6% |
| Accuracy on the non-studio test batch (60 clips) | 47.8% |
| Chance level (3 balanced classes) | 33.3% |

The saved model (seed 42) scores 55.77% accuracy and 0.554 macro-F1 on the test set. This is slightly above the three-seed mean, so report the mean.

### Gender: Test Set Performance

156 test clips (the same test set as emotion; saved model, seed 44, selected by validation loss).

| Group | Clips | Gender accuracy |
|---|---:|---:|
| All | 156 | **80.8%** |
| All, mean of 3 seeds | 156 | 76.1% ± 4.5 (71.8%, 75.6%, 80.8%) |
| Studio RAVDESS | 96 | 90.6% |
| Non-studio recordings | 60 | 65.0% |
| Chance level (2 classes) | | 50% |

Confusion matrix (rows true, columns predicted): female 49 / 29, male 1 / 77 (`artifacts/gender_model/confusion_matrix_gender_test.png`). Female recall is 62.8% and male recall 98.7%, so almost all errors are female voices predicted as male. Per-speaker results are in `artifacts/gender_model/gender_breakdown_per_speaker.csv`. The test set has only five speakers (four RAVDESS actors and one non-studio batch): one female actor is classified correctly only 67% of the time and the non-studio batch's female clips only 30%, so a few clips move the overall figure by several points. Non-studio gender labels are unverified, so the non-studio figure is uncertain too. This model replaces the earlier multi-output model (82.0% on a different 139-clip test split); the two numbers are not comparable. Gender is inferred from voice acoustics only and should not be used to make decisions about people.

### Emotion: Cross-validation (leave-one-batch-out, macro-F1)

| Model | Mean ± std |
|---|---:|
| SVM-RBF on summary features | 0.613 ± 0.041 |
| Random Forest on summary features | 0.557 ± 0.071 |
| CNN | 0.534 ± 0.032 |

The CNN is worse than the SVM and equivalent to the Random Forest given the spread.

### Limitations

- The non-studio test set is one batch of 60 clips, probably English. **No Indonesian test set exists.**
- On the Indonesian validation batch all tested configurations collapsed to one or two classes, and the saved model never predicted "angry".
- Gender labels of some non-studio batches have not been verified, and the origin of batch 02 is unconfirmed. The gender model was trained with these labels, has only 30 non-studio training clips, and is unreliable on non-studio recordings (65.0% on 60 clips, mostly female clips predicted as male).
- Results depend on the early-stopping setting: an earlier run with `start_from_epoch=15` selected a larger model with higher RAVDESS but lower non-studio F1.

### Available Result Files

- `artifacts/test_metrics.json` — test metrics and cross-validation summary.
- `artifacts/plots/` — dataset plots, training history and the test confusion matrix.
- `artifacts/metadata.csv` — splits and sources.

## 🏗️ Project Structure

```text
-Speech-Emotion-Gender-Recognition/
├── .devcontainer/                 # Development container configuration
├── artifacts/
│   ├── gender_model/              # MFCC-only gender CNN
│   │   ├── gender_cnn_best.keras
│   │   ├── gender_mfcc_normalization.npz
│   │   ├── confusion_matrix_gender_test.png
│   │   ├── gender_results.json
│   │   └── gender_breakdown_per_speaker.csv
│   ├── plots/                     # Dataset plots, emotion training history and confusion matrix
│   ├── emotion_cnn_best.keras     # Trained multi-input 2D CNN (Keras 3)
│   ├── feature_normalization.npz  # Training-set z-score statistics (MFCC and prosodic)
│   ├── label_maps.json            # Emotion and gender label mappings
│   ├── metadata.csv               # Clip metadata and split assignments
│   ├── preprocessing_config.json  # Audio and feature extraction settings
│   └── test_metrics.json          # Emotion and gender results
├── assets/                        # Research poster 
├── notebooks/
│   └── DeepLearning_modelling.ipynb  # Preprocessing, experiments, evaluation
├── sample_audio/                  # Six example clips and manifest
├── src/
│   ├── audio_pipeline.py          # Preprocessing, MFCC and prosodic features
│   ├── model_utils.py             # Emotion model loading and inference
│   ├── gender_model.py            # Gender model loading and inference
│   └── visualizations.py          # Waveform, MFCC and probability plots
├── app.py                         # Streamlit application
├── packages.txt                   # Linux system packages
├── requirements.txt               # Python dependencies
└── README.md
```

## 📝 Citation

This project is a course research project. No journal or conference publication, DOI, or formal BibTeX record has been assigned to it.

A suggested citation for the software repository is:

> Group 8 Inside Out. (n.d.). *Speech Emotion and Gender Recognition Using MFCC Features and 2D CNNs* [Computer software]. GitHub. https://github.com/cliffhds/-Speech-Emotion-Gender-Recognition

### Research References

The following references are listed in the project poster:

1. Begazo, R., Aguilera, A., Dongo, I., & Cardinale, Y. (2024). *A Combined CNN Architecture for Speech Emotion Recognition.*
2. Pardede, H. F. P. A., Zilvan, V., Ramdan, A., & Krisnandi, D. (2023). *Deep convolutional neural networks-based features for Indonesian large vocabulary speech recognition.*
3. Zaman, K., Sah, M., Direkoglu, C., & Unoki, M. (2023). *A Survey of Audio Classification Using Deep Learning.*
4. Mountzouris, K., Perikos, I., & Hatzilygeroudis, I. (2023). *Speech Emotion Recognition Using Convolutional Neural Networks with Attention Mechanism.*
5. Ullah, R., Asif, M., Shah, W. A., Anjam, F., Ullah, I., Khurshaid, T., Wuttisittikulkij, L., Shah, S., Ali, S. M., & Alibakhshikenari, M. (2023). *Speech Emotion Recognition Using Convolution Neural Networks and Multi-Head Convolutional Transformer.*

## 🙏 Acknowledgments

The authors would like to acknowledge:

- **Big Data Lab**, Information Systems Study Program, Universitas Multimedia Nusantara (UMN).
- **Information Systems Study Program, Universitas Multimedia Nusantara (UMN)**, for the academic environment and support.
- The RAVDESS dataset creators for the English studio recordings used in this experiment.
- The individuals who contributed manually recorded Indonesian speech samples to `friend_dataset`.
- The course instructor, **Monika Evelin Johan, S.Kom., M.M.S.I.**, for guidance during the IS794 Deep Learning course.

### Project Team

**Group 8 Inside Out — Class A**

- Ranita Ivana Kols
- Annisa Illiyina
- Clifford Henry Daniel Sumampouw
- Gabriela Zahrafani
- Nadine Febrianti

## 📧 Contact

For questions, bug reports, or technical issues:

- **GitHub:** [Open an issue in this repository](https://github.com/cliffhds/-Speech-Emotion-Gender-Recognition/issues)
- **Project contact:** [clifford.henry@student.umn.ac.id](mailto:clifford.henry@student.umn.ac.id)

## 📜 License

No `LICENSE` file is currently included in the repository. The project license has therefore not been specified. Please contact the maintainers before reusing or redistributing the code, and add a license file to the repository if an explicit open-source license is intended.
