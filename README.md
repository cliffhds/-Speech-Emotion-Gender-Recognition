# Speech Emotion and Gender Recognition Using MFCC and a Multi-Output 2D CNN

**IS794 Deep Learning — Group 8 Inside Out, Class A**  
**Information Systems Study Program, Universitas Multimedia Nusantara (UMN)**

## Research Poster

<p align="center">
  <img src="assets/research-poster.png" alt="Research poster: Speech Emotion and Gender Recognition Using MFCC and a Multi-Output 2D CNN" width="850">
</p>

<p align="center">
  <a href="assets/research-poster.pdf">View or download the poster as PDF</a>
</p>

This project develops a speech classification system that predicts a speaker's vocal emotion and gender from audio. It uses Mel-Frequency Cepstral Coefficients (MFCC), Delta, and Delta-Delta features as input to a Multi-Output 2D Convolutional Neural Network (CNN). A Streamlit application provides an interface for audio upload, microphone recording, prediction, and result visualization.

**Research title (Indonesian):** *Klasifikasi Emosi dan Jenis Kelamin Berdasarkan Fitur Audio Mel-Frequency Cepstral Coefficients (MFCC) Menggunakan Multi-Output 2D Convolutional Neural Network.*

## 📋 Overview

Speech Emotion Recognition (SER) aims to identify emotional expression from the acoustic characteristics of speech. However, speech recordings can vary because of speaker identity, gender, language, and recording conditions. This project explores a multi-output deep learning approach that predicts emotion and gender simultaneously from the same audio representation.

The experiment uses a bilingual collection of **699 audio clips from 28 speaker IDs**. It combines English studio recordings from the **RAVDESS** dataset with manually recorded Indonesian audio from the project's **friend_dataset**. The data is divided by speaker ID into training, validation, and test sets to evaluate the model on speakers not used in the corresponding training split.

The audio pipeline converts recordings to mono 16 kHz audio, trims silence, standardizes the clip length to three seconds, and extracts 40 MFCC coefficients together with Delta and Delta-Delta features. These three feature channels are passed to a Multi-Output 2D CNN built with TensorFlow and Keras.

The two prediction tasks are:

- **Emotion classification:** Angry, Happy, and Sad.
- **Gender classification:** Female and Male.

The trained model is integrated into a Streamlit application for interactive inference and visualization.

### Key Features

- **Multi-output prediction:** Produces emotion and gender predictions from one audio input using two output heads.
- **Bilingual audio support:** The research dataset combines English studio recordings and manually recorded Indonesian audio.
- **Audio input options:** The web app accepts audio uploads and microphone recordings. It also provides held-out test examples.
- **Multiple audio formats:** The interface supports `.wav`, `.mp3`, `.ogg`, `.flac`, and `.m4a` input files.
- **MFCC feature visualization:** Displays the base MFCC, Delta, and Delta-Delta channels as heatmaps.
- **Waveform visualization:** Compares the original waveform with the processed three-second audio window.
- **Prediction confidence:** Displays class probabilities for emotion and gender.
- **Model evaluation and dataset insights:** Provides dataset breakdowns, training curves, test-set confusion matrices, and emotion-performance analysis by gender.
- **Speaker-independent evaluation:** Uses a speaker-ID-based train/validation/test split.

## 🎯 Key Contributions

1. **Joint emotion and gender classification.** The project implements a shared 2D CNN feature extractor with separate softmax output heads for emotion and gender.
2. **Bilingual audio experiment.** It combines English studio audio with manually recorded Indonesian audio to examine speech classification across different languages and recording conditions.
3. **Speaker-ID-based data split.** The dataset is divided by speaker identity to reduce the risk of having the same speaker represented across training and evaluation splits.
4. **Three-channel acoustic representation.** MFCC, Delta, and Delta-Delta features are stacked to represent both spectral information and changes in the speech signal over time.
5. **Interactive application.** The trained model is made accessible through a Streamlit application that supports audio input, prediction, confidence visualization, and acoustic feature inspection.
6. **Gender-group performance analysis.** The experiment reports emotion-classification performance separately for female and male test speakers to identify differences in model performance.

## Project Architecture / Research Workflow

The following diagram summarizes the audio-processing and prediction workflow implemented by the project.

```mermaid
flowchart TD
    A[Audio input: upload, microphone, or test sample] --> B[Load audio as mono at 16 kHz]
    B --> C[Trim leading and trailing silence]
    C --> D[Pad or center-crop to 3 seconds / 48,000 samples]
    D --> E[Peak normalization]
    E --> F[Extract 40 MFCC coefficients]
    F --> G[Calculate Delta and Delta-Delta]
    G --> H[Stack features into a 40 x 94 x 3 tensor]
    H --> I[Apply training-set z-score normalization]
    I --> J[Multi-Output 2D CNN]
    J --> K[Emotion output: Angry, Happy, Sad]
    J --> L[Gender output: Female, Male]
    K --> M[Predictions and class probabilities]
    L --> M
    M --> N[Streamlit results and visualizations]
```

### Model Architecture

The model receives an input tensor with the shape **`(40, 94, 3)`**. The architecture documented in the project code consists of:

1. **Input and noise regularization:** MFCC feature input followed by Gaussian Noise with a standard deviation of `0.03`.
2. **Convolutional feature extractor:** Three Conv2D blocks with `3 × 3` kernels and `16`, `32`, and `64` filters. Each block uses batch normalization, ReLU activation, `2 × 2` max pooling, and dropout rates of `0.20`, `0.25`, and `0.30` respectively. L2 regularization is used in the convolutional and dense layers.
3. **Shared feature layer:** Global Average Pooling followed by a 64-unit ReLU dense layer and dropout of `0.40`.
4. **Emotion output head:** A three-unit softmax layer for Angry, Happy, and Sad.
5. **Gender output head:** A two-unit softmax layer for Female and Male.

### Tools and Technologies

- **Programming language:** Python
- **Deep learning:** TensorFlow and Keras
- **Audio processing:** Librosa and SoundFile
- **Data processing:** NumPy, Pandas, and SciPy
- **Web application:** Streamlit
- **Visualization:** Plotly
- **Model format:** Keras HDF5 (`.h5`)

## 🚀 Installation

### Requirements

- Python version compatible with TensorFlow 2.18 or newer.
- pip package installer.
- The dependencies listed in `requirements.txt`.
- System audio libraries: `libsndfile1` and `ffmpeg` on Linux environments where they are required.

The repository's `requirements.txt` includes Streamlit, TensorFlow (or TensorFlow CPU on Linux), Librosa, SoundFile, h5py, NumPy, Pandas, Plotly, and SciPy. The `packages.txt` file lists the additional Linux system packages used by the Streamlit deployment.

### Setup

1. **Clone the repository.**

   ```bash
   git clone https://github.com/cliffhds/-Speech-Emotion-Gender-Recognition.git speech-emotion-gender-recognition
   cd speech-emotion-gender-recognition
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

3. **Install the Python dependencies.**

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Install the required system audio packages on Ubuntu/Debian if they are not already available.**

   ```bash
   sudo apt-get update
   sudo apt-get install -y libsndfile1 ffmpeg
   ```

5. **Run the Streamlit application.**

   ```bash
   streamlit run app.py
   ```

6. Open the local URL displayed in the terminal by Streamlit (usually `http://localhost:8501`).

### Online Application

The project poster lists the deployed Streamlit application at: [Speech Emotion & Gender Recognition — Streamlit](https://speech-emotion-gender-recognition-app.streamlit.app/).

## 📊 Dataset Preparation

### Dataset Name and Sources

The experiment uses a combined dataset referred to in the project files as the speech emotion and gender dataset. It consists of two sources:

| Dataset source | Language | Recording condition | Data type |
|---|---|---|---|
| RAVDESS | English | Studio recordings | Secondary dataset |
| `friend_dataset` | Indonesian | Manually recorded, non-studio audio | Primary data collected for this project |

**Important:** The combined dataset is not entirely primary data because RAVDESS is an existing dataset. The manually recorded Indonesian `friend_dataset` is the primary-data component. This distinction is important when assessing the project against a requirement that asks for primary data only.

### Dataset Summary

| Item | Description |
|---|---|
| Total audio clips | 699 |
| Speaker IDs | 28 (24 studio actors and 4 non-studio speakers, as reported in the project poster) |
| Emotion labels | Angry, Happy, Sad |
| Gender labels | Female, Male |
| Languages | English and Indonesian |
| Language distribution | 82.52% English and 17.48% Indonesian, as reported in the project poster |
| Audio file format | WAV recordings |
| Evaluation approach | Speaker-ID-based split |

### Dataset Split

| Split | Number of clips | Percentage |
|---|---:|---:|
| Training | 488 | 69.81% |
| Validation | 72 | 10.30% |
| Test | 139 | 19.89% |
| **Total** | **699** | **100%** |

### Dataset Metadata

The repository includes [`artifacts/metadata.csv`](artifacts/metadata.csv), which contains one record per audio clip and the following fields:

- `file_path`: path associated with the audio file.
- `speaker_id`: speaker identifier.
- `gender` and `gender_id`: gender label and encoded label.
- `emotion` and `emotion_id`: emotion label and encoded label.
- `language`: language code (`en` or `id`).
- `source`: dataset source (`studio` or `friend_dataset`).
- `split`: assigned split (`train`, `val`, or `test`).

### Download and File Availability

Clone the repository to obtain the project code, model artifacts, metadata, and the example audio files:

```bash
git clone https://github.com/cliffhds/-Speech-Emotion-Gender-Recognition.git
```

The repository contains six held-out WAV examples in [`sample_audio/`](sample_audio/) and the 699-record metadata index in [`artifacts/metadata.csv`](artifacts/metadata.csv). The paths recorded in the metadata refer to files under `dataset_final/dataset_final/...`.

**Dataset availability note:** In the public repository's visible file tree, the full `dataset_final/` audio directory is not listed. Therefore, the metadata index and six example clips should not be treated as proof that all 699 original audio files are included in the clone. To reproduce the full experiment, make sure the original audio folders are made available and placed at the paths referenced by `metadata.csv`, or provide a separate dataset download link with the necessary access permissions.

The preprocessing pipeline expects audio to be:

1. Loaded as mono audio at 16,000 Hz.
2. Trimmed to remove leading and trailing silence using `top_db=30`.
3. Padded or center-cropped to three seconds (48,000 samples).
4. Peak-normalized.
5. Converted into 40 MFCC coefficients, Delta, and Delta-Delta features.
6. Stacked into a feature tensor of shape `(40, 94, 3)` and normalized using the training-set z-score statistics stored in `artifacts/mfcc_normalization.npz`.

## 🏋️ Training

### Training Setup

The experiment uses a speaker-ID-based split with 488 training clips, 72 validation clips, and 139 test clips. The training history available in [`artifacts/training_log.csv`](artifacts/training_log.csv) records 41 epochs (epoch indices 0–40).

The training and preprocessing information available in the repository and project poster includes:

| Parameter | Value |
|---|---|
| Input feature shape | `(40, 94, 3)` |
| Sample rate | 16,000 Hz |
| Target audio duration | 3 seconds / 48,000 samples |
| Number of MFCC coefficients | 40 |
| FFT size (`n_fft`) | 1,024 |
| Hop length (`hop_length`) | 512 |
| Silence-trimming threshold | 30 dB (`top_db=30`) |
| Gaussian noise | 0.03 |
| Convolution blocks | 3, with 16, 32, and 64 filters |
| Dropout in convolution blocks | 0.20, 0.25, and 0.30 |
| Shared dense layer | 64 units, ReLU |
| Shared dense dropout | 0.40 |
| Output layers | 3 emotion classes and 2 gender classes, each with softmax |
| Recorded training epochs | 41 |

The training log records a learning-rate progression from `0.001` to `0.000015625`. The repository also contains the trained model weights and preprocessing artifacts needed for inference.

### Training Script Availability

The public repository currently provides the trained model (`artifacts/emotion_gender_cnn.h5`), training history (`artifacts/training_log.csv`), evaluation metrics, and the model architecture reconstruction used for loading. It does **not** contain a standalone `train.py` script or the original training notebook. For that reason, a reproducible model-training command, optimizer configuration, batch size, and complete training procedure cannot be specified from the files currently provided.

To run the existing trained model in the web application, use:

```bash
streamlit run app.py
```

This command starts the inference application; it does not retrain the CNN.

## 📊 Results

### Test Set Performance

The final evaluation uses 139 held-out test samples.

| Metric | Result |
|---|---:|
| Emotion accuracy | **51.80%** (72 of 139 predictions correct) |
| Emotion Macro F1-score | **45.58%** |
| Gender accuracy | **82.01%** (reported in the project poster) |
| Emotion majority-class reference | 33.81% (training-set reference) |

The emotion accuracy is approximately 17.99 percentage points above the reported training-set majority-class reference. This indicates improvement over that simple reference, although the emotion-classification performance still leaves room for improvement.

### Emotion Classification by Gender

| Test group | Number of samples | Emotion accuracy | Emotion Macro F1-score |
|---|---:|---:|---:|
| Female | 82 | 56.10% | 49.32% |
| Male | 57 | 45.61% | 39.26% |

The results show a difference in emotion-classification performance between female and male test speakers. This is a performance observation from this test set and should not be interpreted as evidence that gender alone causes the difference.

### Available Result Files

The repository includes the following evaluation and visualization materials:

- `artifacts/test_metrics.json` — emotion test accuracy, emotion Macro F1-score, majority-class reference, and per-gender emotion metrics.
- `artifacts/training_log.csv` — training and validation metrics across 41 epochs.
- `artifacts/plots/` — EDA plots and evaluation visualizations, including confusion-matrix images.
- `artifacts/metadata.csv` — dataset labels, source information, speaker IDs, and split assignments.

## 🏗️ Project Structure

The main repository structure is:

```text
-Speech-Emotion-Gender-Recognition/
├── .devcontainer/                 # Development container configuration
├── artifacts/                     # Trained model and experiment artifacts
│   ├── plots/                     # EDA and evaluation visualizations
│   ├── emotion_gender_cnn.h5      # Trained Multi-Output 2D CNN
│   ├── label_maps.json            # Emotion and gender label mappings
│   ├── metadata.csv               # Dataset metadata and split assignments
│   ├── mfcc_normalization.npz     # Training-set normalization statistics
│   ├── preprocessing_config.json  # Audio and feature extraction settings
│   ├── test_metrics.json          # Test-set evaluation metrics
│   └── training_log.csv           # Training and validation history
├── sample_audio/                  # Six held-out WAV examples and manifest
├── src/
│   ├── __init__.py
│   ├── audio_pipeline.py           # Audio preprocessing and MFCC extraction
│   ├── model_utils.py              # CNN architecture, model loading, and inference
│   └── visualizations.py           # Waveform, MFCC, EDA, and metric plots
├── app.py                         # Main Streamlit application
├── packages.txt                   # Linux system packages for deployment
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

## 📝 Citation

This project is a course research project. No journal or conference publication, DOI, or formal BibTeX record has been assigned to it.

A suggested citation for the software repository is:

> Group 8 Inside Out. (n.d.). *Speech Emotion and Gender Recognition Using MFCC and a Multi-Output 2D CNN* [Computer software]. GitHub. https://github.com/cliffhds/-Speech-Emotion-Gender-Recognition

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
