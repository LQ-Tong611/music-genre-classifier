# 🎧 AI Music Genre Classifier

A lightweight, production-ready Convolutional Neural Network (CNN) built with PyTorch to classify music genres from raw audio files using Mel Spectrogram feature extraction. 

This project bridges the gap between Deep Learning and Digital Signal Processing (DSP), serving as the foundational engine for future AI-driven acoustic applications.

## ✨ Features
* **End-to-End Pipeline:** From raw `.wav` ingestion to mathematical feature extraction and neural network inference.
* **CLI Inference Tool:** A clean command-line interface for instant audio analysis.
* **DSP Integration:** Utilizes `librosa` for high-fidelity audio processing and Mel-Frequency Cepstral Coefficient (MFCC) extraction.

## 📂 Project Structure
```text
MUSIC_GENRE_CLASSIFIER/
├── data/               # GTZAN dataset (Ignored in Git)
├── models/             
│   └── genre_cnn.pth   # Saved PyTorch model weights
├── notebooks/          # Jupyter notebooks for data exploration & training
├── src/                
│   ├── dataset.py      # Audio processing & PyTorch Dataset class
│   ├── model.py        # Tiny CNN Architecture
│   └── predict.py      # Inference CLI tool
├── .gitignore
├── README.md
├── requirements.txt    # Python dependencies
└── train.py            # Main training pipeline