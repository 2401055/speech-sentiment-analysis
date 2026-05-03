# Speech Sentiment Analysis Web Application

This is a complete end-to-end Speech Sentiment Analysis Web Application built using Python. It leverages Digital Signal Processing (DSP) techniques and a Convolutional Neural Network (CNN) to classify the sentiment of speech audio into three categories: **Positive**, **Negative**, and **Neutral**.

## 🚀 Features

- **Audio Upload**: Supports `.wav` file uploads.
- **DSP Processing**: Extracts 40 MFCC (Mel-frequency cepstral coefficients) from audio signals using `librosa`.
- **Deep Learning**: Uses a TensorFlow/Keras CNN model trained on MFCC features treated as 2D images.
- **Visualizations**:
  - Audio Waveform
  - MFCC Heatmap
  - Spectrogram
- **Interactive UI**: Built with Streamlit for a clean, professional user experience.
- **Confidence Scores**: Displays prediction probabilities for all classes.

## 📁 Project Structure

```text
project/
├── app.py              # Streamlit web application
├── train.py            # Model training script
├── utils.py            # DSP and visualization utilities
├── model.h5            # Trained CNN model
├── requirements.txt    # Project dependencies
└── README.md           # Project documentation
```

## 🛠️ Installation & Setup

### Local Development
1. **Clone or download** the project files.
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the application**:
   ```bash
   streamlit run app.py
   ```

### ☁️ Deployment (Streamlit Cloud)
Since this app requires a Python backend, it should be deployed to **Streamlit Community Cloud** rather than GitHub Pages:
1. Push this code to a **GitHub Repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io/).
3. Connect your GitHub account.
4. Select your repository and `app.py` as the main file.
5. Click **Deploy**!

## 🧠 Model Architecture

The CNN model follows a standard architecture for image-like data:
1. **Conv2D** (32 filters, 3x3) + **ReLU**
2. **MaxPooling2D** (2x2)
3. **Conv2D** (64 filters, 3x3) + **ReLU**
4. **MaxPooling2D** (2x2)
5. **Flatten**
6. **Dense** (64 units, ReLU) + **Dropout** (0.3)
7. **Dense** (3 units, Softmax) -> Output Classes

## 📊 DSP Techniques

- **MFCC Extraction**: 40 coefficients are extracted to represent the power spectrum of the audio.
- **Normalization & Padding**: Audio signals are padded or truncated to a fixed length (100 frames) to ensure consistent input size for the CNN.
- **Visualization**: `librosa.display` and `matplotlib` are used to render the audio characteristics.

---
*Developed for University Project - High Grade Quality*
