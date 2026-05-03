import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import os

def extract_mfcc(file_path, n_mfcc=40, max_pad_len=100):
    """
    Extract MFCC features from an audio file and pad/truncate to a fixed length.
    
    Args:
        file_path (str): Path to the audio file.
        n_mfcc (int): Number of MFCC coefficients to extract.
        max_pad_len (int): Fixed length for the time dimension.
        
    Returns:
        np.ndarray: MFCC features of shape (n_mfcc, max_pad_len).
    """
    try:
        # Load audio file
        audio, sr = librosa.load(file_path, res_type='kaiser_fast')
        
        # Extract MFCC features
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        
        # Pad or truncate to fixed length
        if mfccs.shape[1] < max_pad_len:
            pad_width = max_pad_len - mfccs.shape[1]
            mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
        else:
            mfccs = mfccs[:, :max_pad_len]
            
        return mfccs
    except Exception as e:
        print(f"Error extracting MFCC from {file_path}: {e}")
        return None

def plot_waveform(file_path):
    """Generate a waveform plot for the audio file."""
    audio, sr = librosa.load(file_path)
    fig, ax = plt.subplots(figsize=(10, 3))
    librosa.display.waveshow(audio, sr=sr, ax=ax)
    ax.set_title("Audio Waveform")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    return fig

def plot_mfcc(mfccs):
    """Generate a heatmap for the MFCC features."""
    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(mfccs, x_axis='time', ax=ax)
    fig.colorbar(img, ax=ax)
    ax.set_title("MFCC Heatmap")
    return fig

def plot_spectrogram(file_path):
    """Generate a spectrogram for the audio file."""
    audio, sr = librosa.load(file_path)
    X = librosa.stft(audio)
    Xdb = librosa.amplitude_to_db(abs(X))
    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(Xdb, sr=sr, x_axis='time', y_axis='hz', ax=ax)
    fig.colorbar(img, ax=ax)
    ax.set_title("Spectrogram (Hz)")
    return fig
