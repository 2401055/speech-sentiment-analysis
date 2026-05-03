import streamlit as st
import numpy as np
import tensorflow as tf
import os
import tempfile
from utils import extract_mfcc, plot_waveform, plot_mfcc, plot_spectrogram

# Page configuration
st.set_page_config(page_title="Speech Sentiment Analysis", page_icon="🎙️", layout="wide")

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# Load the model
@st.cache_resource
def load_sentiment_model():
    if os.path.exists("model.h5"):
        return tf.keras.models.load_model("model.h5")
    return None

model = load_sentiment_model()
classes = ['Positive', 'Negative', 'Neutral']
emojis = {'Positive': '😊', 'Negative': '😠', 'Neutral': '😐'}

# Sidebar
st.sidebar.title("Settings & Info")
st.sidebar.info("This app uses a CNN model trained on MFCC features to analyze the sentiment of speech audio.")
st.sidebar.markdown("### How it works:")
st.sidebar.write("1. Upload a .wav file")
st.sidebar.write("2. DSP extracts MFCC features")
st.sidebar.write("3. CNN predicts sentiment")
st.sidebar.write("4. Visualizations are generated")

# Main UI
st.title("🎙️ Speech Sentiment Analysis")
st.markdown("---")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Upload Audio")
    uploaded_file = st.file_uploader("Choose a .wav file", type=["wav"])
    
    if uploaded_file is not None:
        # Save uploaded file to a temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
            
        st.audio(uploaded_file, format='audio/wav')
        
        if st.button("Analyze Sentiment"):
            with st.spinner("Processing audio and predicting..."):
                # 1. Extract MFCC
                mfccs = extract_mfcc(tmp_path)
                
                if mfccs is not None:
                    # 2. Prepare for prediction
                    # Reshape to (1, 40, 100, 1)
                    input_data = mfccs.reshape(1, 40, 100, 1)
                    
                    # 3. Predict
                    prediction = model.predict(input_data)
                    class_idx = np.argmax(prediction)
                    confidence = prediction[0][class_idx]
                    result = classes[class_idx]
                    
                    # 4. Display Result
                    st.markdown("### 2. Prediction Result")
                    st.markdown(f"""
                        <div class="prediction-card">
                            <h1 style='font-size: 60px;'>{emojis[result]}</h1>
                            <h2>{result}</h2>
                            <p>Confidence: {confidence:.2%}</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Show probabilities
                    st.markdown("#### Confidence Scores")
                    for i, prob in enumerate(prediction[0]):
                        st.write(f"{classes[i]}:")
                        st.progress(float(prob))
                        
                    # Store results in session state for visualization
                    st.session_state['mfccs'] = mfccs
                    st.session_state['tmp_path'] = tmp_path
                    st.session_state['analyzed'] = True
                else:
                    st.error("Error processing audio file. Please ensure it's a valid .wav file.")

with col2:
    st.subheader("3. Visualizations")
    if 'analyzed' in st.session_state and st.session_state['analyzed']:
        # Waveform
        st.write("#### Audio Waveform")
        fig_wave = plot_waveform(st.session_state['tmp_path'])
        st.pyplot(fig_wave)
        
        # MFCC Heatmap
        st.write("#### MFCC Heatmap")
        fig_mfcc = plot_mfcc(st.session_state['mfccs'])
        st.pyplot(fig_mfcc)
        
        # Spectrogram
        st.write("#### Spectrogram")
        fig_spec = plot_spectrogram(st.session_state['tmp_path'])
        st.pyplot(fig_spec)
    else:
        st.info("Upload and analyze an audio file to see visualizations.")

# Footer
st.markdown("---")
st.markdown("Created for University Project - Speech Sentiment Analysis using DSP & Deep Learning")
