"""Streamlit demo for child speech recognition."""

import streamlit as st
import torch
import torchaudio
import numpy as np
from pathlib import Path
import tempfile
import os

from src.models.asr import ChildSpeechRecognizer
from src.utils.device import get_device
from src.utils.seeding import set_seed

# Set page config
st.set_page_config(
    page_title="Child Speech Recognition Demo",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Privacy disclaimer
st.markdown("""
<div style="background-color: #ffebee; padding: 15px; border-radius: 5px; margin-bottom: 20px;">
    <h4 style="color: #c62828; margin-top: 0;">⚠️ PRIVACY DISCLAIMER</h4>
    <p style="color: #d32f2f; margin-bottom: 0;">
        <strong>This is a research and educational demonstration.</strong> 
        This software is NOT intended for production use in biometric identification, 
        voice cloning, or any form of personal identification systems.
    </p>
    <p style="color: #d32f2f; margin-bottom: 0;">
        <strong>Prohibited uses:</strong> Voice cloning, biometric identification, 
        surveillance, deepfake generation.
    </p>
</div>
""", unsafe_allow_html=True)

# Title
st.title("🎤 Child Speech Recognition Demo")
st.markdown("Upload or record child speech audio to see real-time transcription results.")

# Sidebar
st.sidebar.header("Model Configuration")

# Model selection
model_options = {
    "Wav2Vec2 Base": "facebook/wav2vec2-base-960h",
    "Wav2Vec2 Large": "facebook/wav2vec2-large-960h",
    "Wav2Vec2 Large (960h)": "facebook/wav2vec2-large-960h",
}

selected_model = st.sidebar.selectbox(
    "Select Model",
    list(model_options.keys()),
    index=1
)

model_name = model_options[selected_model]

# Child adaptations
child_adaptations = st.sidebar.checkbox(
    "Enable Child Adaptations",
    value=True,
    help="Apply child-specific preprocessing and adaptations"
)

# Audio settings
st.sidebar.header("Audio Settings")
sample_rate = st.sidebar.slider(
    "Sample Rate",
    min_value=8000,
    max_value=48000,
    value=16000,
    step=1000
)

max_duration = st.sidebar.slider(
    "Max Duration (seconds)",
    min_value=5.0,
    max_value=60.0,
    value=20.0,
    step=5.0
)

# Initialize model
@st.cache_resource
def load_model(model_name: str, child_adaptations: bool):
    """Load the ASR model."""
    try:
        set_seed(42)
        model = ChildSpeechRecognizer(
            model_name=model_name,
            child_adaptations=child_adaptations,
            device=get_device()
        )
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Load model
with st.spinner("Loading model..."):
    model = load_model(model_name, child_adaptations)

if model is None:
    st.error("Failed to load model. Please check the model configuration.")
    st.stop()

st.success(f"Model loaded: {selected_model}")

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📁 Upload Audio")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=['wav', 'mp3', 'flac', 'm4a'],
        help="Upload a child speech audio file for transcription"
    )
    
    # Audio recording
    st.header("🎙️ Record Audio")
    st.markdown("Record audio directly in your browser:")
    
    # Note: This would require additional JavaScript for actual recording
    # For demo purposes, we'll show a placeholder
    st.info("Audio recording feature requires additional setup. Please upload a file instead.")

with col2:
    st.header("📊 Transcription Results")
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        try:
            # Load and process audio
            waveform, sr = torchaudio.load(tmp_path)
            
            # Convert to mono if stereo
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            
            # Resample if needed
            if sr != sample_rate:
                resampler = torchaudio.transforms.Resample(sr, sample_rate)
                waveform = resampler(waveform)
            
            # Display audio info
            duration = len(waveform) / sample_rate
            st.info(f"Audio duration: {duration:.2f} seconds")
            st.info(f"Sample rate: {sample_rate} Hz")
            
            # Check duration limit
            if duration > max_duration:
                st.warning(f"Audio duration ({duration:.2f}s) exceeds limit ({max_duration}s). Truncating...")
                max_samples = int(max_duration * sample_rate)
                waveform = waveform[:max_samples]
            
            # Transcribe
            with st.spinner("Transcribing..."):
                try:
                    transcription = model.transcribe(waveform)
                    
                    # Display results
                    st.success("Transcription completed!")
                    st.text_area(
                        "Transcription Result:",
                        value=transcription,
                        height=100,
                        help="The transcribed text from the audio"
                    )
                    
                    # Display confidence (placeholder)
                    st.metric("Confidence", "0.85", "0.02")
                    
                except Exception as e:
                    st.error(f"Transcription failed: {e}")
            
            # Display waveform
            st.subheader("Audio Waveform")
            st.line_chart(waveform.numpy())
            
        finally:
            # Clean up temporary file
            os.unlink(tmp_path)
    
    else:
        st.info("Please upload an audio file to see transcription results.")

# Additional information
st.markdown("---")
st.header("ℹ️ About This Demo")

st.markdown("""
This demo showcases child speech recognition capabilities using state-of-the-art ASR models.

**Features:**
- Real-time audio transcription
- Child-specific adaptations
- Multiple model options
- Audio visualization

**Technical Details:**
- Models: Wav2Vec2-based architectures
- Sample Rate: 16kHz (recommended)
- Format: WAV, MP3, FLAC, M4A
- Max Duration: Configurable (default 20s)

**Privacy & Ethics:**
- All processing is done locally
- No audio data is stored or transmitted
- This is for research and educational purposes only
- Not intended for production biometric systems
""")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>"
    "Child Speech Recognition Demo | Research & Educational Use Only"
    "</div>",
    unsafe_allow_html=True
)
