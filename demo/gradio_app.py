"""Gradio demo for child speech recognition."""

import gradio as gr
import torch
import torchaudio
import numpy as np
from pathlib import Path
import tempfile
import os

from src.models.asr import ChildSpeechRecognizer
from src.utils.device import get_device
from src.utils.seeding import set_seed

# Privacy disclaimer
PRIVACY_DISCLAIMER = """
⚠️ **PRIVACY DISCLAIMER**

This is a research and educational demonstration. This software is NOT intended for production use in biometric identification, voice cloning, or any form of personal identification systems.

**Prohibited uses:** Voice cloning, biometric identification, surveillance, deepfake generation.

**Ethical guidelines:** Use responsibly and in accordance with applicable laws and ethical standards.
"""

# Initialize model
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
        print(f"Error loading model: {e}")
        return None

# Global model variable
current_model = None

def transcribe_audio(audio_file, model_name, child_adaptations):
    """Transcribe audio file."""
    global current_model
    
    if audio_file is None:
        return "Please upload an audio file.", None
    
    # Load model if needed
    model_key = f"{model_name}_{child_adaptations}"
    if current_model is None or current_model.model_name != model_name:
        current_model = load_model(model_name, child_adaptations)
        if current_model is None:
            return "Error loading model.", None
    
    try:
        # Load audio
        waveform, sr = torchaudio.load(audio_file)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Resample to 16kHz if needed
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            waveform = resampler(waveform)
        
        # Transcribe
        transcription = current_model.transcribe(waveform)
        
        # Create audio preview
        audio_preview = (waveform.numpy(), 16000)
        
        return transcription, audio_preview
        
    except Exception as e:
        return f"Transcription failed: {e}", None

def create_demo():
    """Create Gradio demo interface."""
    
    # Model options
    model_options = [
        ("Wav2Vec2 Base", "facebook/wav2vec2-base-960h"),
        ("Wav2Vec2 Large", "facebook/wav2vec2-large-960h"),
        ("Wav2Vec2 Large (960h)", "facebook/wav2vec2-large-960h"),
    ]
    
    with gr.Blocks(
        title="Child Speech Recognition Demo",
        theme=gr.themes.Soft(),
        css="""
        .disclaimer {
            background-color: #ffebee;
            padding: 15px;
            border-radius: 5px;
            margin-bottom: 20px;
            border-left: 4px solid #c62828;
        }
        """
    ) as demo:
        
        # Privacy disclaimer
        gr.HTML(f"""
        <div class="disclaimer">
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
        """)
        
        # Title
        gr.Markdown("# 🎤 Child Speech Recognition Demo")
        gr.Markdown("Upload child speech audio to see real-time transcription results.")
        
        with gr.Row():
            with gr.Column():
                # Input section
                gr.Markdown("## 📁 Upload Audio")
                
                audio_input = gr.Audio(
                    label="Upload Audio File",
                    type="filepath",
                    help="Upload a child speech audio file (WAV, MP3, FLAC, M4A)"
                )
                
                model_dropdown = gr.Dropdown(
                    choices=model_options,
                    value="facebook/wav2vec2-large-960h",
                    label="Select Model",
                    info="Choose the ASR model to use"
                )
                
                child_adaptations = gr.Checkbox(
                    label="Enable Child Adaptations",
                    value=True,
                    info="Apply child-specific preprocessing and adaptations"
                )
                
                transcribe_btn = gr.Button(
                    "🎯 Transcribe Audio",
                    variant="primary",
                    size="lg"
                )
            
            with gr.Column():
                # Output section
                gr.Markdown("## 📊 Transcription Results")
                
                transcription_output = gr.Textbox(
                    label="Transcription Result",
                    placeholder="Transcription will appear here...",
                    lines=5,
                    max_lines=10
                )
                
                audio_output = gr.Audio(
                    label="Audio Preview",
                    type="numpy"
                )
                
                # Metrics (placeholder)
                with gr.Row():
                    confidence_metric = gr.Number(
                        label="Confidence",
                        value=0.0,
                        precision=3
                    )
                    duration_metric = gr.Number(
                        label="Duration (s)",
                        value=0.0,
                        precision=2
                    )
        
        # Event handlers
        transcribe_btn.click(
            fn=transcribe_audio,
            inputs=[audio_input, model_dropdown, child_adaptations],
            outputs=[transcription_output, audio_output]
        )
        
        # Examples
        gr.Markdown("## 📝 Examples")
        gr.Examples(
            examples=[
                ["examples/child_speech_1.wav", "facebook/wav2vec2-large-960h", True],
                ["examples/child_speech_2.wav", "facebook/wav2vec2-base-960h", True],
            ],
            inputs=[audio_input, model_dropdown, child_adaptations],
            outputs=[transcription_output, audio_output],
            fn=transcribe_audio,
            cache_examples=False
        )
        
        # Information section
        gr.Markdown("---")
        gr.Markdown("## ℹ️ About This Demo")
        
        gr.Markdown("""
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
        - Max Duration: 60 seconds

        **Privacy & Ethics:**
        - All processing is done locally
        - No audio data is stored or transmitted
        - This is for research and educational purposes only
        - Not intended for production biometric systems
        """)
        
        # Footer
        gr.Markdown("---")
        gr.Markdown(
            "<div style='text-align: center; color: #666;'>"
            "Child Speech Recognition Demo | Research & Educational Use Only"
            "</div>"
        )
    
    return demo

def main():
    """Main function to launch the demo."""
    demo = create_demo()
    
    # Launch the demo
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        show_tips=True,
        enable_queue=True,
        max_threads=4
    )

if __name__ == "__main__":
    main()
