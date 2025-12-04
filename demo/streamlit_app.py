# demo/streamlit_app.py

import streamlit as st
import torch
import os
import sys
import tempfile
from pathlib import Path

# Add parent directory to path
sys.path.append('..')
from inference.convert_voice import VoiceConverter

# Page config
st.set_page_config(
    page_title="Voice Conversion Demo",
    page_icon="🎤",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #555;
        text-align: center;
        margin-bottom: 3rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-size: 1.2rem;
        padding: 0.75rem;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">🎤 Voice Conversion System</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Convert speech from Speaker A to sound like Speaker B</p>', 
           unsafe_allow_html=True)

# Sidebar - Model Settings
st.sidebar.title("⚙️ Settings")

# Checkpoint selection
checkpoint_path = st.sidebar.text_input(
    "Model Checkpoint Path",
    value="checkpoints/checkpoint_final.pt",
    help="Path to trained model checkpoint"
)

config_path = st.sidebar.text_input(
    "Config File Path",
    value="training/config.yaml",
    help="Path to configuration file"
)

# Device selection
device = st.sidebar.selectbox(
    "Device",
    ["cuda" if torch.cuda.is_available() else "cpu"],
    help="Computing device"
)

# Initialize converter
@st.cache_resource
def load_converter(checkpoint_path, config_path, device):
    """Load voice converter model (cached)"""
    try:
        converter = VoiceConverter(
            checkpoint_path=checkpoint_path,
            config_path=config_path,
            device=device
        )
        return converter, True
    except Exception as e:
        return str(e), False

# Load model
with st.spinner("Loading model..."):
    converter, success = load_converter(checkpoint_path, config_path, device)

if not success:
    st.error(f"❌ Failed to load model: {converter}")
    st.stop()
else:
    st.sidebar.success("✅ Model loaded successfully!")

# Main interface
st.markdown("---")

# Two column layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("🎙️ Source Audio (Speaker A)")
    st.write("Upload the audio you want to convert")
    
    source_file = st.file_uploader(
        "Choose source audio file",
        type=['wav', 'mp3', 'flac'],
        key="source",
        help="This is the content that will be converted"
    )
    
    if source_file:
        st.audio(source_file, format='audio/wav')
        st.success(f"✓ Source loaded: {source_file.name}")

with col2:
    st.subheader("🎯 Target Audio (Speaker B)")
    st.write("Upload a reference audio from the target speaker")
    
    target_file = st.file_uploader(
        "Choose target audio file",
        type=['wav', 'mp3', 'flac'],
        key="target",
        help="This provides the voice style for conversion"
    )
    
    if target_file:
        st.audio(target_file, format='audio/wav')
        st.success(f"✓ Target loaded: {target_file.name}")

# Conversion button
st.markdown("---")

convert_button = st.button("🎵 Convert Voice", type="primary")

if convert_button:
    if not source_file or not target_file:
        st.warning("⚠️ Please upload both source and target audio files")
    else:
        # Create temp directory for processing
        with tempfile.TemporaryDirectory() as temp_dir:
            # Save uploaded files
            source_path = os.path.join(temp_dir, "source.wav")
            target_path = os.path.join(temp_dir, "target.wav")
            output_path = os.path.join(temp_dir, "converted.wav")
            
            with open(source_path, "wb") as f:
                f.write(source_file.getbuffer())
            
            with open(target_path, "wb") as f:
                f.write(target_file.getbuffer())
            
            # Convert
            with st.spinner("🔄 Converting voice... This may take a moment..."):
                try:
                    converted_audio, converted_mel = converter.convert_audio_file(
                        source_audio_path=source_path,
                        target_audio_path=target_path,
                        output_path=output_path
                    )
                    
                    # Display results
                    st.success("✅ Conversion complete!")
                    
                    st.markdown("---")
                    st.subheader("🎉 Converted Audio (A speaking with B's voice)")
                    
                    # Play converted audio
                    with open(output_path, 'rb') as f:
                        st.audio(f.read(), format='audio/wav')
                    
                    # Download button
                    with open(output_path, 'rb') as f:
                        st.download_button(
                            label="📥 Download Converted Audio",
                            data=f.read(),
                            file_name="converted_voice.wav",
                            mime="audio/wav"
                        )
                    
                    # Show mel-spectrogram visualization
                    st.subheader("📊 Mel-Spectrogram Comparison")
                    
                    import matplotlib.pyplot as plt
                    import numpy as np
                    
                    # Load original mels
                    source_mel = converter.audio_processor.audio_to_mel(
                        converter.audio_processor.load_audio(source_path)
                    )
                    target_mel = converter.audio_processor.audio_to_mel(
                        converter.audio_processor.load_audio(target_path)
                    )
                    
                    # Create comparison plot
                    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
                    
                    axes[0].imshow(source_mel, aspect='auto', origin='lower', cmap='viridis')
                    axes[0].set_title('Source (Speaker A)')
                    axes[0].set_ylabel('Mel Frequency')
                    
                    axes[1].imshow(target_mel, aspect='auto', origin='lower', cmap='viridis')
                    axes[1].set_title('Target Reference (Speaker B)')
                    axes[1].set_ylabel('Mel Frequency')
                    
                    axes[2].imshow(converted_mel, aspect='auto', origin='lower', cmap='viridis')
                    axes[2].set_title('Converted (A→B)')
                    axes[2].set_ylabel('Mel Frequency')
                    axes[2].set_xlabel('Time')
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    
                except Exception as e:
                    st.error(f"❌ Conversion failed: {str(e)}")
                    st.exception(e)

# Information section
st.markdown("---")
st.markdown("### ℹ️ How it works")

with st.expander("Click to learn more about the voice conversion process"):
    st.markdown("""
    **Voice Conversion Pipeline:**
    
    1. **Content Extraction**: The system analyzes Speaker A's audio to extract the linguistic content 
       (what is being said) using a CNN + Transformer encoder.
    
    2. **Style Extraction**: Speaker B's voice characteristics (timbre, prosody, intonation) are captured 
       using a CNN-based style encoder.
    
    3. **Voice Generation**: A generator network combines A's content with B's style to produce a 
       mel-spectrogram that sounds like B speaking A's words.
    
    4. **Audio Synthesis**: The mel-spectrogram is converted back to audio waveform using a vocoder.
    
    **Key Features:**
    - Preserves the spoken content from source
    - Applies the vocal characteristics of target
    - Works with any speaker pair
    - Trained on multi-speaker datasets (VCTK, LibriTTS)
    """)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>Voice Conversion System | Deep Learning Mini-Project</p>
        <p>Aya Bouagga & Ghofrane Lakhal | ENSIT M2ISI 2025-2026</p>
    </div>
    """,
    unsafe_allow_html=True
)