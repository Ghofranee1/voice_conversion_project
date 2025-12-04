import torch
import numpy as np
import os
import argparse
from pathlib import Path
import yaml

import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models.content_encoder import ContentEncoder
from models.style_encoder import StyleEncoder
from models.generator import Generator
from utils.audio_processing import AudioProcessor

class VoiceConverter:
    """
    Voice Converter: Convert voice from speaker A to speaker B
    """
    
    def __init__(self, checkpoint_path, config_path='training/config.yaml', device=None):
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Initialize audio processor
        self.audio_processor = AudioProcessor(
            sample_rate=self.config['data']['sample_rate'],
            n_fft=self.config['data']['n_fft'],
            hop_length=self.config['data']['hop_length'],
            win_length=self.config['data']['win_length'],
            n_mels=self.config['data']['n_mels'],
            fmin=self.config['data']['fmin'],
            fmax=self.config['data']['fmax']
        )
        
        # Build models
        self.build_models()
        
        # Load checkpoint
        self.load_checkpoint(checkpoint_path)
        
        # Set to eval mode
        self.content_encoder.eval()
        self.style_encoder.eval()
        self.generator.eval()
        
        print("Voice converter initialized!")
    
    def build_models(self):
        """Build models"""
        config = self.config['model']
        
        self.content_encoder = ContentEncoder(
            input_dim=config['n_mels'],
            content_dim=config['content_dim'],
            hidden_dim=config['hidden_dim'],
            num_conv_layers=config['num_conv_layers'],
            num_transformer_layers=config['num_transformer_layers']
        ).to(self.device)
        
        self.style_encoder = StyleEncoder(
            input_dim=config['n_mels'],
            style_dim=config['style_dim'],
            hidden_dims=config['style_hidden_dims']
        ).to(self.device)
        
        self.generator = Generator(
            content_dim=config['content_dim'],
            style_dim=config['style_dim'],
            output_dim=config['n_mels'],
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_generator_layers']
        ).to(self.device)
    
    def load_checkpoint(self, checkpoint_path):
        """Load trained weights"""
        print(f"Loading checkpoint from {checkpoint_path}...")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.content_encoder.load_state_dict(checkpoint['content_encoder'])
        self.style_encoder.load_state_dict(checkpoint['style_encoder'])
        self.generator.load_state_dict(checkpoint['generator'])
        
        print(f"Checkpoint loaded (epoch {checkpoint['epoch']})")
    
    @torch.no_grad()
    def convert_audio_file(self, source_audio_path, target_audio_path, output_path):
        """
        Convert voice from source to target speaker
        
        Args:
            source_audio_path: Path to source audio (speaker A)
            target_audio_path: Path to target audio (speaker B reference)
            output_path: Where to save converted audio
        """
        print(f"\nConverting:")
        print(f"  Source: {source_audio_path}")
        print(f"  Target: {target_audio_path}")
        print(f"  Output: {output_path}")
        
        # Load and process source audio
        print("Loading source audio...")
        source_audio = self.audio_processor.load_audio(source_audio_path)
        source_mel = self.audio_processor.audio_to_mel(source_audio)
        
        # Load and process target audio (for style reference)
        print("Loading target audio...")
        target_audio = self.audio_processor.load_audio(target_audio_path)
        target_mel = self.audio_processor.audio_to_mel(target_audio)
        
        # Convert to tensors
        source_mel_tensor = torch.FloatTensor(source_mel).unsqueeze(0).to(self.device)
        target_mel_tensor = torch.FloatTensor(target_mel).unsqueeze(0).to(self.device)
        
        # Extract features
        print("Extracting content and style...")
        source_content = self.content_encoder(source_mel_tensor)  # (1, time, content_dim)
        target_style = self.style_encoder(target_mel_tensor)      # (1, style_dim)
        
        # Generate converted mel-spectrogram
        print("Generating converted speech...")
        converted_mel = self.generator(source_content, target_style)  # (1, n_mels, time)
        
        # Convert back to numpy
        converted_mel = converted_mel.squeeze(0).cpu().numpy()
        
        # Convert mel-spectrogram to audio
        print("Converting mel-spectrogram to audio...")
        converted_audio = self.audio_processor.mel_to_audio(converted_mel)
        
        # Save output
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        self.audio_processor.save_audio(converted_audio, output_path)
        
        print(f"✓ Conversion complete! Saved to {output_path}")
        
        return converted_audio, converted_mel
    
    @torch.no_grad()
    def convert_with_vocoder(self, source_audio_path, target_audio_path, 
                            output_path, vocoder=None):
        """
        Convert voice using a neural vocoder (HiFi-GAN, etc.)
        This will produce much better quality than Griffin-Lim
        
        Args:
            vocoder: Pretrained vocoder model (optional)
        """
        # Similar to convert_audio_file but uses vocoder instead of Griffin-Lim
        # Implementation depends on which vocoder you use (HiFi-GAN, MelGAN, etc.)
        pass
    
    def batch_convert(self, source_dir, target_audio_path, output_dir):
        """
        Convert multiple source files to target speaker
        
        Args:
            source_dir: Directory with source audio files
            target_audio_path: Single target speaker reference
            output_dir: Where to save converted files
        """
        print(f"\nBatch conversion:")
        print(f"  Source directory: {source_dir}")
        print(f"  Target speaker: {target_audio_path}")
        print(f"  Output directory: {output_dir}")
        
        # Get all audio files
        source_files = list(Path(source_dir).glob('*.wav'))
        print(f"  Found {len(source_files)} audio files")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Convert each file
        for source_file in source_files:
            output_file = os.path.join(output_dir, f"converted_{source_file.name}")
            
            try:
                self.convert_audio_file(
                    str(source_file),
                    target_audio_path,
                    output_file
                )
            except Exception as e:
                print(f"Error converting {source_file}: {e}")
        
        print(f"\n✓ Batch conversion complete! Files saved to {output_dir}")

def main():
    parser = argparse.ArgumentParser(description='Voice Conversion Inference')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--source', type=str, required=True,
                       help='Source audio file (speaker A)')
    parser.add_argument('--target', type=str, required=True,
                       help='Target audio file (speaker B reference)')
    parser.add_argument('--output', type=str, required=True,
                       help='Output audio file path')
    parser.add_argument('--config', type=str, default='training/config.yaml',
                       help='Config file path')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Create converter
    converter = VoiceConverter(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        device=args.device
    )
    
    # Convert audio
    converter.convert_audio_file(
        source_audio_path=args.source,
        target_audio_path=args.target,
        output_path=args.output
    )

if __name__ == "__main__":
    # Example usage:
    # python convert_voice.py \
    #   --checkpoint checkpoints/checkpoint_final.pt \
    #   --source data/raw/VCTK/p225/p225_001.wav \
    #   --target data/raw/VCTK/p226/p226_001.wav \
    #   --output results/converted_p225_to_p226.wav
    
    main()