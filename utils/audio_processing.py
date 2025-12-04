# utils/audio_processing.py

import librosa
import numpy as np
import torch
import torchaudio
from scipy import signal

class AudioProcessor:
    """
    Convert audio to mel-spectrograms and back
    """
    
    def __init__(self, 
                 sample_rate=22050,
                 n_fft=1024,
                 hop_length=256,
                 win_length=1024,
                 n_mels=80,
                 fmin=0,
                 fmax=8000,
                 normalize=True):
        
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax
        self.normalize = normalize
        
        # Create mel filterbank
        self.mel_basis = librosa.filters.mel(
            sr=sample_rate,
            n_fft=n_fft,
            n_mels=n_mels,
            fmin=fmin,
            fmax=fmax
        )
    
    def load_audio(self, path, duration=None):
        """
        Load audio file
        
        Args:
            path: audio file path
            duration: optional duration in seconds
            
        Returns:
            audio waveform (numpy array)
        """
        audio, sr = librosa.load(path, sr=self.sample_rate, duration=duration)
        
        # Normalize
        if self.normalize:
            audio = audio / np.max(np.abs(audio) + 1e-6)
        
        return audio
    
    def audio_to_mel(self, audio):
        """
        Convert audio waveform to mel-spectrogram
        
        Args:
            audio: numpy array of audio samples
            
        Returns:
            mel-spectrogram (n_mels, time_steps)
        """
        # Compute STFT
        stft = librosa.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window='hann',
            center=True,
            pad_mode='reflect'
        )
        
        # Magnitude spectrogram
        magnitude = np.abs(stft)
        
        # Convert to mel scale
        mel_spec = np.dot(self.mel_basis, magnitude)
        
        # Convert to log scale (dB)
        mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Normalize to [-1, 1]
        if self.normalize:
            mel_spec = self.normalize_mel(mel_spec)
        
        return mel_spec
    
    def normalize_mel(self, mel_spec, min_db=-100, max_db=0):
        """
        Normalize mel-spectrogram to [-1, 1]
        """
        mel_spec = np.clip(mel_spec, min_db, max_db)
        mel_spec = (mel_spec - min_db) / (max_db - min_db)  # [0, 1]
        mel_spec = 2 * mel_spec - 1  # [-1, 1]
        return mel_spec
    
    def denormalize_mel(self, mel_spec, min_db=-100, max_db=0):
        """
        Denormalize mel-spectrogram from [-1, 1]
        """
        mel_spec = (mel_spec + 1) / 2  # [0, 1]
        mel_spec = mel_spec * (max_db - min_db) + min_db
        return mel_spec
    
    def mel_to_audio(self, mel_spec, n_iter=32):
        """
        Convert mel-spectrogram back to audio using Griffin-Lim
        Note: For better quality, use a neural vocoder like HiFi-GAN
        
        Args:
            mel_spec: mel-spectrogram (n_mels, time_steps)
            n_iter: number of Griffin-Lim iterations
            
        Returns:
            audio waveform
        """
        # Denormalize
        if self.normalize:
            mel_spec = self.denormalize_mel(mel_spec)
        
        # Convert from dB to power
        mel_spec = librosa.db_to_power(mel_spec)
        
        # Convert from mel to linear spectrogram
        linear_spec = np.dot(self.mel_basis.T, mel_spec)
        
        # Griffin-Lim algorithm
        audio = librosa.griffinlim(
            linear_spec,
            n_iter=n_iter,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window='hann',
            center=True
        )
        
        return audio
    
    def process_file(self, input_path, output_path=None):
        """
        Process a single audio file to mel-spectrogram
        
        Args:
            input_path: input audio file
            output_path: output .npy file (optional)
            
        Returns:
            mel-spectrogram
        """
        # Load audio
        audio = self.load_audio(input_path)
        
        # Convert to mel
        mel_spec = self.audio_to_mel(audio)
        
        # Save if output path provided
        if output_path:
            np.save(output_path, mel_spec)
        
        return mel_spec
    
    def save_audio(self, audio, path, sample_rate=None):
        """
        Save audio to file
        """
        if sample_rate is None:
            sample_rate = self.sample_rate
        
        import soundfile as sf
        sf.write(path, audio, sample_rate)

# Preprocessing script
def preprocess_dataset(speaker_files, output_dir='data/processed', max_duration=4.0):
    """
    Preprocess entire dataset to mel-spectrograms
    
    Args:
        speaker_files: dict {speaker_id: [list of wav files]}
        output_dir: where to save processed files
        max_duration: maximum audio duration in seconds
    """
    import os
    from tqdm import tqdm
    
    print("\nPreprocessing audio to mel-spectrograms...")
    print("=" * 50)
    
    processor = AudioProcessor()
    
    os.makedirs(output_dir, exist_ok=True)
    
    processed_count = 0
    failed_count = 0
    
    for speaker_id, files in tqdm(speaker_files.items(), desc="Speakers"):
        # Create speaker directory
        speaker_dir = os.path.join(output_dir, speaker_id)
        os.makedirs(speaker_dir, exist_ok=True)
        
        for wav_file in files:
            try:
                # Generate output filename
                basename = os.path.basename(wav_file).replace('.wav', '.npy')
                output_path = os.path.join(speaker_dir, basename)
                
                # Skip if already processed
                if os.path.exists(output_path):
                    continue
                
                # Process
                audio = processor.load_audio(wav_file, duration=max_duration)
                mel_spec = processor.audio_to_mel(audio)
                
                # Save
                np.save(output_path, mel_spec)
                processed_count += 1
                
            except Exception as e:
                print(f"Failed to process {wav_file}: {e}")
                failed_count += 1
    
    print(f"\nProcessed: {processed_count} files")
    print(f"Failed: {failed_count} files")
    print(f"Saved to: {output_dir}")

if __name__ == "__main__":
    import json
    
    # Load speaker files
    with open('data/speaker_files.json', 'r') as f:
        speaker_files = json.load(f)
    
    # Preprocess all files
    preprocess_dataset(speaker_files)
    
    print("\n" + "=" * 50)
    print("Audio preprocessing complete!")
    print("=" * 50)