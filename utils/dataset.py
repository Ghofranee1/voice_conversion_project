# utils/dataset.py

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
import os
from pathlib import Path
import json

class VoiceConversionDataset(Dataset):
    """
    Dataset for voice conversion training
    
    Returns pairs of:
    - Source mel-spectrogram (from speaker A)
    - Target mel-spectrogram (from speaker B)
    - Source speaker ID
    - Target speaker ID
    - Source style embedding
    - Target style embedding
    """
    
    def __init__(self,
                 processed_dir='data/processed',
                 speaker_files_path='data/speaker_files.json',
                 speaker_embeddings_path='data/speaker_embeddings/speaker_embeddings.npz',
                 mode='train',
                 max_length=128,
                 min_length=32):
        
        self.processed_dir = processed_dir
        self.mode = mode
        self.max_length = max_length
        self.min_length = min_length
        
        # Load speaker files
        with open(speaker_files_path, 'r') as f:
            self.speaker_files = json.load(f)
        
        # Load speaker embeddings
        embeddings_data = np.load(speaker_embeddings_path)
        self.speaker_embeddings = {
            key: embeddings_data[key] for key in embeddings_data.files
        }
        
        # Get list of speakers
        self.speaker_ids = list(self.speaker_files.keys())
        
        # Build file index
        self.build_file_index()
        
        print(f"Dataset ({mode}) initialized:")
        print(f"  Speakers: {len(self.speaker_ids)}")
        print(f"  Total samples: {len(self.file_index)}")
    
    def build_file_index(self):
        """
        Build index of all processed mel-spectrogram files
        """
        self.file_index = []
        
        for speaker_id in self.speaker_ids:
            speaker_dir = os.path.join(self.processed_dir, speaker_id)
            
            if not os.path.exists(speaker_dir):
                continue
            
            mel_files = list(Path(speaker_dir).glob('*.npy'))
            
            for mel_file in mel_files:
                self.file_index.append({
                    'speaker_id': speaker_id,
                    'mel_path': str(mel_file)
                })
        
        # Shuffle for training
        if self.mode == 'train':
            random.shuffle(self.file_index)
    
    def __len__(self):
        return len(self.file_index)
    
    def __getitem__(self, idx):
        """
        Return a training sample
        
        Strategy: 
        - Load mel from source speaker A
        - Randomly select target speaker B
        - Load reference mel from target speaker B
        """
        # Get source sample
        source_info = self.file_index[idx]
        source_speaker = source_info['speaker_id']
        source_mel_path = source_info['mel_path']
        
        # Load source mel
        source_mel = np.load(source_mel_path)
        
        # Randomly select target speaker (different from source)
        target_speaker = random.choice(
            [spk for spk in self.speaker_ids if spk != source_speaker]
        )
        
        # Randomly select target mel from target speaker
        target_mel_files = [
            f for f in self.file_index 
            if f['speaker_id'] == target_speaker
        ]
        
        if len(target_mel_files) == 0:
            # Fallback: use source speaker
            target_speaker = source_speaker
            target_mel_path = source_mel_path
        else:
            target_info = random.choice(target_mel_files)
            target_mel_path = target_info['mel_path']
        
        # Load target mel
        target_mel = np.load(target_mel_path)
        
        # Process mels (crop/pad to same length)
        source_mel, target_mel = self.process_mels(source_mel, target_mel)
        
        # Get speaker embeddings
        source_embedding = self.speaker_embeddings[source_speaker]
        target_embedding = self.speaker_embeddings[target_speaker]
        
        # Convert to tensors
        source_mel = torch.FloatTensor(source_mel)
        target_mel = torch.FloatTensor(target_mel)
        source_embedding = torch.FloatTensor(source_embedding)
        target_embedding = torch.FloatTensor(target_embedding)
        
        return {
            'source_mel': source_mel,           # (n_mels, time)
            'target_mel': target_mel,           # (n_mels, time)
            'source_speaker': source_speaker,
            'target_speaker': target_speaker,
            'source_embedding': source_embedding,  # (style_dim,)
            'target_embedding': target_embedding   # (style_dim,)
        }
    
    def process_mels(self, mel1, mel2):
        """
        Process mel-spectrograms to same length
        Crop or pad as needed
        """
        # Get shapes
        _, time1 = mel1.shape
        _, time2 = mel2.shape
        
        # Determine target length
        target_length = min(min(time1, time2), self.max_length)
        target_length = max(target_length, self.min_length)
        
        # Random crop/pad
        mel1 = self.crop_or_pad(mel1, target_length)
        mel2 = self.crop_or_pad(mel2, target_length)
        
        return mel1, mel2
    
    def crop_or_pad(self, mel, target_length):
        """
        Crop or pad mel-spectrogram to target length
        """
        _, time = mel.shape
        
        if time > target_length:
            # Random crop
            start = random.randint(0, time - target_length)
            mel = mel[:, start:start+target_length]
        elif time < target_length:
            # Pad with zeros
            pad_amount = target_length - time
            mel = np.pad(mel, ((0, 0), (0, pad_amount)), mode='constant')
        
        return mel

def create_dataloaders(processed_dir='data/processed',
                      speaker_files_path='data/speaker_files.json',
                      speaker_embeddings_path='data/speaker_embeddings/speaker_embeddings.npz',
                      batch_size=16,
                      num_workers=4):
    """
    Create train and validation dataloaders
    """
    # Create datasets
    train_dataset = VoiceConversionDataset(
        processed_dir=processed_dir,
        speaker_files_path=speaker_files_path,
        speaker_embeddings_path=speaker_embeddings_path,
        mode='train'
    )
    
    val_dataset = VoiceConversionDataset(
        processed_dir=processed_dir,
        speaker_files_path=speaker_files_path,
        speaker_embeddings_path=speaker_embeddings_path,
        mode='val'
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader

# Test the dataset
if __name__ == "__main__":
    # Create dataset
    dataset = VoiceConversionDataset()
    
    # Get a sample
    sample = dataset[0]
    
    print("Sample keys:", sample.keys())
    print(f"Source mel shape: {sample['source_mel'].shape}")
    print(f"Target mel shape: {sample['target_mel'].shape}")
    print(f"Source embedding shape: {sample['source_embedding'].shape}")
    print(f"Target embedding shape: {sample['target_embedding'].shape}")
    print(f"Source speaker: {sample['source_speaker']}")
    print(f"Target speaker: {sample['target_speaker']}")
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(batch_size=4)
    
    # Get a batch
    batch = next(iter(train_loader))
    print(f"\nBatch source mel shape: {batch['source_mel'].shape}")
    print(f"Batch target mel shape: {batch['target_mel'].shape}")