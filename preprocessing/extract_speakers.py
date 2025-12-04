# preprocessing/extract_speakers.py

import os
import json
from collections import defaultdict
from pathlib import Path
import pandas as pd

def extract_speaker_id_vctk(file_path):
    """
    VCTK format: .../p225/p225_001.wav
    Speaker ID: p225
    """
    parts = Path(file_path).parts
    for part in parts:
        if part.startswith('p') and part[1:].isdigit():
            return part
    return None

def extract_speaker_id_libritts(file_path):
    """
    LibriTTS format: .../speaker_id/chapter_id/speaker_id_chapter_id_utterance_id.wav
    Example: .../1001/123456/1001_123456_000001_000000.wav
    Speaker ID: 1001
    """
    parts = Path(file_path).parts
    filename = Path(file_path).stem
    
    # Extract speaker ID from filename
    speaker_id = filename.split('_')[0]
    return speaker_id

def organize_speakers(wav_list_file, dataset_type='vctk', output_dir='data'):
    """
    Organize files by speaker
    Returns: {speaker_id: [list of file paths]}
    """
    print(f"\nSTEP 2: Extracting Speaker IDs from {dataset_type.upper()}")
    print("=" * 50)
    
    # Read wav file list
    with open(wav_list_file, 'r') as f:
        wav_files = [line.strip() for line in f.readlines()]
    
    # Extract function based on dataset
    if dataset_type.lower() == 'vctk':
        extract_func = extract_speaker_id_vctk
    elif dataset_type.lower() == 'libritts':
        extract_func = extract_speaker_id_libritts
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    # Organize by speaker
    speaker_files = defaultdict(list)
    
    for wav_file in wav_files:
        speaker_id = extract_func(wav_file)
        if speaker_id:
            speaker_files[speaker_id].append(wav_file)
    
    # Convert to regular dict
    speaker_files = dict(speaker_files)
    
    # Statistics
    print(f"\nTotal speakers: {len(speaker_files)}")
    print(f"Total files: {sum(len(files) for files in speaker_files.values())}")
    
    # Show distribution
    file_counts = [len(files) for files in speaker_files.values()]
    print(f"\nFiles per speaker:")
    print(f"  Min: {min(file_counts)}")
    print(f"  Max: {max(file_counts)}")
    print(f"  Average: {sum(file_counts) / len(file_counts):.1f}")
    
    # Save speaker mapping
    output_path = os.path.join(output_dir, 'speaker_files.json')
    with open(output_path, 'w') as f:
        json.dump(speaker_files, f, indent=2)
    print(f"\nSaved speaker mapping to {output_path}")
    
    # Create speaker metadata
    speaker_metadata = []
    for speaker_id, files in speaker_files.items():
        speaker_metadata.append({
            'speaker_id': speaker_id,
            'num_files': len(files),
            'sample_file': files[0]
        })
    
    df = pd.DataFrame(speaker_metadata)
    df = df.sort_values('num_files', ascending=False)
    
    metadata_path = os.path.join(output_dir, 'speaker_metadata.csv')
    df.to_csv(metadata_path, index=False)
    print(f"Saved speaker metadata to {metadata_path}")
    
    # Display top speakers
    print("\nTop 10 speakers by number of files:")
    print(df.head(10).to_string(index=False))
    
    return speaker_files

def create_speaker_pairs(speaker_files, num_pairs=10, output_dir='data'):
    """
    Create source-target speaker pairs for training/testing
    Format: [(source_speaker_id, target_speaker_id), ...]
    """
    print("\nCreating speaker pairs for A→B conversion...")
    
    speaker_ids = list(speaker_files.keys())
    
    # Ensure speakers have enough data
    valid_speakers = [
        spk for spk in speaker_ids 
        if len(speaker_files[spk]) >= 10  # At least 10 utterances
    ]
    
    print(f"Valid speakers (>=10 utterances): {len(valid_speakers)}")
    
    # Create random pairs
    import random
    random.seed(42)
    
    pairs = []
    for i in range(num_pairs):
        source, target = random.sample(valid_speakers, 2)
        pairs.append((source, target))
    
    # Save pairs
    pairs_path = os.path.join(output_dir, 'speaker_pairs.json')
    with open(pairs_path, 'w') as f:
        json.dump(pairs, f, indent=2)
    
    print(f"Created {len(pairs)} speaker pairs")
    print(f"Saved to {pairs_path}")
    print("\nExample pairs:")
    for i, (src, tgt) in enumerate(pairs[:5], 1):
        print(f"  {i}. {src} → {tgt}")
    
    return pairs

if __name__ == "__main__":
    # Extract speakers from VCTK
    wav_list = 'data/wav_file_list.txt'
    speaker_files = organize_speakers(wav_list, dataset_type='vctk')
    
    # Create speaker pairs for conversion
    pairs = create_speaker_pairs(speaker_files, num_pairs=20)
    
    print("\n" + "=" * 50)
    print("Speaker extraction complete!")
    print("=" * 50)