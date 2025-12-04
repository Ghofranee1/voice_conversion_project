# preprocessing/download_data.py (SMART VERSION)

import os
from pathlib import Path
from tqdm import tqdm
import random

def check_vctk_exists(data_dir='data/raw/VCTK'):
    """
    Check if VCTK is already manually installed
    Returns number of wav files found
    """
    if not os.path.exists(data_dir):
        return 0
    
    wav_files = list(Path(data_dir).rglob('*.wav')) + \
              list(Path(data_dir).rglob('*.flac'))
    return len(wav_files)

def skip_download_if_exists():
    """
    Check if VCTK already exists and skip download if it does
    """
    wav_count = check_vctk_exists('data/raw/VCTK')
    if wav_count > 100:
        print("=" * 60)
        print("✅ VCTK ALREADY EXISTS - SKIPPING DOWNLOAD")
        print("=" * 60)
        print(f"Found {wav_count} wav files in data/raw/VCTK/")
        print("\nYou can proceed with the pipeline!")
        return True
    
    return False

def list_wav_files(root_dir, output_file='data/wav_file_list.txt'):
    """
    Recursively find all .wav files and save to text file
    """
    print(f"Scanning for WAV files in {root_dir}...")
    
    if not os.path.exists(root_dir):
        print(f"❌ Directory not found: {root_dir}")
        print(f"Please manually download and extract VCTK to: {root_dir}")
        print(f"Download from: https://datashare.ed.ac.uk/handle/10283/3443")
        return []
    
    wav_files = []
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith('.wav') or file.endswith('.flac'):
                full_path = os.path.join(root, file)
                wav_files.append(full_path)
    
    if len(wav_files) == 0:
        print(f"❌ No audio files found in {root_dir}")
        print(f"Directory structure should be:")
        print(f"  {root_dir}/")
        print(f"  ├── p225/")
        print(f"  │   ├── p225_001.wav")
        print(f"  │   └── ...")
        print(f"  ├── p226/")
        print(f"  └── ... (more speakers)")
        return []
    
    print(f"✓ Found {len(wav_files)} audio files")
    
    # Save to file
    os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
    with open(output_file, 'w') as f:
        for wav_file in sorted(wav_files):
            f.write(f"{wav_file}\n")
    
    print(f"✓ Saved file list to {output_file}")
    return wav_files

def create_train_test_split(wav_files, train_ratio=0.9, output_dir='data'):
    """
    Split files into train/test sets
    """
    if len(wav_files) == 0:
        print("❌ No files to split!")
        return [], []
    
    random.seed(42)
    random.shuffle(wav_files)
    split_idx = int(len(wav_files) * train_ratio)
    
    train_files = wav_files[:split_idx]
    test_files = wav_files[split_idx:]
    
    # Save splits
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, 'train_files.txt'), 'w') as f:
        for file in train_files:
            f.write(f"{file}\n")
    
    with open(os.path.join(output_dir, 'test_files.txt'), 'w') as f:
        for file in test_files:
            f.write(f"{file}\n")
    
    print(f"✓ Train: {len(train_files)} files")
    print(f"✓ Test: {len(test_files)} files")
    print(f"✓ Saved splits to {output_dir}/")
    
    return train_files, test_files

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("STEP 1: Prepare Audio Files")
    print("=" * 60)
    
    # Check if VCTK already exists
    if skip_download_if_exists():
        print("\nProceeding with data preparation...\n")
    else:
        print("\n❌ VCTK dataset not found at data/raw/VCTK/")
        print("\nPlease download manually:")
        print("1. Go to: https://datashare.ed.ac.uk/handle/10283/3443")
        print("2. Download: VCTK-Corpus-0.92.zip")
        print("3. Extract the ZIP file")
        print("4. Copy speaker folders from wav48_silence_trimmed/")
        print("   to: data/raw/VCTK/")
        print("\nThen run this script again!")
        exit(1)
    
    # List all WAV files
    data_root = 'data/raw/VCTK'
    wav_files = list_wav_files(data_root)
    
    # Create train/test split
    if len(wav_files) > 0:
        train_files, test_files = create_train_test_split(wav_files)
        
        print("\n" + "=" * 60)
        print("✅ Data preparation complete!")
        print("=" * 60)
        print(f"\nYou can now run:")
        print("  python preprocessing/extract_speakers.py")
    else:
        print("\n" + "=" * 60)
        print("❌ Data preparation FAILED")
        print("=" * 60)
        print("Please ensure VCTK files are in data/raw/VCTK/")
        exit(1)