# preprocessing/diagnose_and_fix_vctk.py

import os
import zipfile
import shutil
from pathlib import Path
import urllib.request
from tqdm import tqdm

class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_url(url, output_path):
    """Download file with progress bar"""
    with DownloadProgressBar(unit='B', unit_scale=True,
                             miniters=1, desc=url.split('/')[-1]) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)

def diagnose_vctk(data_dir='data/raw/VCTK'):
    """Check VCTK directory structure"""
    print("=" * 60)
    print("VCTK DATASET DIAGNOSTIC")
    print("=" * 60)
    
    # Check if directory exists
    if not os.path.exists(data_dir):
        print(f"❌ Directory does not exist: {data_dir}")
        return False
    
    print(f"✓ Directory exists: {data_dir}")
    
    # List directory contents
    print(f"\nContents of {data_dir}:")
    try:
        contents = os.listdir(data_dir)
        for item in contents[:20]:  # Show first 20
            item_path = os.path.join(data_dir, item)
            if os.path.isdir(item_path):
                print(f"  📁 {item}/")
            else:
                print(f"  📄 {item}")
        if len(contents) > 20:
            print(f"  ... and {len(contents) - 20} more items")
    except Exception as e:
        print(f"❌ Error listing directory: {e}")
        return False
    
    # Look for wav files
    print(f"\nSearching for .wav files...")
    wav_files = list(Path(data_dir).rglob('*.wav'))
    print(f"Found {len(wav_files)} .wav files")
    
    if len(wav_files) > 0:
        print("✓ Some wav files found!")
        print("First few files:")
        for f in wav_files[:5]:
            print(f"  {f}")
        return True
    else:
        print("❌ No .wav files found!")
        
        # Look for extracted VCTK folder
        print(f"\nLooking for VCTK-Corpus folder...")
        vctk_corpus = os.path.join(data_dir, 'VCTK-Corpus-0.92')
        if os.path.exists(vctk_corpus):
            print(f"Found: {vctk_corpus}")
            print("Contents:")
            contents = os.listdir(vctk_corpus)
            for item in contents:
                print(f"  {item}")
            
            # Check for wav directory
            wav_dir = os.path.join(vctk_corpus, 'wav48_silence_trimmed')
            if os.path.exists(wav_dir):
                print(f"\n✓ Found wav directory: {wav_dir}")
                speakers = os.listdir(wav_dir)
                print(f"  Speakers found: {len(speakers)}")
                return False  # Need to fix structure
        else:
            print(f"❌ VCTK-Corpus folder not found at {vctk_corpus}")
        
        return False

def fix_vctk_structure(data_dir='data/raw/VCTK'):
    """Fix VCTK directory structure"""
    print("\n" + "=" * 60)
    print("FIXING VCTK STRUCTURE")
    print("=" * 60)
    
    # Look for nested VCTK-Corpus folder
    vctk_corpus = os.path.join(data_dir, 'VCTK-Corpus-0.92')
    
    if os.path.exists(vctk_corpus):
        print(f"Found nested VCTK-Corpus folder at: {vctk_corpus}")
        
        # Find wav directory
        wav_dir = os.path.join(vctk_corpus, 'wav48_silence_trimmed')
        
        if os.path.exists(wav_dir):
            print(f"Found wav directory: {wav_dir}")
            print("Moving wav files to root VCTK directory...")
            
            # Move all speaker directories to root
            speakers = os.listdir(wav_dir)
            print(f"Moving {len(speakers)} speaker directories...")
            
            for speaker in tqdm(speakers):
                src = os.path.join(wav_dir, speaker)
                dst = os.path.join(data_dir, speaker)
                
                # Skip if already exists
                if os.path.exists(dst):
                    print(f"  Warning: {speaker} already exists, skipping")
                    continue
                
                # Move directory
                try:
                    shutil.move(src, dst)
                except Exception as e:
                    print(f"  Error moving {speaker}: {e}")
            
            print("✓ Files moved successfully!")
            
            # Clean up nested folder
            print(f"Cleaning up nested folder...")
            try:
                shutil.rmtree(vctk_corpus)
                print("✓ Cleaned up nested folder")
            except Exception as e:
                print(f"Warning: Could not remove nested folder: {e}")
            
            return True
        else:
            print(f"❌ wav directory not found at: {wav_dir}")
            print("Looking for alternative wav directory...")
            
            # Try to find any wav directory
            for root, dirs, files in os.walk(vctk_corpus):
                if any(f.endswith('.wav') for f in files):
                    print(f"Found wav files in: {root}")
                    # Move this directory content
                    for f in files:
                        if f.endswith('.wav'):
                            src = os.path.join(root, f)
                            dst = os.path.join(data_dir, f)
                            shutil.copy2(src, dst)
                    return True
            
            print("❌ Could not find wav files")
            return False
    else:
        print(f"❌ VCTK-Corpus folder not found")
        return False

def clean_and_redownload(data_dir='data/raw/VCTK'):
    """Clean and re-download VCTK dataset"""
    print("\n" + "=" * 60)
    print("RE-DOWNLOADING VCTK DATASET")
    print("=" * 60)
    
    # Remove old directory
    if os.path.exists(data_dir):
        print(f"Removing old directory: {data_dir}")
        try:
            shutil.rmtree(data_dir)
            print("✓ Removed old directory")
        except Exception as e:
            print(f"❌ Error removing directory: {e}")
            return False
    
    # Create new directory
    os.makedirs(data_dir, exist_ok=True)
    print(f"✓ Created new directory: {data_dir}")
    
    # Download VCTK
    url = "https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip"
    zip_path = os.path.join(data_dir, "VCTK-Corpus-0.92.zip")
    
    print(f"\nDownloading VCTK from {url}...")
    print("(This may take 15-30 minutes on a typical internet connection)")
    
    try:
        download_url(url, zip_path)
        print(f"✓ Downloaded to {zip_path}")
    except Exception as e:
        print(f"❌ Download failed: {e}")
        return False
    
    # Extract
    print(f"\nExtracting {zip_path}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        print("✓ Extraction complete!")
    except Exception as e:
        print(f"❌ Extraction failed: {e}")
        return False
    
    # Fix structure
    if not fix_vctk_structure(data_dir):
        print("⚠ Could not automatically fix structure, trying manual fix...")
        return fix_vctk_structure(data_dir)
    
    # Verify
    wav_files = list(Path(data_dir).rglob('*.wav'))
    print(f"\n✓ Found {len(wav_files)} wav files after fix")
    
    if len(wav_files) > 0:
        print("✓ VCTK dataset is ready!")
        return True
    else:
        print("❌ Still no wav files found")
        return False

def main():
    data_dir = 'data/raw/VCTK'
    
    print("\n🔍 Starting VCTK diagnostic and fix process...\n")
    
    # Step 1: Diagnose
    is_ok = diagnose_vctk(data_dir)
    
    if is_ok:
        print("\n✓ VCTK dataset looks good!")
        return
    
    # Step 2: Try to fix structure
    print("\n📋 Attempting to fix directory structure...")
    if fix_vctk_structure(data_dir):
        wav_files = list(Path(data_dir).rglob('*.wav'))
        if len(wav_files) > 0:
            print(f"\n✓ Fixed! Found {len(wav_files)} wav files")
            return
    
    # Step 3: Re-download if fix didn't work
    print("\n⚠ Structure fix unsuccessful, need to re-download...")
    response = input("Re-download VCTK dataset? (y/n): ").lower()
    
    if response == 'y':
        if clean_and_redownload(data_dir):
            print("\n✅ VCTK dataset successfully downloaded and prepared!")
        else:
            print("\n❌ Failed to download and prepare VCTK dataset")
    else:
        print("Skipped re-download")

if __name__ == "__main__":
    main()