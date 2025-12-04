from pathlib import Path
import os

data_dir = 'data/raw/VCTK'

# Count audio files (wav + flac)
audio_files = list(Path(data_dir).rglob('*.wav')) + \
              list(Path(data_dir).rglob('*.flac'))
print(f"✓ Found {len(audio_files)} audio files")

# Count speakers
speakers = [d for d in os.listdir(data_dir)
            if os.path.isdir(os.path.join(data_dir, d))]
print(f"✓ Found {len(speakers)} speakers")

print("\nSample speakers:")
for speaker in sorted(speakers)[:5]:
    speaker_dir = os.path.join(data_dir, speaker)
    files = list(Path(speaker_dir).glob('*.wav')) + \
            list(Path(speaker_dir).glob('*.flac'))
    print(f"  {speaker}: {len(files)} files")

if len(audio_files) > 100:
    print("\n✅ VCTK is ready!")
else:
    print("\n❌ Something's wrong, not enough files")
