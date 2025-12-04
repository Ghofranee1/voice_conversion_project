# setup.py

from setuptools import setup, find_packages

setup(
    name="voice_conversion",
    version="1.0.0",
    description="Voice Conversion System using GANs",
    authors="Aya Bouagga & Ghofrane Lakhal",
    packages=find_packages(),
    python_requires='>=3.8',
    install_requires=[
        'torch>=2.0.0',
        'torchaudio>=2.0.0',
        'librosa>=0.10.0',
        'soundfile>=0.12.0',
        'scipy>=1.10.0',
        'numpy>=1.24.0',
        'pandas>=2.0.0',
        'tqdm>=4.65.0',
        'matplotlib>=3.7.0',
        'seaborn>=0.12.0',
        'tensorboard>=2.12.0',
        'streamlit>=1.28.0',
        'pyyaml>=6.0',
    ],
)