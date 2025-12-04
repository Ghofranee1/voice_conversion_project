#!/usr/bin/env python3
"""
Project Initialization Script
Run this FIRST after downloading/cloning the project
"""

import os
import sys

def create_directory_structure():
    """Create all necessary directories"""
    directories = [
        'data/raw',
        'data/processed', 
        'data/speaker_embeddings',
        'models',
        'utils',
        'preprocessing',
        'training',
        'inference',
        'evaluation',
        'demo',
        'checkpoints',
        'logs',
        'results',
        'samples'
    ]
    
    print("Creating directory structure...")
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"  ✓ {directory}")

def create_init_files():
    """Create __init__.py in all package directories"""
    packages = [
        'models',
        'utils', 
        'preprocessing',
        'training',
        'inference',
        'evaluation',
        'demo'
    ]
    
    print("\nCreating __init__.py files...")
    for package in packages:
        init_file = os.path.join(package, '__init__.py')
        with open(init_file, 'w') as f:
            f.write(f'"""{package} module for voice conversion"""\n')
        print(f"  ✓ {init_file}")

def create_run_scripts():
    """Create convenient run scripts"""
    
    print("\nCreating run scripts...")
    
    # run_train.py
    run_train = '''#!/usr/bin/env python3
import sys
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

from training.train import main
if __name__ == "__main__":
    main()
'''
    with open('run_train.py', 'w') as f:
        f.write(run_train)
    os.chmod('run_train.py', 0o755)
    print("  ✓ run_train.py")
    
    # run_inference.py
    run_inference = '''#!/usr/bin/env python3
import sys
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

from inference.convert_voice import main
if __name__ == "__main__":
    main()
'''
    with open('run_inference.py', 'w') as f:
        f.write(run_inference)
    os.chmod('run_inference.py', 0o755)
    print("  ✓ run_inference.py")

def update_training_script():
    """Update training script with proper imports"""
    train_file = 'training/train.py'
    
    if not os.path.exists(train_file):
        print(f"\n⚠️  {train_file} not found - will be created when you add files")
        return
    
    print(f"\nUpdating {train_file}...")
    
    with open(train_file, 'r') as f:
        content = f.read()
    
    # Add proper path setup at the beginning
    import_fix = """import os
import sys

# Setup paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

"""
    
    # Check if already has import fix
    if 'PROJECT_ROOT' not in content:
        # Find where to insert (after shebang/docstring, before imports)
        lines = content.split('\n')
        insert_idx = 0
        
        # Skip shebang and docstrings
        for i, line in enumerate(lines):
            if line.startswith('#!') or line.startswith('"""') or line.startswith("'''"):
                continue
            if line.strip() and not line.startswith('#'):
                insert_idx = i
                break
        
        lines.insert(insert_idx, import_fix)
        content = '\n'.join(lines)
        
        with open(train_file, 'w') as f:
            f.write(content)
        print(f"  ✓ Updated {train_file}")
    else:
        print(f"  - {train_file} already configured")

def create_env_file():
    """Create .env file for environment variables"""
    env_content = """# Voice Conversion Environment Variables

# Paths
PROJECT_ROOT=.
DATA_DIR=./data
CHECKPOINT_DIR=./checkpoints
LOG_DIR=./logs
RESULTS_DIR=./results

# Training
CUDA_VISIBLE_DEVICES=0
PYTHONUNBUFFERED=1
"""
    
    print("\nCreating .env file...")
    with open('.env', 'w') as f:
        f.write(env_content)
    print("  ✓ .env")

def create_gitignore():
    """Create .gitignore file"""
    gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
*.egg-info/
dist/
build/

# Data
data/raw/
data/processed/
*.wav
*.mp3
*.flac

# Models
checkpoints/*.pt
checkpoints/*.pth
*.ckpt

# Logs
logs/
*.log
events.out.tfevents.*

# Results
results/
samples/

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db

# Jupyter
.ipynb_checkpoints/

# Environment
.env
"""
    
    print("\nCreating .gitignore...")
    with open('.gitignore', 'w') as f:
        f.write(gitignore_content)
    print("  ✓ .gitignore")

def create_readme():
    """Create a simple README if it doesn't exist"""
    if os.path.exists('README.md'):
        print("\n  - README.md already exists")
        return
    
    readme_content = """# Voice Conversion System

Deep Learning project for voice conversion (A→B).

## Quick Start

1. Initialize project:
```bash
python init_project.py
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run preprocessing:
```bash
python preprocessing/download_data.py
python preprocessing/extract_speakers.py
python preprocessing/compute_embeddings.py
```

4. Train model:
```bash
python run_train.py
```

5. Convert voice:
```bash
python run_inference.py --checkpoint checkpoints/checkpoint_final.pt --source input.wav --target target.wav --output output.wav
```

6. Launch demo:
```bash
streamlit run demo/streamlit_app.py
```

## Project Structure

```
├── models/           # Neural network architectures
├── training/         # Training scripts
├── inference/        # Conversion scripts
├── utils/           # Utilities
├── preprocessing/   # Data preparation
└── demo/            # Web interface
```

## Authors

Aya Bouagga & Ghofrane Lakhal  
ENSIT - M2ISI 2025-2026
"""
    
    print("\nCreating README.md...")
    with open('README.md', 'w') as f:
        f.write(readme_content)
    print("  ✓ README.md")

def main():
    print("="*70)
    print("  Voice Conversion Project - Initialization")
    print("="*70)
    print()
    
    # Check if we're in a directory with expected structure
    expected_dirs = ['models', 'training', 'utils']
    missing = [d for d in expected_dirs if not os.path.exists(d)]
    
    if missing:
        print("⚠️  Some expected directories are missing.")
        print("   This script will create them.")
        print()
    
    # Run initialization steps
    create_directory_structure()
    create_init_files()
    create_run_scripts()
    create_env_file()
    create_gitignore()
    create_readme()
    
    print("\n" + "="*70)
    print("✅ Project initialization complete!")
    print("="*70)
    print()
    print("Next steps:")
    print("  1. Install dependencies:")
    print("     pip install -r requirements.txt")
    print()
    print("  2. Run preprocessing:")
    print("     python preprocessing/download_data.py")
    print("     python preprocessing/extract_speakers.py")
    print("     python preprocessing/compute_embeddings.py")
    print()
    print("  3. Train model:")
    print("     python run_train.py")
    print()
    print("  4. Or use helper script:")
    print("     python run_all.py")
    print()
    print("="*70)

if __name__ == "__main__":
    main()