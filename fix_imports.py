#!/usr/bin/env python3
"""
Fix import issues in the voice conversion project
Run this script once after setting up the project
"""

import os
import sys
from pathlib import Path

def create_init_files():
    """Create __init__.py files in all directories"""
    directories = [
        'models',
        'utils',
        'preprocessing',
        'training',
        'inference',
        'evaluation',
        'demo'
    ]
    
    print("Creating __init__.py files...")
    for directory in directories:
        if os.path.exists(directory):
            init_file = os.path.join(directory, '__init__.py')
            if not os.path.exists(init_file):
                with open(init_file, 'w') as f:
                    f.write(f'"""{directory} module"""\n')
                print(f"  ✓ Created {init_file}")
            else:
                print(f"  - {init_file} already exists")

def fix_training_imports():
    """Fix imports in training/train.py"""
    train_file = 'training/train.py'
    
    if not os.path.exists(train_file):
        print(f"⚠️  {train_file} not found")
        return
    
    print(f"\nFixing imports in {train_file}...")
    
    with open(train_file, 'r') as f:
        content = f.read()
    
    # Fix the imports section
    old_imports = """# Import models
import sys
sys.path.append('..')
from models.content_encoder import ContentEncoder
from models.style_encoder import StyleEncoder
from models.generator import Generator
from models.discriminator import Discriminator
from utils.losses import VoiceConversionLoss
from utils.dataset import create_dataloaders
from utils.audio_processing import AudioProcessor"""
    
    new_imports = """# Import models
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models.content_encoder import ContentEncoder
from models.style_encoder import StyleEncoder
from models.generator import Generator
from models.discriminator import Discriminator
from utils.losses import VoiceConversionLoss
from utils.dataset import create_dataloaders
from utils.audio_processing import AudioProcessor"""
    
    if old_imports in content:
        content = content.replace(old_imports, new_imports)
        with open(train_file, 'w') as f:
            f.write(content)
        print(f"  ✓ Fixed imports in {train_file}")
    else:
        print(f"  - Imports already fixed or different format")

def fix_inference_imports():
    """Fix imports in inference/convert_voice.py"""
    inference_file = 'inference/convert_voice.py'
    
    if not os.path.exists(inference_file):
        print(f"⚠️  {inference_file} not found")
        return
    
    print(f"\nFixing imports in {inference_file}...")
    
    with open(inference_file, 'r') as f:
        content = f.read()
    
    old_imports = """import sys
sys.path.append('..')
from models.content_encoder import ContentEncoder
from models.style_encoder import StyleEncoder
from models.generator import Generator
from utils.audio_processing import AudioProcessor"""
    
    new_imports = """import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models.content_encoder import ContentEncoder
from models.style_encoder import StyleEncoder
from models.generator import Generator
from utils.audio_processing import AudioProcessor"""
    
    if old_imports in content:
        content = content.replace(old_imports, new_imports)
        with open(inference_file, 'w') as f:
            f.write(content)
        print(f"  ✓ Fixed imports in {inference_file}")
    else:
        print(f"  - Imports already fixed or different format")

def fix_streamlit_imports():
    """Fix imports in demo/streamlit_app.py"""
    demo_file = 'demo/streamlit_app.py'
    
    if not os.path.exists(demo_file):
        print(f"⚠️  {demo_file} not found")
        return
    
    print(f"\nFixing imports in {demo_file}...")
    
    with open(demo_file, 'r') as f:
        content = f.read()
    
    old_imports = """# Add parent directory to path
sys.path.append('..')
from inference.convert_voice import VoiceConverter"""
    
    new_imports = """# Add parent directory to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from inference.convert_voice import VoiceConverter"""
    
    if old_imports in content:
        content = content.replace(old_imports, new_imports)
        with open(demo_file, 'w') as f:
            f.write(content)
        print(f"  ✓ Fixed imports in {demo_file}")
    else:
        print(f"  - Imports already fixed or different format")

def create_run_script():
    """Create a proper run script with PYTHONPATH"""
    
    # Create run_train.sh
    run_train = """#!/bin/bash
# Run training with proper PYTHONPATH

export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python training/train.py "$@"
"""
    
    with open('run_train.sh', 'w') as f:
        f.write(run_train)
    os.chmod('run_train.sh', 0o755)
    print("\n✓ Created run_train.sh")
    
    # Create run_inference.sh
    run_inference = """#!/bin/bash
# Run inference with proper PYTHONPATH

export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python inference/convert_voice.py "$@"
"""
    
    with open('run_inference.sh', 'w') as f:
        f.write(run_inference)
    os.chmod('run_inference.sh', 0o755)
    print("✓ Created run_inference.sh")
    
    # Create run_demo.sh
    run_demo = """#!/bin/bash
# Run demo with proper PYTHONPATH

export PYTHONPATH="${PYTHONPATH}:$(pwd)"
streamlit run demo/streamlit_app.py
"""
    
    with open('run_demo.sh', 'w') as f:
        f.write(run_demo)
    os.chmod('run_demo.sh', 0o755)
    print("✓ Created run_demo.sh")

def create_windows_scripts():
    """Create Windows batch scripts"""
    
    # run_train.bat
    with open('run_train.bat', 'w') as f:
        f.write('@echo off\n')
        f.write('set PYTHONPATH=%PYTHONPATH%;%CD%\n')
        f.write('python training\\train.py %*\n')
    print("✓ Created run_train.bat")
    
    # run_inference.bat
    with open('run_inference.bat', 'w') as f:
        f.write('@echo off\n')
        f.write('set PYTHONPATH=%PYTHONPATH%;%CD%\n')
        f.write('python inference\\convert_voice.py %*\n')
    print("✓ Created run_inference.bat")
    
    # run_demo.bat
    with open('run_demo.bat', 'w') as f:
        f.write('@echo off\n')
        f.write('set PYTHONPATH=%PYTHONPATH%;%CD%\n')
        f.write('streamlit run demo\\streamlit_app.py\n')
    print("✓ Created run_demo.bat")

def main():
    print("="*60)
    print("Voice Conversion - Import Fix Script")
    print("="*60)
    
    # Check if we're in the project root
    if not os.path.exists('models') or not os.path.exists('training'):
        print("\n❌ Error: Please run this script from the project root directory")
        print("   (The directory containing 'models/', 'training/', etc.)")
        sys.exit(1)
    
    print("\nFixing import issues...")
    
    # Step 1: Create __init__.py files
    create_init_files()
    
    # Step 2: Fix imports in key files
    fix_training_imports()
    fix_inference_imports()
    fix_streamlit_imports()
    
    # Step 3: Create run scripts
    create_run_script()
    create_windows_scripts()
    
    print("\n" + "="*60)
    print("✅ Import fixes complete!")
    print("="*60)
    
    print("\nYou can now run:")
    print("  Linux/Mac:")
    print("    ./run_train.sh           # Train model")
    print("    ./run_inference.sh ...   # Convert voice")
    print("    ./run_demo.sh            # Launch demo")
    print("\n  Windows:")
    print("    run_train.bat            # Train model")
    print("    run_inference.bat ...    # Convert voice")
    print("    run_demo.bat             # Launch demo")
    print("\n  Or set PYTHONPATH manually:")
    print("    Linux/Mac: export PYTHONPATH=$PYTHONPATH:$(pwd)")
    print("    Windows:   set PYTHONPATH=%PYTHONPATH%;%CD%")
    print("    Then:      python training/train.py")
    print("\n" + "="*60)

if __name__ == "__main__":
    main()