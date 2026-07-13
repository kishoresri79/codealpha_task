#!/bin/bash
# Project Setup Verification Script
# Run this to verify your project is set up correctly

echo "=========================================="
echo "Emotion Recognition from Speech"
echo "Setup Verification Script"
echo "=========================================="
echo ""

# Check Python version
echo "✓ Checking Python version..."
python_version=$(python --version 2>&1)
echo "  $python_version"

# Check if pip is available
echo ""
echo "✓ Checking pip..."
if command -v pip &> /dev/null; then
    echo "  pip found"
else
    echo "  ✗ pip not found"
    exit 1
fi

# Check if virtual environment (optional but recommended)
echo ""
echo "✓ Checking virtual environment..."
if [[ "$VIRTUAL_ENV" != "" ]]; then
    echo "  Virtual environment active: $VIRTUAL_ENV"
else
    echo "  ⚠ Not in virtual environment (recommended: python -m venv venv)"
fi

# Check required files
echo ""
echo "✓ Checking project structure..."
files_to_check=(
    "requirements.txt"
    "run_pipeline.py"
    "README.md"
    "src/__init__.py"
    "config/cnn_config.json"
    "examples/process_dataset.py"
)

for file in "${files_to_check[@]}"; do
    if [ -f "$file" ]; then
        echo "  ✓ $file"
    else
        echo "  ✗ Missing: $file"
    fi
done

# Check directories
echo ""
echo "✓ Checking directories..."
dirs_to_check=(
    "src/preprocessing"
    "src/features"
    "src/models"
    "src/training"
    "src/evaluation"
    "src/utils"
    "data/raw"
    "data/processed"
    "config"
    "results"
    "checkpoints"
)

for dir in "${dirs_to_check[@]}"; do
    if [ -d "$dir" ]; then
        echo "  ✓ $dir"
    else
        echo "  ✗ Missing: $dir"
    fi
done

# Check Python imports
echo ""
echo "✓ Checking Python imports..."

python << EOF
try:
    import numpy
    print("  ✓ numpy")
except:
    print("  ✗ numpy not installed")

try:
    import librosa
    print("  ✓ librosa")
except:
    print("  ✗ librosa not installed")

try:
    import tensorflow
    print("  ✓ tensorflow")
except:
    print("  ✗ tensorflow not installed")

try:
    import sklearn
    print("  ✓ scikit-learn")
except:
    print("  ✗ scikit-learn not installed")

try:
    import matplotlib
    print("  ✓ matplotlib")
except:
    print("  ✗ matplotlib not installed")
EOF

echo ""
echo "=========================================="
echo "Verification Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. If all checks passed, you can run: python run_pipeline.py"
echo "2. For more information, see README.md or QUICKSTART.md"
echo ""
