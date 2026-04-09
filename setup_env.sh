#!/bin/bash
# ============================================================
# setup_env.sh
# Creates a Python virtual environment and installs all
# packages required for the Fraud Detection project.
# Usage: bash setup_env.sh
# ============================================================

set -e  # Exit immediately if any command fails

# ── 1. Check Python is available ─────────────────────────────
echo "Checking Python version..."
python3 --version || { echo "Python3 not found. Please install Python 3.9+"; exit 1; }

# ── 2. Create virtual environment ────────────────────────────
ENV_NAME="fraud_detection_env"

if [ -d "$ENV_NAME" ]; then
    echo "Environment '$ENV_NAME' already exists. Skipping creation."
else
    echo "Creating virtual environment: $ENV_NAME"
    python3 -m venv $ENV_NAME
fi

# ── 3. Activate environment ───────────────────────────────────
echo "Activating environment..."
source $ENV_NAME/bin/activate   # Linux / macOS
# For Windows (cmd):   call fraud_detection_env\Scripts\activate.bat
# For Windows (PS):    fraud_detection_env\Scripts\Activate.ps1

# ── 4. Upgrade pip ────────────────────────────────────────────
echo "Upgrading pip..."
pip install --upgrade pip

# ── 5. Install from requirements.txt ─────────────────────────
echo "Installing packages from requirements.txt..."
pip install -r requirements.txt

# ── 6. Confirm installations ──────────────────────────────────
echo ""
echo "Installed packages:"
pip list

echo ""
echo "Setup complete. To activate the environment later, run:"
echo "  source $ENV_NAME/bin/activate          (Linux/macOS)"
echo "  $ENV_NAME\Scripts\activate.bat         (Windows cmd)"
echo "  $ENV_NAME\Scripts\Activate.ps1         (Windows PowerShell)"