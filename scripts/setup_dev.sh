#!/usr/bin/env bash
set -euo pipefail

# setup_dev.sh: Initializes development environment on Linux (Fedora/Debian/Ubuntu)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
VENV_DIR="${PROJECT_ROOT}/venv"

echo "[INFO] Initializing development environment at: ${PROJECT_ROOT}"

# Check for Python 3
if ! command -v python3 &>/dev/null; then
    echo "[ERROR] python3 is required but not installed." >&2
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo "[INFO] Detected Python version: ${PYTHON_VERSION}"

# Check for v4l2-ctl for camera control testing if on Linux
if command -v v4l2-ctl &>/dev/null; then
    echo "[INFO] v4l2-ctl utility found."
else
    echo "[WARN] v4l2-ctl not found. Install 'v4l-utils' if testing physical V4L2 cameras."
fi

# Create virtual environment if not present
if [ ! -d "${VENV_DIR}" ]; then
    echo "[INFO] Creating virtual environment at ${VENV_DIR}..."
    python3 -m venv "${VENV_DIR}"
else
    echo "[INFO] Virtual environment already exists at ${VENV_DIR}."
fi

# Activate virtual environment
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

# Upgrade pip, setuptools, wheel
echo "[INFO] Upgrading pip, setuptools, and wheel..."
pip install --upgrade pip setuptools wheel --quiet

# Install requirements
if [ -f "${PROJECT_ROOT}/requirements.txt" ]; then
    echo "[INFO] Installing dependencies from requirements.txt..."
    pip install -r "${PROJECT_ROOT}/requirements.txt"
else
    echo "[ERROR] requirements.txt not found!" >&2
    exit 1
fi

echo "[INFO] Setup completed successfully. Activate the environment with: source venv/bin/activate"

