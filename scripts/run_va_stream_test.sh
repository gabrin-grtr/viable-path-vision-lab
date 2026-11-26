#!/usr/bin/env bash
# run_va_stream_test.sh - Launch live VA perception test with HTTP streaming on Raspberry Pi
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VA_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$VA_ROOT"

# Activate Python virtual environment if present
if [ -d "venv" ]; then
    source venv/bin/activate
elif [ -d "../venv" ]; then
    source ../venv/bin/activate
fi

# Detect local IP address for convenient browser access
RP_IP=$(hostname -I 2>/dev/null | awk '{print $1}' || echo "localhost")
PORT="${PORT:-8080}"
SOURCE="${1:-0}"  # Default to camera index 0; pass 'synthetic' to run test pattern

echo "=================================================================="
echo " VIABLE PATH LIVE STREAM TEST (Embedded Linux)"
echo "=================================================================="
echo " Mode / Source : ${SOURCE}"
echo " Local IP      : ${RP_IP}"
echo " Port          : ${PORT}"
echo ""
echo " Open in your PC/Mobile browser:"
echo "   -> http://${RP_IP}:${PORT}"
echo "=================================================================="
echo " Press Ctrl+C to terminate the test stream."
echo ""

python3 scripts/visual_monitor.py --source "${SOURCE}" --port "${PORT}"
