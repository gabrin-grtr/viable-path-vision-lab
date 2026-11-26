#!/usr/bin/env bash
set -euo pipefail

# deploy_target.sh: Syncs AV Module codebase to the target Raspberry Pi over SSH/rsync
# Includes granular synchronization rules to safeguard on-target calibration parameters.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Default configuration (override with environment variables or CLI flags)
TARGET_HOST="${TARGET_HOST:-garturpi}"
TARGET_USER="${TARGET_USER:-gartur}"
TARGET_DIR="${TARGET_DIR:-$HOME/viable-path-vision-lab}"
RESTART_SERVICE="${RESTART_SERVICE:-false}"
SERVICE_NAME="cv_subsystem.service"

PRESERVE_CALIB=true
PRESERVE_CONFIG=false
UPDATE_ONLY=false
NO_DELETE=false
DRY_RUN=false

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Synchronizes the computer vision subsystem to the target Raspberry Pi.
Safeguards camera calibration parameters on the target by default.

Options:
    -h, --host HOST          Target hostname or IP address (default: ${TARGET_HOST})
    -u, --user USER          Target SSH username (default: ${TARGET_USER})
    -d, --dest DIR           Target deployment directory (default: ${TARGET_DIR})
    --preserve-calib         Preserve on-target camera_calibration.json (DEFAULT: true)
    --overwrite-calib        Force overwrite of remote camera_calibration.json with local copy
    --preserve-config        Preserve on-target config/config.json (do not overwrite tuned params)
    --update-only            Only update files if host file is newer than target (do not overwrite target edits)
    --no-delete              Do not delete remote files that do not exist locally
    -n, --dry-run            Perform a trial run with no changes made (preview synchronization)
    -r, --restart            Restart systemd service after deployment
    --help                   Display this help message and exit

Examples:
    $(basename "$0")
    $(basename "$0") --preserve-config --update-only
    $(basename "$0") --overwrite-calib
EOF
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--host)
            TARGET_HOST="$2"
            shift 2
            ;;
        -u|--user)
            TARGET_USER="$2"
            shift 2
            ;;
        -d|--dest)
            TARGET_DIR="$2"
            shift 2
            ;;
        --preserve-calib)
            PRESERVE_CALIB=true
            shift 1
            ;;
        --overwrite-calib)
            PRESERVE_CALIB=false
            shift 1
            ;;
        --preserve-config)
            PRESERVE_CONFIG=true
            shift 1
            ;;
        --update-only)
            UPDATE_ONLY=true
            shift 1
            ;;
        --no-delete)
            NO_DELETE=true
            shift 1
            ;;
        -n|--dry-run)
            DRY_RUN=true
            shift 1
            ;;
        -r|--restart)
            RESTART_SERVICE=true
            shift 1
            ;;
        --help)
            usage
            ;;
        *)
            echo "[ERROR] Unknown option: $1" >&2
            usage
            ;;
    esac
done

echo "=================================================================="
echo " VIABLE PATH VISION LAB DEPLOYMENT"
echo "=================================================================="
echo " Source          : ${PROJECT_ROOT}"
echo " Destination     : ${TARGET_USER}@${TARGET_HOST}:${TARGET_DIR}"
echo " Preserve Calib  : ${PRESERVE_CALIB}"
echo " Preserve Config : ${PRESERVE_CONFIG}"
echo " Update-Only     : ${UPDATE_ONLY}"
echo " No-Delete       : ${NO_DELETE}"
echo " Dry-Run         : ${DRY_RUN}"
echo "=================================================================="

# Check SSH connectivity
if ! ssh -o ConnectTimeout=10 "${TARGET_USER}@${TARGET_HOST}" exit; then
    echo "[ERROR] Unable to connect via SSH to ${TARGET_USER}@${TARGET_HOST}." >&2
    exit 1
fi

# Ensure remote target directory exists
ssh "${TARGET_USER}@${TARGET_HOST}" "mkdir -p '${TARGET_DIR}'"

# Build rsync options
RSYNC_OPTS=(-avz)

if [ "${NO_DELETE}" = false ]; then
    RSYNC_OPTS+=(--delete)
fi

if [ "${UPDATE_ONLY}" = true ]; then
    RSYNC_OPTS+=(-u)
fi

if [ "${DRY_RUN}" = true ]; then
    RSYNC_OPTS+=(-n -v)
    echo "[INFO] Running in DRY-RUN mode. No files will be modified."
fi

EXCLUDES=(
    --exclude='.git'
    --exclude='venv'
    --exclude='__pycache__'
    --exclude='*.pyc'
    --exclude='.pytest_cache'
    --exclude='.mypy_cache'
    --exclude='*.log'
)

if [ "${PRESERVE_CALIB}" = true ]; then
    EXCLUDES+=(--exclude='config/camera_calibration.json')
    echo "[INFO] Safeguard active: target camera_calibration.json will be preserved."
fi

if [ "${PRESERVE_CONFIG}" = true ]; then
    EXCLUDES+=(--exclude='config/config.json')
    echo "[INFO] Safeguard active: target config/config.json will be preserved."
fi

# Rsync project files
echo "[INFO] Synchronizing files via rsync..."
rsync "${RSYNC_OPTS[@]}" "${EXCLUDES[@]}" \
    "${PROJECT_ROOT}/" "${TARGET_USER}@${TARGET_HOST}:${TARGET_DIR}/"

# Optionally restart systemd supervisor service
if [ "${RESTART_SERVICE}" = true ] && [ "${DRY_RUN}" = false ]; then
    echo "[INFO] Restarting ${SERVICE_NAME} on target..."
    ssh "${TARGET_USER}@${TARGET_HOST}" "sudo systemctl restart ${SERVICE_NAME}"
fi

echo "[INFO] Deployment completed successfully."
