#!/bin/bash
# Exit immediately if a command exits with a non-zero status
set -e

TARGET_IP="192.168.222.1"
TARGET_USER="root"
TARGET_DEST="${TARGET_USER}@${TARGET_IP}"

# Source directories
WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${WORKSPACE_DIR}/build"

echo "========================================="
echo " Deploying Extracustom-rk3566NPU via CPack"
echo " Target: ${TARGET_DEST}"
echo "========================================="

# 1. Build and package using CPack
echo ">>> Step 1: Compiling with Ninja..."
ninja -C "${BUILD_DIR}"

echo ">>> Step 2: Generating DEB package with CPack..."
(cd "${BUILD_DIR}" && cpack)

DEB_FILE=$(find "${BUILD_DIR}" -maxdepth 1 -name "extracustom-userapp_*.deb" -print -quit)

if [ -z "$DEB_FILE" ] || [ ! -f "$DEB_FILE" ]; then
    echo "Error: CPack DEB package not found in ${BUILD_DIR}!"
    exit 1
fi

DEB_NAME=$(basename "$DEB_FILE")
echo ">>> Generated package: ${DEB_NAME}"

# 2. Upload DEB package to target /tmp/
echo ""
echo ">>> Step 3: Uploading ${DEB_NAME} to target /tmp/..."
proxychains scp "$DEB_FILE" "${TARGET_DEST}:/tmp/"

# 3. Safely pause watchdog, stop RuAPM_Cli (0-instance check), install DEB, and restart
echo ""
echo ">>> Step 4: Stopping RuAPM_Cli, installing package via opkg, and restarting..."
proxychains ssh "${TARGET_DEST}" "
  set -e
  if [ -x /usr/bin/ruapm_watchdog.sh ]; then
    /usr/bin/ruapm_watchdog.sh pause || true
  fi
  /usr/bin/RuAPM_Cli -s || true
  for i in 1 2 3 4 5 6 7 8 9 10; do
    sleep 1
    [ -z \"\$(pidof RuAPM_Cli || true)\" ] && break
  done
  if [ -n \"\$(pidof RuAPM_Cli || true)\" ]; then
    echo 'ERROR: RuAPM_Cli did not exit cleanly!' >&2
    exit 1
  fi
  tmux kill-session -t aps 2>/dev/null || true

  opkg install --force-overwrite --force-reinstall --force-downgrade /tmp/${DEB_NAME}
  rm -f /tmp/${DEB_NAME}
  rm -rf /etc/rknn/__pycache__
  sync

  tmux new-session -d -s aps '/usr/bin/RuAPM_Cli -c 2>&1 | tee -a /usr/log/ruapm_cli.log'
  if [ -x /usr/bin/ruapm_watchdog.sh ]; then
    /usr/bin/ruapm_watchdog.sh resume || true
    /usr/bin/ruapm_watchdog.sh start || true
  fi
"

echo ""
echo "========================================="
echo " Deployment & Installation Completed Successfully!"
echo "========================================="
