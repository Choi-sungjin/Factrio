#!/usr/bin/env bash
# Download official ONNX Runtime C++ SDK locally into ros2_ws/third_party/onnxruntime (no sudo needed).
set -euo pipefail

ORT_VERSION="${ORT_VERSION:-1.19.2}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="${ROOT_DIR}/ros2_ws/third_party/onnxruntime"

if [[ -f "${DEST_DIR}/include/onnxruntime_cxx_api.h" ]]; then
  echo "[OK] ONNX Runtime C++ SDK already exists at ${DEST_DIR}"
  exit 0
fi

ARCHIVE="onnxruntime-linux-x64-${ORT_VERSION}.tgz"
URL="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ARCHIVE}"

mkdir -p "${ROOT_DIR}/ros2_ws/third_party"
TMP_TGZ="$(mktemp --suffix=.tgz)"
trap 'rm -f "${TMP_TGZ}"' EXIT

echo "[INFO] Downloading ${URL} ..."
curl -fL "${URL}" -o "${TMP_TGZ}"
tar -xzf "${TMP_TGZ}" -C "${ROOT_DIR}/ros2_ws/third_party"
mv "${ROOT_DIR}/ros2_ws/third_party/onnxruntime-linux-x64-${ORT_VERSION}" "${DEST_DIR}"
echo "[OK] Installed ONNX Runtime C++ SDK to ${DEST_DIR}"
