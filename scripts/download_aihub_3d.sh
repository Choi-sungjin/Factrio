#!/usr/bin/env bash
# Downloads ONLY the lightweight 3D CAD (.obj + .png + label .json) subsets (~1.4 GB total, NOT 705 GB!)
# from AI Hub Dataset 71924 ("단계적 사고 기반 물류 로봇 파지 교시 데이터").
#
# Security: Reads `AIHUB_APIKEY` from `.env` (gitignored) or environment variable — never logged or committed.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${REPO_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_DIR}/.env"
  set +a
fi

if [[ -z "${AIHUB_APIKEY:-}" ]]; then
  echo "[ERROR] AIHUB_APIKEY is not set."
  echo "  1) Issue your key on aihub.or.kr -> [마이페이지] -> [API 인증키 신청/발급] (or [AI 허브 오픈 API] -> [API Key 발급])"
  echo "  2) Add a line to ${REPO_DIR}/.env :   AIHUB_APIKEY=여기에_발급받은_키_붙여넣기"
  echo "  3) Re-run: ./scripts/download_aihub_3d.sh"
  exit 1
fi

OUT_DIR="${REPO_DIR}/logs/aihub_71924_3d"
mkdir -p "${OUT_DIR}"
cd "${OUT_DIR}"

AIHUB_BIN="${HOME}/.local/bin/aihubshell"
if [[ ! -x "${AIHUB_BIN}" ]]; then
  mkdir -p "${HOME}/.local/bin"
  curl -sL -o "${AIHUB_BIN}" https://api.aihub.or.kr/api/aihubshell.do
  chmod +x "${AIHUB_BIN}"
fi

# Exact filekeys from dataset 71924:
#   569777 = TS_3D_CAD_식품_과자류.zip (877 MB: 음료캔, 우유팩, 페트병, 과자곽 등 한국 식음료 3D 스캔)
#   569779 = TS_3D_CAD_포장재_용기류.zip (532 MB: 병/캔/팩 용기류 3D 스캔)
#   569807 = TL_3D_CAD_식품_과자류.zip (19 KB: 품목명/물성 JSON 라벨)
#   569809 = TL_3D_CAD_포장재_용기류.zip (5 KB: 품목명/물성 JSON 라벨)
#   (Optional: add 569775,569805 if you also want TS_3D_CAD_생활용품류.zip 2 GB)
FILEKEYS="${1:-569777,569779,569807,569809}"

echo "[INFO] Downloading 3D CAD subsets (filekeys=${FILEKEYS}) into ${OUT_DIR} ..."
"${AIHUB_BIN}" -mode d -datasetkey 71924 -filekey "${FILEKEYS}" -aihubapikey "${AIHUB_APIKEY}"

echo "[OK] Download complete in ${OUT_DIR}!"
find "${OUT_DIR}" -name "*.zip" -exec ls -lh {} +
