#!/usr/bin/env bash
# Shared short, colored status lines for the project launchers.

if [[ -t 1 && "${NO_COLOR:-}" != "1" ]] || [[ "${FACTRIO_FORCE_COLOR:-0}" == "1" ]]; then
  _FC_RESET=$'\033[0m'
  _FC_INFO=$'\033[36m'
  _FC_STEP=$'\033[34m'
  _FC_OK=$'\033[32m'
  _FC_WARN=$'\033[33m'
  _FC_ERROR=$'\033[1;31m'
else
  _FC_RESET=''
  _FC_INFO=''
  _FC_STEP=''
  _FC_OK=''
  _FC_WARN=''
  _FC_ERROR=''
fi

factrio_log() {
  local level="$1" app="$2" message="$3" color
  case "$level" in
    시작|진행) color="$_FC_STEP" ;;
    완료) color="$_FC_OK" ;;
    주의) color="$_FC_WARN" ;;
    오류) color="$_FC_ERROR" ;;
    *) color="$_FC_INFO" ;;
  esac
  printf '%s%s [%s] [%s] %s%s\n' "$color" "$(date +%H:%M:%S)" "$level" "$app" "$message" "$_FC_RESET"
  # launcher steps (node start / ready / stop) also go to the run folder for tools/mission_digest.py
  if [[ -n "${FACTRIO_LAUNCH_LOG:-}" ]]; then
    printf '%s [%s] [%s] %s\n' "$(date +%s.%N)" "$level" "$app" "$message" >> "$FACTRIO_LAUNCH_LOG" 2>/dev/null || true
  fi
}

factrio_banner() {
  factrio_log 시작 "$1" "$2"
}
