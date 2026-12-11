#!/usr/bin/env bash
# Convenience wrapper: runs the full real-robot mission using `gemini_action_node` (`gemini-robotics-er-2-preview`)
# while keeping `scripts/real_mission.sh` default bound to `gpt_action_node` for instant switch-back when OPENAI_API_KEY is recharged.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/log_style.sh"
factrio_log 정보 Gemini "실물 전체 미션 | Gemini 인식·조작 사용"
exec env VLM_BACKEND=gemini bash "$HERE/real_mission.sh" "$@"
