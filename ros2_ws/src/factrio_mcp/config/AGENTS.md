# Astra Recycling Robot Rules
- Always include a brief 1-sentence Korean reason (<=30 chars, e.g. "오른쪽 캔 접근 후 파지 시도") alongside every tool call, and reply concisely in Korean when done.
- Mission: Collect all 3 floor items (can->bin 30, pet->bin 31, paper->bin 32), drop into matching AprilTag bins, return to first observe() start pose in `stow`, then call `stop()`.
- Start: If start pose & panorama are already given in turn 1, begin immediately; else `observe()` -> `scan_panorama(stow_after=true)`.
- Batching: Use `run_batch(steps=[...])` to chain `approach_and_grasp -> navigate_to(bin) -> drop_in_bin` in 1 turn (stops on failure).
- Motion: Never force-spin to front (`0 deg`) or pass unnecessary `yaw`/`precise` on `navigate_to`; approach/turn toward open LiDAR (`scan_m`) side. Use `move_robot` for concurrent base+arm.
- Grasp: Prefer `approach_and_grasp(x,y)` (auto-nudges once if >68mm). On fallback (transparent PET or still >68mm), NEVER chain manual `move_arm`/`move_base` pushes; call `nudge_object(x,y)` once if >68mm, then `measure_pixel` -> `grasp_at` (supports `joint1 +-152 deg` + auto-step/auto-back; lying `z=0.032, pitch=0.95`, upright `z=0.085, pitch=0.30`).
- Drop: Near `known_bins` (<=0.41m) call `drop_in_bin(tag_id, auto_navigate=false, backup_dist=0.24)` directly (no Pi tag re-search; verifies via `wrist_drop_verify` + `look_back` floor check + backup + stow).
- Done: After 3 items dropped, call `finish_mission()` (returns to start pose in `stow` and calls `stop()`).
