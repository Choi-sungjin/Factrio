// VLM 판단을 "VLA에 보낼지" 결정하는 순수 함수. ROS·네트워크에 의존하지 않아 로봇 없이 시험한다.
// 모델은 명령을 직접 내리지 않고, 이 함수를 거친 결과만 /vla/start로 나간다.
#pragma once

#include <string>

namespace factrio_vla
{

struct VlmDecision
{
  std::string subtask;  // 허용 문장 중 하나 또는 "none"
  bool done = false;    // 지시가 끝났다고 본 경우
  bool valid = false;   // 서버가 모델 답을 규칙에 맞다고 확인한 경우
};

struct PlannerLimits
{
  int done_confirmations = 2;  // done을 연속 몇 번 봐야 완료로 인정하는지(한 번의 오판으로 끝내지 않기 위해)
  int max_dispatch = 4;        // 한 지시에서 VLA에 보낼 수 있는 서브태스크 총 횟수
  int max_same_repeat = 2;     // 같은 서브태스크를 연속으로 보낼 수 있는 횟수(1번 재시도까지)
};

struct PlannerState
{
  int done_votes = 0;
  int dispatched = 0;
  int same_repeat = 0;
  std::string last_subtask;
};

enum class Act { kNothing, kDispatch, kMissionDone, kHalt };

struct Verdict
{
  Act act = Act::kNothing;
  std::string why;
};

inline const char * act_name(Act a)
{
  switch (a) {
    case Act::kDispatch: return "dispatch";
    case Act::kMissionDone: return "mission_done";
    case Act::kHalt: return "halt";
    default: return "nothing";
  }
}

// state는 kDispatch일 때만 보낸 횟수를 올린다. 호출하는 쪽이 보내지 않기로 하면 사본으로 부르면 된다.
inline Verdict decide(const VlmDecision & d, PlannerState & s, const PlannerLimits & lim)
{
  if (!d.valid) {
    s.done_votes = 0;
    return {Act::kNothing, "모델 답이 규칙 밖이라 무시"};
  }
  if (d.done) {
    ++s.done_votes;
    if (s.done_votes >= lim.done_confirmations) {
      return {Act::kMissionDone, "done " + std::to_string(s.done_votes) + "회 연속"};
    }
    return {Act::kNothing, "done 확인 중 " + std::to_string(s.done_votes) + "/" +
             std::to_string(lim.done_confirmations)};
  }
  s.done_votes = 0;
  if (d.subtask.empty() || d.subtask == "none") {
    return {Act::kNothing, "할 일 없음(none)"};
  }
  if (s.dispatched >= lim.max_dispatch) {
    return {Act::kHalt, "서브태스크 총 " + std::to_string(lim.max_dispatch) + "회 한도"};
  }
  const int repeat = d.subtask == s.last_subtask ? s.same_repeat + 1 : 1;
  if (repeat > lim.max_same_repeat) {
    return {Act::kHalt, "같은 서브태스크 \"" + d.subtask + "\" " + std::to_string(lim.max_same_repeat) + "회 넘게 반복"};
  }
  s.same_repeat = repeat;
  s.last_subtask = d.subtask;
  ++s.dispatched;
  return {Act::kDispatch, "다음 서브태스크"};
}

}  // namespace factrio_vla
