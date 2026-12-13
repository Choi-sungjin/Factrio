#include <gtest/gtest.h>

#include "factrio_vla/vlm_decide.hpp"

using namespace factrio_vla;

namespace
{
VlmDecision ok(const std::string & subtask, bool done = false) {return {subtask, done, true};}
}  // namespace

TEST(VlmDecide, DispatchesNextSubtaskAndCounts)
{
  PlannerState s;
  const auto v = decide(ok("pick up the can"), s, {});
  EXPECT_EQ(v.act, Act::kDispatch);
  EXPECT_EQ(s.dispatched, 1);
  EXPECT_EQ(s.last_subtask, "pick up the can");
}

TEST(VlmDecide, NoneAndEmptyDoNothing)
{
  PlannerState s;
  EXPECT_EQ(decide(ok("none"), s, {}).act, Act::kNothing);
  EXPECT_EQ(decide(ok(""), s, {}).act, Act::kNothing);
  EXPECT_EQ(s.dispatched, 0);
}

TEST(VlmDecide, InvalidAnswerIsIgnoredAndBreaksDoneStreak)
{
  PlannerState s;
  PlannerLimits lim;
  EXPECT_EQ(decide(ok("none", true), s, lim).act, Act::kNothing);   // 1/2
  EXPECT_EQ(s.done_votes, 1);
  EXPECT_EQ(decide({"pick up the can", false, false}, s, lim).act, Act::kNothing);
  EXPECT_EQ(s.done_votes, 0);                                       // 연속이 끊김
  EXPECT_EQ(s.dispatched, 0);                                       // 규칙 밖 답은 보내지 않음
}

TEST(VlmDecide, DoneNeedsConsecutiveConfirmations)
{
  PlannerState s;
  PlannerLimits lim;                                                // 2회
  EXPECT_EQ(decide(ok("none", true), s, lim).act, Act::kNothing);
  EXPECT_EQ(decide(ok("none", true), s, lim).act, Act::kMissionDone);
}

TEST(VlmDecide, OneStrayDoneDoesNotFinish)
{
  PlannerState s;
  PlannerLimits lim;
  EXPECT_EQ(decide(ok("none", true), s, lim).act, Act::kNothing);
  EXPECT_EQ(decide(ok("put the can in the bin"), s, lim).act, Act::kDispatch);  // done이 아니면 표가 초기화
  EXPECT_EQ(s.done_votes, 0);
  EXPECT_EQ(decide(ok("none", true), s, lim).act, Act::kNothing);               // 다시 1/2부터
}

TEST(VlmDecide, SameSubtaskAllowsOneRetryThenHalts)
{
  PlannerState s;
  PlannerLimits lim;                                                // max_same_repeat = 2
  EXPECT_EQ(decide(ok("pick up the can"), s, lim).act, Act::kDispatch);
  EXPECT_EQ(decide(ok("pick up the can"), s, lim).act, Act::kDispatch);   // 재시도 1번
  const auto v = decide(ok("pick up the can"), s, lim);
  EXPECT_EQ(v.act, Act::kHalt);
  EXPECT_EQ(s.dispatched, 2);                                       // 멈춘 시도는 세지 않음
}

TEST(VlmDecide, DifferentSubtaskResetsRepeat)
{
  PlannerState s;
  PlannerLimits lim;
  decide(ok("pick up the can"), s, lim);
  decide(ok("pick up the can"), s, lim);
  EXPECT_EQ(decide(ok("put the can in the bin"), s, lim).act, Act::kDispatch);
  EXPECT_EQ(s.same_repeat, 1);
}

TEST(VlmDecide, TotalDispatchLimitHalts)
{
  PlannerState s;
  PlannerLimits lim;
  lim.max_dispatch = 2;
  EXPECT_EQ(decide(ok("pick up the can"), s, lim).act, Act::kDispatch);
  EXPECT_EQ(decide(ok("put the can in the bin"), s, lim).act, Act::kDispatch);
  EXPECT_EQ(decide(ok("pick up the paper carton"), s, lim).act, Act::kHalt);
}

TEST(VlmDecide, CopyingStateLeavesRealStateUntouched)
{
  PlannerState real;
  PlannerState scratch = real;                                      // 관찰 전용 모드가 쓰는 방식
  EXPECT_EQ(decide(ok("pick up the can"), scratch, {}).act, Act::kDispatch);
  EXPECT_EQ(real.dispatched, 0);
}
