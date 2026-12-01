#include "executor.hpp"
#include "geometry.hpp"

#include <action_msgs/msg/goal_status.hpp>
#include <action_msgs/srv/cancel_goal.hpp>
#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <json-c/json.h>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace std::chrono_literals;
using Steady = std::chrono::steady_clock;
namespace fs = std::filesystem;
using Action = control_msgs::action::FollowJointTrajectory;
using Cancel = action_msgs::srv::CancelGoal;
using ResultService = Action::Impl::GetResultService;
using Status = action_msgs::msg::GoalStatus;
using Handle = rclcpp_action::ClientGoalHandle<Action>;
using JointState = sensor_msgs::msg::JointState;
using pa18::Q;
using pa18::XYZ;
using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;
constexpr double arrival_tolerance_rad = 5.0 * M_PI / 180.0;
constexpr char action_name[] = "/arm_controller/follow_joint_trajectory";
constexpr std::array<const char*,7> names{"joint1","joint2","joint3","joint4",
    "gripper_left_joint","wheel_left_joint","wheel_right_joint"};

int64_t epoch_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
double seconds(int64_t nanoseconds) { return static_cast<double>(nanoseconds) / 1e9; }
double since(Steady::time_point start) {
    return std::chrono::duration<double>(Steady::now() - start).count();
}
template<typename Future> bool ready(Future& future) {
    return future.valid() && future.wait_for(0s) == std::future_status::ready;
}
bool terminal(int status) {
    return status == Status::STATUS_SUCCEEDED || status == Status::STATUS_ABORTED ||
           status == Status::STATUS_CANCELED;
}
double distance(const XYZ& a, const XYZ& b) {
    double sum = 0;
    for (size_t i = 0; i < 3; ++i) sum += (a[i]-b[i])*(a[i]-b[i]);
    return std::sqrt(sum);
}
double max_delta(const Q& a, const Q& b) {
    double max = 0;
    for (size_t i=0;i<a.size();++i) max=std::max(max,std::abs(a[i]-b[i]));
    return max;
}

void field(json_object* obj, const char* name, double val) {
    json_object_object_add(obj,name,std::isfinite(val) ? json_object_new_double(val) : nullptr);
}
void field(json_object* obj, const char* name, int64_t val) {
    json_object_object_add(obj,name,json_object_new_int64(val));
}
void field(json_object* obj, const char* name, bool val) {
    json_object_object_add(obj,name,json_object_new_boolean(val));
}
void field(json_object* obj, const char* name, const char* val) {
    json_object_object_add(obj,name,json_object_new_string(val));
}
template<size_t N> void field(json_object* obj, const char* name, const std::array<double,N>& vals) {
    auto array = json_object_new_array();
    for (double val : vals)
        json_object_array_add(array, std::isfinite(val) ? json_object_new_double(val) : nullptr);
    json_object_object_add(obj,name,array);
}

// The standard client creates its UUID inside async_send_goal. Retain that same UUID
// synchronously so loss of feedback before the acceptance response can cancel this goal alone.
class IdentifiedClient : public rclcpp_action::Client<Action> {
public:
    IdentifiedClient(const rclcpp::Node::SharedPtr& node)
        : Client(node->get_node_base_interface(),node->get_node_graph_interface(),
                 node->get_node_logging_interface(),action_name) {}
    std::optional<rclcpp_action::GoalUUID> outstanding;
protected:
    rclcpp_action::GoalUUID generate_goal_id() override {
        outstanding = Client::generate_goal_id();
        return *outstanding;
    }
};

struct Sample {
    int64_t stamp;
    Q q;
    XYZ xyz;
    std::array<double,3> other;
};

// first_ is the earliest member of the current contiguous suffix whose
// samples all fit the target sphere and the pairwise jitter bound.
class EndpointWindow {
public:
    EndpointWindow(size_t first, int64_t terminal, const XYZ& target, const Q& target_q)
        : first_(first), terminal_(terminal), target_(target), target_q_(target_q) {}

    std::optional<int64_t> observe(const std::vector<Sample>& samples, size_t i) {
        const auto& sample=samples[i];
        if (sample.stamp<terminal_ || !(distance(sample.xyz,target_)<=.008) ||
            max_delta(sample.q,target_q_) > arrival_tolerance_rad + 1e-12) {
            first_=i+1;
            return {};
        }
        if (i>first_) {
            int64_t gap=sample.stamp-samples[i-1].stamp;
            if (gap<=0 || gap>100000000) first_=i;
        }
        for (size_t j=i;j>first_;--j) {
            if (distance(samples[j-1].xyz,sample.xyz)>.001) {
                first_=j;
                break;
            }
        }
        for (size_t j=first_;i-j>=3;++j) {
            const int64_t elapsed=sample.stamp-samples[j].stamp;
            if (elapsed<150000000) break;
            if (distance(sample.xyz,samples[j].xyz)<=.003*seconds(elapsed))
                return samples[j].stamp;
        }
        return {};
    }
private:
    size_t first_;
    int64_t terminal_;
    XYZ target_;
    Q target_q_;
};

struct RunLog {
    fs::path out;
    std::ofstream csv, stages;
    const std::function<void(const std::string&)>& report;
    Json result{json_object_new_object(),json_object_put};
    std::string stage{"Standby"};
    int64_t start = epoch_ns();
    bool canceling = false;
    std::optional<Sample> stop_sample;
    std::optional<Q> dispatch_pose;
    std::optional<int64_t> request_ns;
    std::vector<Sample> samples;

    RunLog(const fs::path& path, const std::function<void(const std::string&)>& emit,
           const pa18::Plan& plan) : out(path),csv(path/"joints.csv"),stages(path/"stages.csv"),report(emit) {
        csv.exceptions(std::ios::failbit|std::ios::badbit);
        stages.exceptions(std::ios::failbit|std::ios::badbit);
        csv << std::setprecision(17) << "source_time,stage,joint1,joint2,joint3,joint4,fk_x,fk_y,fk_z,gripper,wheel_l,wheel_r\n";
        stages << std::setprecision(17) << "epoch,stage\n";
        samples.reserve(512);
        long double input_seconds = 0;
        std::ifstream request(path/"request.time");
        if (request >> input_seconds && std::isfinite(input_seconds) &&
            input_seconds>0 && input_seconds<9e9L) {
            request_ns=std::llround(input_seconds*1e9L);
            field(result.get(),"input_epoch_ns",*request_ns);
        }
        json_object_object_add(result.get(),"first_motion_epoch_ns",nullptr);
        json_object_object_add(result.get(),"stable_stop_epoch_ns",nullptr);
        json_object_object_add(result.get(),"measured_stop_epoch_ns",nullptr);
        json_object_object_add(result.get(),"stop_confirmed_epoch_ns",nullptr);
        json_object_object_add(result.get(),"raw_stable_stop_epoch_ns",nullptr);
        field(result.get(),"goal",plan.goal);
        field(result.get(),"tool_m",plan.tool);
        field(result.get(),"returned",false);
        field(result.get(),"completed",false);
    }
    void save() const {
        std::ofstream file;
        file.exceptions(std::ios::failbit|std::ios::badbit);
        file.open(out/"result.json.tmp");
        file << json_object_to_json_string_ext(result.get(),JSON_C_TO_STRING_PRETTY) << '\n';
        file.close();
        fs::rename(out/"result.json.tmp",out/"result.json");
    }
    void announce(const std::string& msg) const {
        if (report) report(msg);
    }
    void tag(const std::string& next) {
        stage=next;
        stages << seconds(epoch_ns()) << ',' << stage << std::endl;
        announce(stage);
    }
    void observe(const JointState& msg, const pa18::Plan& plan) {
        int64_t ts = int64_t(msg.header.stamp.sec)*1000000000 + msg.header.stamp.nanosec;
        int64_t age = epoch_ns()-ts;
        if (ts<start || age<=-100000000 || age>=350000000 ||
            (!samples.empty() && ts<=samples.back().stamp) || (stop_sample && ts<=stop_sample->stamp)) return;
        Sample sample{};
        sample.stamp=ts;
        for (size_t j=0;j<names.size();++j) {
            auto it=std::find(msg.name.begin(),msg.name.end(),names[j]);
            if (it==msg.name.end()) return;
            auto idx=static_cast<size_t>(it-msg.name.begin());
            if (idx>=msg.position.size() || !std::isfinite(msg.position[idx])) return;
            if (j<4) sample.q[j]=msg.position[idx];
            else sample.other[j-4]=msg.position[idx];
        }
        sample.xyz=pa18::fk(sample.q,plan.tool);
        if (canceling) {
            stop_sample=sample;
            return;
        }
        samples.push_back(sample);
        if (dispatch_pose && max_delta(*dispatch_pose,sample.q)>0.008726646259971648) {
            field(result.get(),"first_motion_epoch_ns",ts);
            dispatch_pose.reset();
        }
        csv << seconds(ts) << ',' << stage;
        for (double v:sample.q) csv << ',' << v;
        for (double v:sample.xyz) csv << ',' << v;
        for (double v:sample.other) csv << ',' << v;
        csv << std::endl;
    }
    const Sample& live() const {
        if (samples.empty() || epoch_ns()-samples.back().stamp>350000000)
            throw std::runtime_error("stale joint feedback");
        return samples.back();
    }
};
} // namespace

struct ArmExecutor::Impl {
    pa18::Plan plan = pa18::load_plan("plan.bin");
    rclcpp::Node::SharedPtr node = std::make_shared<rclcpp::Node>("pa18_native_full_pregrasp");
    rclcpp::executors::SingleThreadedExecutor executor;
    std::shared_ptr<IdentifiedClient> action = std::make_shared<IdentifiedClient>(node);
    rclcpp::Client<Cancel>::SharedPtr cancel = node->create_client<Cancel>(std::string(action_name)+"/_action/cancel_goal");
    rclcpp::Client<ResultService>::SharedPtr query = node->create_client<ResultService>(std::string(action_name)+"/_action/get_result");
    RunLog* log = nullptr;
    rclcpp::Subscription<JointState>::SharedPtr sub;
    Action::Goal goal;

    Impl() {
        node->get_node_waitables_interface()->add_waitable(action,nullptr);
        sub = node->create_subscription<JointState>("/joint_states",rclcpp::SensorDataQoS(),
            [this](JointState::ConstSharedPtr msg) { if (log) log->observe(*msg,plan); });
        executor.add_node(node);
        goal.trajectory.joint_names.assign(names.begin(),names.begin()+4);
        for (size_t i=0;i<plan.t.size();++i) {
            auto& p=goal.trajectory.points.emplace_back();
            const int64_t ns=static_cast<int64_t>(std::nearbyint(plan.t[i]*1e9));
            p.time_from_start.sec=static_cast<int32_t>(ns/1000000000);
            p.time_from_start.nanosec=static_cast<uint32_t>(ns%1000000000);
            p.positions.assign(plan.q[i].begin(),plan.q[i].end());
        }
    }

    Q observe_safe(const Sample& s, const std::array<double,3>& base) const {
        if (std::abs(s.other[0]-base[0])>.0015 || std::abs(s.other[1]-base[1])>.008 ||
            std::abs(s.other[2]-base[2])>.008) throw std::runtime_error("wheel or jaw movement");
        auto gaps=plan.clearance(s.q);
        for (size_t j=0;j<gaps.size();++j) {
            if (!std::isfinite(gaps[j]) || gaps[j]<plan.live_margins[j])
                throw std::runtime_error("clearance");
        }
        if (!pa18::safe_pose(s.q,plan.tool)) throw std::runtime_error("clearance");
        return gaps;
    }

    void stop_known(std::shared_future<Handle::SharedPtr>& ack, RunLog& run) {
        if (!action->outstanding) return;
        run.canceling=true;
        auto cancel_message=std::make_shared<Cancel::Request>();
        auto query_message=std::make_shared<ResultService::Request>();
        cancel_message->goal_info.goal_id.uuid=query_message->goal_id.uuid=*action->outstanding;
        std::optional<rclcpp::Client<Cancel>::FutureAndRequestId> cancel_reply;
        using ResultFuture=rclcpp::Client<ResultService>::FutureAndRequestId;
        std::array<std::optional<ResultFuture>,2> replies;
        auto retry_window=8s;
        const auto started=Steady::now();
        auto next_cancel=started, next_query=started;
        bool notice=false, cancel_received=false;
        for (;;) {
            if (rclcpp::ok()) {
                try {
                    if (ready(ack) && !ack.get()) break;
                } catch (const std::exception&) {} // The UUID is still usable if acknowledgement failed.
                try {
                    auto now=Steady::now();
                    if (cancel_reply && ready(*cancel_reply)) {
                        auto response=cancel_reply->get();
                        cancel_reply.reset();
                        if (response) {
                            cancel_received=response->return_code==Cancel::Response::ERROR_GOAL_TERMINATED ||
                                std::any_of(response->goals_canceling.begin(),response->goals_canceling.end(),
                                    [&](const auto& g){return g.goal_id.uuid==*action->outstanding;});
                        }
                    }
                    bool confirmed=false;
                    for (auto& reply:replies) {
                        if (!reply || !ready(*reply)) continue;
                        auto response=reply->get();
                        reply.reset();
                        if (response && terminal(response->status)) { confirmed=true; break; }
                        next_query=now+150ms; // UNKNOWN is nonterminal.
                        cancel_received=false;
                    }
                    if (confirmed) break;
                    if (!cancel_received && now>=next_cancel && cancel->service_is_ready()) {
                        if (cancel_reply) cancel->remove_pending_request(cancel_reply->request_id);
                        cancel_reply.emplace(cancel->async_send_request(cancel_message));
                        next_cancel=now+1200ms;
                    }
                    // Keep the first unanswered query indefinitely. A second bounded
                    // slot recovers from a request lost across a service restart.
                    if (now>=next_query && query->service_is_ready()) {
                        auto& slot = !replies[0] ? replies[0] : replies[1];
                        if (slot) {
                            query->remove_pending_request(slot->request_id);
                            slot.reset();
                            retry_window=std::min(300s,retry_window*2);
                        }
                        slot.emplace(query->async_send_request(query_message));
                        next_query=now+(replies[0] && replies[1] ? retry_window : 2s);
                    }
                    executor.spin_once(25ms);
                } catch (const std::exception& e) {
                    RCLCPP_WARN(node->get_logger(),"정지 확인 대기: %s",e.what());
                    if (cancel_reply && !cancel_reply->valid()) cancel_reply.reset();
                    for (auto& reply:replies) if (reply && !reply->valid()) reply.reset();
                    std::this_thread::sleep_for(150ms);
                }
            } else {
                // Keep the lock if the middleware disappears before a terminal response.
                std::this_thread::sleep_for(150ms);
            }
            if (!notice && since(started)>=1.2) {
                field(run.result.get(),"awaiting_confirmed_stop",true);
                try { run.save(); } catch (const std::exception&) {}
                try { run.announce("정지 요청을 보냈어. 제어기 종료 응답 대기 중"); }
                catch (const std::exception&) {}
                notice=true;
            }
        }
        if (cancel_reply) cancel->remove_pending_request(cancel_reply->request_id);
        for (auto& reply:replies) if (reply) query->remove_pending_request(reply->request_id);
        action->outstanding.reset();
        field(run.result.get(),"cancel_confirmed",true);
        field(run.result.get(),"cancel_terminal_epoch_ns",epoch_ns());
    }

    void at_target_image(const fs::path& out) {
        try {
            fs::path latest;
            if (!fs::is_directory(out/"frames")) return;
            for (const auto& entry:fs::directory_iterator(out/"frames")) {
                auto filename=entry.path().filename().string();
                if (filename.rfind("frame-",0)==0 && entry.path().extension()==".jpg" &&
                    entry.path()>latest) latest=entry.path();
            }
            if (latest.empty()) return;
            double age=seconds(epoch_ns())-std::stod(latest.stem().string().substr(6));
            if (age>=0 && age<=.6) fs::copy_file(latest,out/"at_target.jpg",fs::copy_options::overwrite_existing);
        } catch (const std::exception& e) {
            RCLCPP_WARN(node->get_logger(),"도착 사진 저장 실패: %s",e.what());
        }
    }

    bool run(const fs::path& out, const std::function<bool()>& alive,
             const std::function<void(const std::string&)>& report) {
        if (log || action->outstanding) throw std::logic_error("unresolved previous motion");
        RunLog run(out,report,plan);
        log=&run;
        struct Reset { RunLog*& p; ~Reset() { p=nullptr; } } reset{log};
        auto* result=run.result.get();
        std::shared_future<Handle::SharedPtr> ack;
        auto check=[&] {
            if (!rclcpp::ok() || (alive && !alive()))
                throw std::runtime_error("터미널 연결이 끊겨 중단했어.");
        };
        auto spin=[&] {
            check();
            executor.spin_once(20ms);
            check();
        };
        bool complete=false;
        try {
            run.tag("Standby");
            const auto start=Steady::now();
            bool notice=false;
            for (;;) {
                spin();
                auto& s=run.samples;
                if (s.size()>=2 && epoch_ns()-s.back().stamp<350000000 &&
                    s.back().stamp-s.front().stamp>=80000000) {
                    const auto& sample=run.live();
                    if (!pa18::at_rest(sample.q) || max_delta(sample.q,plan.q.front())>.012) {
                        if (distance(sample.xyz,plan.goal)<=.008)
                            throw std::runtime_error("이미 전진 끝 위치야. 다시 전진하려면 st 후 fr을 실행해.");
                        throw std::runtime_error("현재 팔이 대기자세 밖이야. st 후 fr을 실행해.");
                    }
                    if (!(sample.other[0]>.013 && sample.other[0]<.017))
                        throw std::runtime_error("그리퍼가 전진 시작 범위 밖이야.");
                    if (action->action_server_is_ready() && cancel->service_is_ready() && query->service_is_ready())
                        break;
                }
                if (since(start)>=8.) throw std::runtime_error("8초 동안 최신 관절값 또는 팔 제어기 연결을 확인할 수 없어.");
                if (!notice && since(start)>=1.) { run.announce("관절 상태와 팔 제어기 연결 대기 중"); notice=true; }
            }
            const auto base=run.live().other;
            observe_safe(run.live(),base);
            if (max_delta(run.live().q,plan.q.front())>=.032)
                throw std::runtime_error("trajectory start mismatch");
            field(result,"mode","saved_ik");
            run.tag("Forward");
            run.dispatch_pose=run.live().q;
            const size_t index=run.samples.size();
            check();
            const auto beg_ns=epoch_ns();
            const int64_t scheduled=beg_ns+50000000;
            goal.trajectory.header.stamp=rclcpp::Time(scheduled,RCL_SYSTEM_TIME);
            const auto sent=Steady::now();
            ack=action->async_send_goal(goal);
            field(result,"dispatch_epoch_ns",beg_ns);
            field(result,"scheduled_start_epoch",seconds(scheduled));
            field(result,"scheduled_stop_epoch",seconds(scheduled)+plan.t.back());
            field(result,"scheduled_start_epoch_ns",scheduled);
            field(result,"scheduled_stop_epoch_ns",scheduled+rclcpp::Duration(goal.trajectory.points.back().time_from_start).nanoseconds());
            if (run.request_ns) field(result,"terminal_to_dispatch_s",seconds(beg_ns-*run.request_ns));

            std::shared_future<Handle::WrappedResult> response;
            Steady::time_point accepted;
            size_t checked=index;
            Q min_gaps;
            min_gaps.fill(std::numeric_limits<double>::infinity());
            double worst=0.;
            bool ack_notice=false, result_notice=false;
            for (;;) {
                spin();
                run.live();
                for (;checked<run.samples.size();++checked) {
                    const auto& s=run.samples[checked];
                    Q gaps=observe_safe(s,base);
                    for (size_t j=0;j<gaps.size();++j) min_gaps[j]=std::min(min_gaps[j],gaps[j]);
                    double err=std::numeric_limits<double>::infinity();
                    for (const auto& point:plan.xyz) err=std::min(err,distance(point,s.xyz));
                    worst=std::max(worst,err);
                    if (err>(distance(s.xyz,plan.goal)<.065 ? .009 : .018))
                        throw std::runtime_error("전진 경로 허용 오차 초과");
                }
                if (!response.valid()) {
                    if (!ready(ack)) {
                        if (since(sent)>=8.) throw std::runtime_error("전송 후 8초 동안 팔 제어기의 접수 응답이 없어.");
                        if (!ack_notice && since(sent)>=1.) {
                            run.announce("전진 명령 전송됨. 제어기 접수 응답 대기 중"); ack_notice=true;
                        }
                        continue;
                    }
                    auto handle=ack.get();
                    if (!handle) {
                        action->outstanding.reset();
                        throw std::runtime_error("팔 제어기가 전진 명령을 거절했어.");
                    }
                    accepted=Steady::now();
                    field(result,"acceptance_s",std::chrono::duration<double>(accepted-sent).count());
                    response=action->async_get_result(handle);
                }
                if (ready(response)) break;
                if (since(accepted)>=plan.t.back()+8.)
                    throw std::runtime_error("예정 이동 시간 이후 8초 동안 완료 응답이 없어.");
                if (!result_notice && since(accepted)>=plan.t.back()+1.) {
                    run.announce("전진 명령 처리 중. 제어기 완료 응답을 기다리는 중"); result_notice=true;
                }
            }
            const auto rr=response.get();
            if (!action->outstanding || rr.goal_id!=*action->outstanding || !terminal(static_cast<int>(rr.code)))
                throw std::runtime_error("unconfirmed action state");
            const auto terminal_ns=epoch_ns();
            action->outstanding.reset();
            auto forward=json_object_new_object();
            json_object_object_add(result,"Forward",forward);
            field(forward,"command_s",plan.t.back());
            field(forward,"dispatch_epoch",seconds(beg_ns));
            field(forward,"action_s",since(sent));
            field(forward,"min_gaps_m",min_gaps);
            field(forward,"max_path_sample_distance_m",worst);
            field(result,"action_terminal_epoch_ns",terminal_ns);
            run.save();
            if (rr.code!=rclcpp_action::ResultCode::SUCCEEDED || !rr.result || rr.result->error_code!=0)
                throw std::runtime_error("action did not succeed");

            const auto deadline=Steady::now()+2500ms;
            std::optional<int64_t> raw_since, raw_stop, measured_stop;
            size_t raw_index=index+1;
            EndpointWindow window(checked,terminal_ns,plan.goal,plan.q.back());
            for (;;) {
                const auto& current=run.live();
                for (;checked<run.samples.size();++checked) {
                    observe_safe(run.samples[checked],base);
                    measured_stop=window.observe(run.samples,checked);
                }
                // Preserve the old adjacent-sample speed test, including pre-terminal
                // history. Freeze the first time it would have accepted at or after terminal.
                for (;!raw_stop && raw_index<run.samples.size();++raw_index) {
                    const auto& prev=run.samples[raw_index-1];
                    const auto& sample=run.samples[raw_index];
                    bool within=distance(sample.xyz,plan.goal)<=.008;
                    bool slow=distance(sample.xyz,prev.xyz)<=.015*seconds(sample.stamp-prev.stamp);
                    if (!within || !slow) raw_since.reset();
                    else if (!raw_since) raw_since=sample.stamp;
                }
                if (!raw_stop && raw_since && current.stamp-*raw_since>=150000000) {
                    raw_stop=raw_since;
                    field(result,"raw_stable_stop_epoch_ns",*raw_stop);
                }
                if (measured_stop || Steady::now()>=deadline) break;
                spin();
            }
            const auto& current=run.live();
            const double endpoint=distance(current.xyz,plan.goal)*1000.;
            field(result,"endpoint_mm",endpoint);
            field(result,"endpoint_joint_error_deg",max_delta(current.q,plan.q.back()) * 180.0 / M_PI);
            field(result,"actual_xyz",current.xyz);
            field(result,"stable_arrival_s",measured_stop ? seconds(*measured_stop-beg_ns) : std::numeric_limits<double>::quiet_NaN());
            if (measured_stop) {
                field(result,"stable_stop_epoch_ns",*measured_stop);
                field(result,"measured_stop_epoch_ns",*measured_stop);
                field(result,"stop_confirmed_epoch_ns",current.stamp);
            }
            at_target_image(out);
            complete=endpoint<=8. && measured_stop.has_value();
            field(result,"completed",complete);
            field(result,"approach_status",complete ? "arrived" : "endpoint verification failed");
            if (!complete) throw std::runtime_error("endpoint verification failed");
            run.announce("전진 완료. 끝 위치에 머물러.");
        } catch (const std::exception& e) {
            complete=false;
            field(result,"completed",false);
            field(result,"stop_reason",e.what());
            if (action->outstanding) stop_known(ack,run);
            try { run.announce(std::string("STOP ")+e.what()); } catch (const std::exception&) {}
        }
        if (run.stop_sample) field(result,"last_q",run.stop_sample->q);
        else if (!run.samples.empty()) field(result,"last_q",run.samples.back().q);
        try { run.tag("Finished"); } catch (const std::exception&) {}
        run.save();
        std::ofstream stopped;
        stopped.exceptions(std::ios::failbit|std::ios::badbit);
        stopped.open(out/"STOP");
        return complete;
    }
};

ArmExecutor::ArmExecutor() : impl_(std::make_unique<Impl>()) {}
ArmExecutor::~ArmExecutor() = default;
bool ArmExecutor::unresolved_motion() const { return impl_->action->outstanding.has_value(); }
void ArmExecutor::idle() { impl_->executor.spin_some(std::chrono::milliseconds(1)); }
bool ArmExecutor::run(const std::filesystem::path& out, const std::function<bool()>& alive,
                      const std::function<void(const std::string&)>& report) {
    return impl_->run(out,alive,report);
}
