// C++ VLA Policy & Safety Adapter Node.
//
// Supports all three evaluation modes required by the project specification:
//   1. live_model   : /rgbd/frame + /joint_states + /vla/trigger -> ONNX inference -> ActionAdapter
//   2. test_input   : /vla/test_raw (Float64MultiArray) -> ActionAdapter (verifies rejection without sending cmd)
//   3. recorded_raw : /vla/replay_raw (ActionCandidate from bag) -> recalculates ActionAdapter from raw_output alone
//
// Uses ONNX Runtime C++ if compiled with FACTRIO_HAVE_ONNXRUNTIME, otherwise OpenCV cv::dnn.

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>

#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#ifdef FACTRIO_HAVE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

#include "factrio_interfaces/msg/action_candidate.hpp"
#include "factrio_interfaces/msg/rgbd_frame.hpp"
#include "factrio_policy/action_adapter.hpp"
#include "factrio_policy/rear_depth_guard.hpp"

namespace factrio_policy
{

class VlaPolicyNode : public rclcpp::Node
{
public:
  VlaPolicyNode()
  : Node("vla_policy_node")
  {
    onnx_path_ = declare_parameter<std::string>("onnx_path", "");
    env_ = declare_parameter<std::string>("env", "real");  // "real" | "sim" | "offline"
    run_id_ = declare_parameter<std::string>("run_id", "run_000");
    dry_run_ = declare_parameter<bool>("dry_run", true);
    move_time_s_ = declare_parameter<double>("move_time_s", 0.15);
    // streamed arm steps pass through each target at the step's velocity (see dispatch); false = old 1-point goals
    stream_arm_ = declare_parameter<bool>("stream_arm", true);
    stream_step_s_ = std::max(0.05, declare_parameter<double>("stream_step_s", 0.10));   // VLA rate 10 Hz
    stream_tail_s_ = std::max(0.04, declare_parameter<double>("stream_tail_s", 0.12));
    stream_max_vel_rps_ = declare_parameter<double>("stream_max_vel_rps", 3.0);
    img_size_ = declare_parameter<int>("img_size", 224);
    cmd_vel_stamped_ = declare_parameter<bool>("cmd_vel_stamped", true);
    enable_base_ = declare_parameter<bool>("enable_base", true);
    rear_depth_guard_enabled_ = declare_parameter<bool>("rear_depth_guard_enabled", true);
    rear_guard_cfg_.stop_margin_m = declare_parameter<double>("rear_stop_margin_m", 0.055);
    rear_guard_cfg_.min_useful_reverse_m = declare_parameter<double>("rear_min_useful_reverse_m", 0.020);
    rear_guard_cfg_.max_grant_reverse_m = declare_parameter<double>("rear_max_grant_reverse_m", 0.180);
    rear_guard_cfg_.min_rel_obstacle_h_m = declare_parameter<double>("rear_min_rel_obstacle_h_m", 0.032);
    rear_guard_cfg_.min_patch_obs_pts = declare_parameter<int>("rear_min_patch_obs_pts", 14);
    rear_max_wait_polls_ = std::max(1, static_cast<int>(declare_parameter<int>("rear_max_wait_polls", 30)));

    AdapterConfig cfg;
    cfg.expected_dim = static_cast<size_t>(declare_parameter<int>("expected_dim", 8));
    cfg.raw_is_normalized = declare_parameter<bool>("raw_is_normalized", false);
    cfg.max_linear_vel_mps = declare_parameter<double>("max_linear_vel_mps", 0.20);
    cfg.max_angular_vel_rps = declare_parameter<double>("max_angular_vel_rps", 0.90);
    cfg.joint_margin_rad = declare_parameter<double>("joint_margin_rad", 0.03);
    cfg.gripper_min_m = declare_parameter<double>("gripper_min_m", -0.015);
    cfg.gripper_max_m = declare_parameter<double>("gripper_max_m", 0.020);
    cfg.max_step_delta_rad = declare_parameter<double>("max_step_delta_rad", 0.45);
    cfg.ws_x_min_m = declare_parameter<double>("ws_x_min_m", -0.460);
    cfg.ws_x_max_m = declare_parameter<double>("ws_x_max_m", 0.380);
    cfg.ws_y_abs_max_m = declare_parameter<double>("ws_y_abs_max_m", 0.385);
    cfg.ws_z_min_m = declare_parameter<double>("ws_z_min_m", -0.008);
    cfg.ws_z_max_m = declare_parameter<double>("ws_z_max_m", 0.415);
    adapter_ = std::make_unique<ActionAdapter>(cfg);

    if (!onnx_path_.empty()) {
      load_model(onnx_path_);
    } else {
      RCLCPP_INFO(get_logger(), "[준비] 외부 SmolVLA 추론 결과를 안전 검사 후 전달합니다.");
    }

    candidate_pub_ = create_publisher<factrio_interfaces::msg::ActionCandidate>(
      "/vla/action_candidate", 10);
    dispatch_note_pub_ = create_publisher<std_msgs::msg::String>("/vla/dispatch_note", 10);
    episode_lease_pub_ = create_publisher<std_msgs::msg::String>(
      "/vla/episode_lease", rclcpp::QoS(1).transient_local().reliable());
    rear_guard_busy_pub_ = create_publisher<std_msgs::msg::Bool>(
      "/vla/rear_guard_busy", rclcpp::QoS(1).transient_local().reliable());
    publish_rear_guard_busy(false);
    done_pub_ = create_publisher<std_msgs::msg::String>("/vla/done", 10);
    const std::string cmd_vel_topic = declare_parameter<std::string>("cmd_vel_topic", "/cmd_vel");
    if (cmd_vel_stamped_) {
      cmd_vel_stamped_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>(cmd_vel_topic, 10);
    } else {
      cmd_vel_pub_ = create_publisher<geometry_msgs::msg::Twist>(cmd_vel_topic, 10);
    }
    arm_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(
      declare_parameter<std::string>("arm_topic", "/arm_controller/joint_trajectory"), 10);
    gripper_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(
      declare_parameter<std::string>("gripper_topic", "/gripper_controller/joint_trajectory"), 10);

    frame_topic_ = declare_parameter<std::string>("frame_topic", "/rgbd/frame");
    // Only subscribe permanently to `/rgbd/frame` when built-in ONNX inference is active (`!onnx_path_.empty()`).
    // In external SmolVLA GPU mode (`onnx_path_.empty()`), `vla_policy_node` subscribes to `/rgbd/frame` ONLY
    // on-demand during `RearGuardState` rear-camera checks so RPi Wi-Fi never carries duplicate RGB-D streams!
    if (!onnx_path_.empty()) {
      set_rear_frame_subscription(true);
    }

    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      declare_parameter<std::string>("odom_topic", "/odom"),
      rclcpp::SensorDataQoS(),
      [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
        const auto & p = msg->pose.pose.position;
        const auto & q = msg->pose.pose.orientation;
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(q.w) || !std::isfinite(q.z)) {
          return;
        }
        const double yaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        std::lock_guard<std::mutex> lock(state_mutex_);
        odom_x_ = p.x;
        odom_y_ = p.y;
        odom_yaw_ = yaw;
        odom_seen_ = true;
      });

    scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
      declare_parameter<std::string>("scan_topic", "/scan"),
      rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::LaserScan::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        latest_scan_ = msg;
      });

    rear_guard_timer_ = create_wall_timer(
      std::chrono::milliseconds(50),
      [this]() {step_rear_guard_machine();});

    joint_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::JointState::ConstSharedPtr msg) {
        const auto rx_now = std::chrono::steady_clock::now();
        const int64_t hdr_ns = static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
          static_cast<int64_t>(msg->header.stamp.nanosec);
        std::lock_guard<std::mutex> lock(state_mutex_);
        static const std::array<std::string, 4> kNames{"joint1", "joint2", "joint3", "joint4"};
        for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
          const double pos = msg->position[i];
          if (!std::isfinite(pos) || hdr_ns <= 0) {
            for (size_t j = 0; j < 4; ++j) {
              if (msg->name[i] == kNames[j]) {
                arm_seen_mask_ &= ~(1u << j);
              }
            }
            if (msg->name[i] == "gripper_left_joint") {
              gripper_seen_ = false;
            }
            continue;
          }
          for (size_t j = 0; j < 4; ++j) {
            if (msg->name[i] == kNames[j]) {
              if (hdr_ns >= arm_stamp_ns_[j] || hdr_ns + 1000000000LL < arm_stamp_ns_[j]) {
                arm_q_[j] = pos;
                arm_rx_steady_[j] = rx_now;
                arm_stamp_ns_[j] = hdr_ns;
                arm_seen_mask_ |= (1u << j);
              }
            }
          }
          if (msg->name[i] == "gripper_left_joint") {
            if (hdr_ns >= gripper_stamp_ns_ || hdr_ns + 1000000000LL < gripper_stamp_ns_) {
              gripper_q_ = pos;
              gripper_rx_steady_ = rx_now;
              gripper_stamp_ns_ = hdr_ns;
              gripper_seen_ = true;
            }
          }
        }
      });

    // 1a. Live model trigger for built-in ONNX inference
    trigger_sub_ = create_subscription<std_msgs::msg::String>(
      "/vla/trigger", 10,
      [this](std_msgs::msg::String::ConstSharedPtr msg) {on_live_trigger(msg->data);});

    // 1b. Live raw output from external GPU VLA worker (.safetensors / SmolVLA)
    model_raw_sub_ = create_subscription<factrio_interfaces::msg::ActionCandidate>(
      "/vla/model_raw", 10,
      [this](factrio_interfaces::msg::ActionCandidate::ConstSharedPtr msg) {
        if (!msg->run_id.empty()) {run_id_ = msg->run_id;}
        const std::vector<double> raw(msg->raw_output.begin(), msg->raw_output.end());
        process_and_publish(raw, "live_model", msg->instruction, false, msg->unit, msg->env);
      });

    inst_sub_ = create_subscription<std_msgs::msg::String>(
      "/vla/instruction", 10,
      [this](std_msgs::msg::String::ConstSharedPtr msg) {
        std::string trimmed = msg->data;
        while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.front()))) {
          trimmed.erase(trimmed.begin());
        }
        while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.back()))) {
          trimmed.pop_back();
        }
        if (trimmed.rfind("ep=", 0) == 0) {
          const auto bar = trimmed.find('|');
          if (bar != std::string::npos && bar > 3) {
            // Strip any caller-supplied `ep=...|` prefix for prompt hygiene; NEVER adopt caller-supplied IDs as
            // dispatch credentials (otherwise repeating `ep=foo|pick A -> STOP -> ep=foo|pick A` would restore old credentials!).
            trimmed = trimmed.substr(bar + 1);
            while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.front()))) {
              trimmed.erase(trimmed.begin());
            }
          }
        }
        reset_episode_tracking();
        std_msgs::msg::String lease_msg;
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          const uint64_t ep_num = ++episode_seq_;
          if (!trimmed.empty()) {
            active_instruction_ = trimmed;
            // Mint every episode authorization strictly locally from monotonic `episode_seq_` + node clock
            active_episode_token_ = "ep" + std::to_string(ep_num) + "_" + std::to_string(now().nanoseconds());
            live_authorized_ = true;
            lease_msg.data = active_episode_token_ + "|" + active_instruction_;
          } else {
            active_instruction_.clear();
            active_episode_token_.clear();
            live_authorized_ = false;
            lease_msg.data.clear();
          }
        }
        if (episode_lease_pub_) {
          episode_lease_pub_->publish(lease_msg);
        }
      });

    stop_sub_ = create_subscription<std_msgs::msg::String>(
      "/vla/stop", 10,
      [this](std_msgs::msg::String::ConstSharedPtr) {
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          ++episode_seq_;
          live_authorized_ = false;
          active_instruction_.clear();
          active_episode_token_.clear();
        }
        if (episode_lease_pub_) {
          std_msgs::msg::String lease_clear;
          episode_lease_pub_->publish(lease_clear);
        }
        reset_episode_tracking();
        if (!dry_run_ && enable_base_) {
          publish_twist(0.0, 0.0);
        }
      });

    // 2. Direct test input for boundary/rejection verification (e.g. [0, 0, 0, -0.4, 0.3, 0.4, 0.029, 0])
    test_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/vla/test_raw", 10,
      [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr msg) {
        const std::vector<double> raw(msg->data.begin(), msg->data.end());
        process_and_publish(raw, "test_input", "boundary_test", false);
      });

    // 3. Bag replay recalculation from recorded raw_output alone (never sends hardware commands)
    replay_sub_ = create_subscription<factrio_interfaces::msg::ActionCandidate>(
      "/vla/replay_raw", 10,
      [this](factrio_interfaces::msg::ActionCandidate::ConstSharedPtr msg) {
        if (!msg->run_id.empty()) {run_id_ = msg->run_id;}
        const std::vector<double> raw(msg->raw_output.begin(), msg->raw_output.end());
        process_and_publish(raw, "recorded_raw", msg->instruction, true);
      });

    RCLCPP_INFO(get_logger(), "[준비 완료] SmolVLA 명령 검사기 | 환경=%s | 실물 명령=%s",
      env_ == "sim" ? "시뮬레이터" : "실물", dry_run_ ? "차단" : "허용");
  }

private:
  void load_model(const std::string & path)
  {
#ifdef FACTRIO_HAVE_ONNXRUNTIME
    ort_env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "factrio_vla");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(2);
    ort_session_ = std::make_unique<Ort::Session>(*ort_env_, path.c_str(), opts);
    Ort::AllocatorWithDefaultOptions alloc;
    const size_t n_in = ort_session_->GetInputCount();
    ort_input_names_.clear();
    for (size_t i = 0; i < n_in; ++i) {
      ort_input_names_.push_back(ort_session_->GetInputNameAllocated(i, alloc).get());
    }
    ort_output_name_ = ort_session_->GetOutputNameAllocated(0, alloc).get();
    model_loaded_ = true;
    RCLCPP_INFO(
      get_logger(), "[준비 완료] ONNX 모델 로드 | 입력=%zu", n_in);
#else
    dnn_net_ = cv::dnn::readNetFromONNX(path);
    model_loaded_ = !dnn_net_.empty();
    RCLCPP_INFO(get_logger(), "[준비 완료] ONNX 모델 로드 | OpenCV 실행기");
#endif
  }

  std::vector<double> infer_onnx(
    const cv::Mat & bgr, const std::array<double, 5> & state_vec)
  {
    cv::Mat resized, rgb, float_rgb;
    cv::resize(bgr, resized, cv::Size(img_size_, img_size_));
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(float_rgb, CV_32FC3, 1.0 / 255.0);

#ifdef FACTRIO_HAVE_ONNXRUNTIME
    // Convert HWC -> NCHW [1, 3, H, W]
    std::vector<float> img_tensor(3 * img_size_ * img_size_);
    const int hw = img_size_ * img_size_;
    for (int y = 0; y < img_size_; ++y) {
      const auto * row = float_rgb.ptr<cv::Vec3f>(y);
      for (int x = 0; x < img_size_; ++x) {
        img_tensor[0 * hw + y * img_size_ + x] = row[x][0];
        img_tensor[1 * hw + y * img_size_ + x] = row[x][1];
        img_tensor[2 * hw + y * img_size_ + x] = row[x][2];
      }
    }
    const std::array<int64_t, 4> img_shape{1, 3, img_size_, img_size_};
    auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    std::vector<Ort::Value> inputs;
    inputs.push_back(Ort::Value::CreateTensor<float>(
        mem_info, img_tensor.data(), img_tensor.size(), img_shape.data(), img_shape.size()));

    std::array<float, 5> state_f{};
    const std::array<int64_t, 2> state_shape{1, 5};
    if (ort_input_names_.size() >= 2) {
      for (size_t i = 0; i < 5; ++i) {state_f[i] = static_cast<float>(state_vec[i]);}
      inputs.push_back(Ort::Value::CreateTensor<float>(
          mem_info, state_f.data(), state_f.size(), state_shape.data(), state_shape.size()));
    }

    std::vector<const char *> in_ptrs;
    for (const auto & s : ort_input_names_) {in_ptrs.push_back(s.c_str());}
    const char * out_ptrs[] = {ort_output_name_.c_str()};

    auto outputs = ort_session_->Run(
      Ort::RunOptions{nullptr}, in_ptrs.data(), inputs.data(), inputs.size(), out_ptrs, 1);
    const float * ptr = outputs[0].GetTensorData<float>();
    const size_t count = outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
    return std::vector<double>(ptr, ptr + count);
#else
    (void)state_vec;
    cv::Mat blob = cv::dnn::blobFromImage(
      bgr, 1.0 / 255.0, cv::Size(img_size_, img_size_), cv::Scalar(), true, false, CV_32F);
    dnn_net_.setInput(blob);
    cv::Mat out = dnn_net_.forward();
    std::vector<double> raw;
    raw.reserve(out.total());
    for (size_t i = 0; i < out.total(); ++i) {
      raw.push_back(static_cast<double>(out.ptr<float>()[i]));
    }
    return raw;
#endif
  }

  void on_live_trigger(const std::string & instruction)
  {
    if (!model_loaded_) {
      RCLCPP_ERROR(get_logger(), "실시간 모델 실행 불가 | ONNX 모델 경로가 설정되지 않았습니다.");
      return;
    }

    factrio_interfaces::msg::RgbdFrame::ConstSharedPtr frame;
    std::array<double, 5> state_vec{0.0, 0.0, 0.0, 0.0, 0.0};
    std::string ep_tag;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      frame = latest_frame_;
      for (size_t i = 0; i < 4; ++i) {state_vec[i] = arm_q_[i];}
      state_vec[4] = gripper_q_;
      if (!active_episode_token_.empty()) {
        ep_tag = "ep:" + active_episode_token_;
      }
    }

    if (!frame || frame->color.data.empty()) {
      RCLCPP_WARN(get_logger(), "RGB-D 영상 대기 중 | 이번 모델 실행을 건너뜁니다.");
      return;
    }

    cv::Mat raw_buf(
      1, static_cast<int>(frame->color.data.size()), CV_8UC1,
      const_cast<unsigned char *>(frame->color.data.data()));
    cv::Mat bgr = cv::imdecode(raw_buf, cv::IMREAD_COLOR);
    if (bgr.empty()) {
      RCLCPP_ERROR(get_logger(), "컬러 JPEG 영상 디코딩에 실패했습니다.");
      return;
    }

    const auto raw = infer_onnx(bgr, state_vec);
    process_and_publish(raw, "live_model", instruction, false, "", ep_tag);
  }

  void process_and_publish(
    const std::vector<double> & raw_output,
    const std::string & input_source,
    const std::string & instruction,
    bool force_no_send,
    const std::string & upstream_tag = "",
    const std::string & upstream_env = "")
  {
    const rclcpp::Time cand_stamp = now();
    const int64_t cand_ns = cand_stamp.nanoseconds();
    const uint64_t cand_seq = ++candidate_seq_;
    const std::string corr_frame_id = "base_link#candidate_seq=" + std::to_string(cand_seq);

    // 1. Pure raw_output-only ActionAdapter validation (100% deterministic for `tools/replay_recalc.py` from raw_output alone!)
    const auto res = adapter_->validate(raw_output, std::nullopt);

    const size_t dim = adapter_->config().expected_dim;
    const bool has_base = (dim == 7 || dim == 8);
    const size_t arm_off = has_base ? 2 : 0;

    // 2. Live runtime authorization, episode binding, VLM-hold suppression, joint freshness/finiteness, continuity & servo-jam safety checks
    // (gate `command_sent` + `/vla/dispatch_note` without mutating pure `res.accepted` / `res.command` on `/vla/action_candidate`!)
    std::optional<std::array<double, 4>> actual_joints = std::nullopt;
    std::optional<std::array<double, 4>> ref_joints = std::nullopt;
    double cur_grip_snapshot = 0.019;
    std::string runtime_block_reason;
    if (input_source == "live_model") {
      const auto rx_now = std::chrono::steady_clock::now();
      std::lock_guard<std::mutex> lock(state_mutex_);
      const std::string expected_ep_tag = "ep:" + active_episode_token_;
      if (!live_authorized_ || active_episode_token_.empty()) {
        runtime_block_reason = "runtime_disarmed_by_stop_or_unlatched";
      } else if (!active_instruction_.empty() && instruction != active_instruction_) {
        runtime_block_reason = "runtime_stale_instruction_mismatch";
      } else if (upstream_env != expected_ep_tag) {
        runtime_block_reason = "runtime_stale_episode_generation";
      } else if (upstream_tag.rfind("vlm_hold", 0) == 0) {
        runtime_block_reason = "runtime_" + upstream_tag;
      } else if (rear_state_ != RearGuardState::IDLE) {
        runtime_block_reason = "runtime_rear_depth_check_in_progress";
      } else {
        const bool sim_clock = get_parameter("use_sim_time").as_bool();
        const double grip_src_age_s = (cand_ns - gripper_stamp_ns_) * 1e-9;
        bool joints_fresh_and_finite = (arm_seen_mask_ == 0x0Fu) && gripper_seen_ && std::isfinite(gripper_q_) &&
          (gripper_stamp_ns_ > 0) &&
          (!sim_clock || (grip_src_age_s >= -0.05 && grip_src_age_s <= joint_state_max_age_s_)) &&
          (std::chrono::duration<double>(rx_now - gripper_rx_steady_).count() <= joint_state_max_age_s_);
        for (size_t j = 0; j < 4 && joints_fresh_and_finite; ++j) {
          const double arm_src_age_s = (cand_ns - arm_stamp_ns_[j]) * 1e-9;
          if (!std::isfinite(arm_q_[j]) || arm_stamp_ns_[j] <= 0 ||
            (sim_clock && (arm_src_age_s < -0.05 || arm_src_age_s > joint_state_max_age_s_)) ||
            std::chrono::duration<double>(rx_now - arm_rx_steady_[j]).count() > joint_state_max_age_s_)
          {
            joints_fresh_and_finite = false;
          }
        }
        if (!joints_fresh_and_finite) {
          runtime_block_reason = "runtime_joint_state_missing_stale_or_nan";
        } else {
          actual_joints = arm_q_;
          cur_grip_snapshot = gripper_q_;
          if (last_cmd_q_.has_value() && (cand_stamp - last_cmd_stamp_).seconds() <= 0.80) {
            ref_joints = last_cmd_q_;
          } else {
            ref_joints = actual_joints;
          }
        }
      }
    }

    if (res.accepted && input_source == "live_model" && runtime_block_reason.empty() &&
      res.command.size() >= arm_off + 4)
    {
      for (size_t j = 0; j < 4; ++j) {
        // At 6-step chunk boundaries, SmolVLA anchors the new chunk to actual `/joint_states` (`actual_joints`)
        // rather than the ahead-of-physical `last_cmd_q_` from step 6 of the previous chunk; accept if within
        // `max_step_delta_rad` of EITHER the previous command OR the live physical arm pose.
        const double d_ref = std::abs(res.command[arm_off + j] - (*ref_joints)[j]);
        const double d_act = std::abs(res.command[arm_off + j] - (*actual_joints)[j]);
        const double step_d = std::min(d_ref, d_act);
        if (step_d > adapter_->config().max_step_delta_rad) {
          runtime_block_reason = "runtime_step_delta_exceeded_joint" + std::to_string(j + 1);
          break;
        }
      }
      if (runtime_block_reason.empty()) {
        for (size_t j = 0; j < 4; ++j) {
          const double lag = std::abs(res.command[arm_off + j] - (*actual_joints)[j]);
          if (lag > 1.45) {
            runtime_block_reason = "runtime_servo_tracking_lag_exceeded_joint" + std::to_string(j + 1);
            break;
          }
        }
      }
    }

    bool sent = false;
    bool zero_twist_sent = false;
    DispatchOutcome disp{};
    const bool live_exec_ok = res.accepted && runtime_block_reason.empty();

    if (live_exec_ok && !dry_run_ && !force_no_send && input_source == "live_model") {
      const bool is_place = instruction_is_place(instruction);
      const bool wants_reverse = has_base && enable_base_ && !is_place &&
        rear_depth_guard_enabled_ && (res.command[0] <= -0.015);
      const bool is_empty_gripper = (closed_cmd_steps_ < 4) || (cur_grip_snapshot >= 0.014) ||
        (cur_grip_snapshot <= -0.0045);

      bool started_async_rear_check = false;
      if (wants_reverse && is_empty_gripper) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (!odom_seen_) {
          runtime_block_reason = "runtime_rear_guard_waiting_for_odom";
        } else if (rear_blocked_latched_) {
          // Terminal blockage after max 1 Hz polls: keep arm/turn active with vx clamped to 0 in send_commands
        } else if (rear_grant_.active) {
          const double age_s = (cand_stamp - rear_grant_.mint_stamp).seconds();
          const double rev_done_m = -(
            (odom_x_ - rear_grant_.odom_x) * std::cos(rear_grant_.odom_yaw) +
            (odom_y_ - rear_grant_.odom_y) * std::sin(rear_grant_.odom_yaw));
          const double rem_m = rear_grant_.permitted_rev_m - rev_done_m;
          if (age_s > 10.0) {
            rear_grant_.active = false;
          } else if (rem_m <= 0.005 && rear_grant_.was_clamped) {
            ++rear_grant_.clamped_exhausted_ticks;
            if (rear_grant_.clamped_exhausted_ticks > 6) {
              // VLA still demands further reverse after partial-clamp stop -> re-verify rear depth!
              rear_grant_.active = false;
            }
          } else if (rem_m <= 0.005) {
            rear_grant_.active = false;
          }
        }
        if (runtime_block_reason.empty() && !rear_blocked_latched_ && !rear_grant_.active) {
          start_rear_depth_check_locked(*actual_joints, std::clamp(-res.command[0] * 1.4, 0.08, 0.18));
          started_async_rear_check = true;
        }
      }

      if (started_async_rear_check) {
        publish_twist(0.0, 0.0);
        zero_twist_sent = true;
        disp.suppression_reason = "rear_depth_check_started";
        sent = false;
      } else if (!runtime_block_reason.empty()) {
        publish_twist(0.0, 0.0);
        zero_twist_sent = true;
        disp.suppression_reason = runtime_block_reason;
        sent = false;
      } else {
        if (res.command.size() >= arm_off + 4) {
          std::lock_guard<std::mutex> lock(state_mutex_);
          last_cmd_q_ = std::array<double, 4>{
            res.command[arm_off + 0], res.command[arm_off + 1],
            res.command[arm_off + 2], res.command[arm_off + 3]};
          last_cmd_stamp_ = cand_stamp;
        }
        disp = send_commands(
          res.command, has_base, res.ee_pos_base_m, *actual_joints, is_place, is_empty_gripper);
        sent = true;
      }
    } else if (input_source == "live_model") {
      if (!dry_run_ && !force_no_send && has_base && enable_base_) {
        // Safety stop on base if VLA requests HOLD, pure adapter rejects, or runtime guard blocks
        publish_twist(0.0, 0.0);
        zero_twist_sent = true;
      }
      if (!runtime_block_reason.empty()) {
        disp.suppression_reason = runtime_block_reason;
        RCLCPP_WARN(
          get_logger(), "[실행 차단] 순번=%llu | 기본 승인=%s | 명령 전송=아니오 | 사유=%s",
          static_cast<unsigned long long>(cand_seq), res.accepted ? "true" : "false",
          runtime_block_reason.c_str());
      } else if (!res.accepted) {
        disp.suppression_reason = "pure_reject:" + res.reject_reason;
      } else if (dry_run_ || force_no_send) {
        disp.suppression_reason = "dry_run_or_force_no_send";
      }
    }

    bool done_zero_twist_sent = false;
    factrio_interfaces::msg::ActionCandidate msg;
    msg.header.stamp = cand_stamp;
    msg.header.frame_id = corr_frame_id;
    msg.run_id = run_id_;
    msg.env = env_;
    msg.input_source = input_source;
    msg.instruction = instruction;
    msg.raw_output = raw_output;
    msg.command = res.command;
    msg.unit = res.unit;
    msg.accepted = res.accepted;
    msg.reject_reason = res.reject_reason;
    msg.command_sent = sent;
    candidate_pub_->publish(msg);

    if (res.accepted) {
      const double adapter_grip = res.command[(has_base ? 2 : 0) + 4];
      const double effective_grip = sent ? disp.eff_grip : adapter_grip;
      const std::string input_label = input_source == "live_model" ? "실시간 추론" :
        input_source == "test_input" ? "시험 입력" :
        input_source == "recorded_raw" ? "저장된 원출력" : input_source;
      RCLCPP_INFO(
        get_logger(), "[명령 승인] 순번=%llu | 입력=%s | 전송=%s | 말단 위치=(%.2f, %.2f, %.2f)m",
        static_cast<unsigned long long>(cand_seq), input_label.c_str(), sent ? "예" : "아니오",
        res.ee_pos_base_m[0], res.ee_pos_base_m[1], res.ee_pos_base_m[2]);
      if (input_source == "live_model" && sent && !done_emitted_) {
        const bool is_place = instruction_is_place(instruction);
        // Synchronize `closed_cmd_steps_` & `grasp_pinch_latched_` with `effective_grip` / `adapter_grip` so
        // Reach-Before-Close holds open ONLY on initial descent and NEVER re-opens jaws mid-air during lift!
        if (effective_grip < 0.005) {
          ++closed_cmd_steps_;
          grasp_pinch_latched_ = true;
        } else if (adapter_grip > 0.011) {
          closed_cmd_steps_ = 0;
          grasp_pinch_latched_ = false;
        } else if (effective_grip > 0.011) {
          closed_cmd_steps_ = 0;
        }
        const double cur_grip = cur_grip_snapshot;
        const bool physically_held_high =
          !is_place && closed_cmd_steps_ >= 8 &&
          cur_grip > -0.0034 && cur_grip < 0.0175 &&
          res.ee_pos_base_m[2] >= 0.165;
        if (physically_held_high) {
          ++lifted_hold_steps_;
        } else {
          lifted_hold_steps_ = 0;
        }
        bool ready_done = false;
        if (is_place) {
          ready_done = res.done_requested;
        } else if (res.done_requested) {
          // Never fire /vla/done on the very first close frame while the physical fingers are still open at 19 mm!
          if (closed_cmd_steps_ >= 5 && res.ee_pos_base_m[2] >= 0.055) {
            ready_done = true;
          } else {
            RCLCPP_INFO(
              get_logger(), "[완료 대기] 그리퍼 닫힘과 물체 인양을 확인 중 (단계=%d, 높이=%.3fm)",
              closed_cmd_steps_, res.ee_pos_base_m[2]);
          }
        } else if (lifted_hold_steps_ >= 4) {
          // Backup completion when object is clearly grasped (-3.4 mm < grip < 17.5 mm) and lifted >= 165 mm for 0.4 s
          RCLCPP_INFO(
            get_logger(), "[집기 완료] 그리퍼 간격=%.1fmm | 말단 높이=%.3fm",
            cur_grip * 1000.0, res.ee_pos_base_m[2]);
          ready_done = true;
        }
        if (ready_done) {
          done_emitted_ = true;
          if (!dry_run_ && has_base && enable_base_) {
            publish_twist(0.0, 0.0);
            done_zero_twist_sent = true;
            disp.eff_vx = 0.0;
            disp.eff_wz = 0.0;
            const std::string dtag = "done_completion_zero_twist";
            disp.suppression_reason = disp.suppression_reason.empty() ? dtag : (disp.suppression_reason + "+" + dtag);
          }
          std_msgs::msg::String done_msg;
          done_msg.data = instruction;
          done_pub_->publish(done_msg);
        }
      }
    } else {
      RCLCPP_WARN(
        get_logger(), "[명령 거부] 순번=%llu | 사유=%s",
        static_cast<unsigned long long>(cand_seq), res.reject_reason.c_str());
    }

    if (input_source == "live_model") {
      publish_dispatch_note(
        cand_seq, corr_frame_id, cand_stamp, res.accepted, res.reject_reason, res.command, has_base,
        sent, zero_twist_sent, done_zero_twist_sent, disp);
    }
  }

  void reset_episode_tracking()
  {
    has_last_arm_cmd_ = false;   // first step of an episode: plain 1-point goal from rest
    closed_cmd_steps_ = 0;
    lifted_hold_steps_ = 0;
    grasp_pinch_latched_ = false;
    arm_descended_ = false;
    done_emitted_ = false;
    bool was_busy = false;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      last_cmd_q_.reset();
      prev_dispatched_arm_q_.reset();
      was_busy = (rear_state_ != RearGuardState::IDLE);
      rear_state_ = RearGuardState::IDLE;
      rear_grant_ = RearReverseGrant{};
      rear_blocked_latched_ = false;
      captured_rear_analyses_.clear();
    }
    if (was_busy) {
      publish_rear_guard_busy(false);
    }
    if (onnx_path_.empty()) {
      set_rear_frame_subscription(false);
    }
  }

  static bool instruction_is_place(const std::string & instruction)
  {
    return instruction.find("place") != std::string::npos ||
           instruction.find("put") != std::string::npos ||
           instruction.find("set") != std::string::npos ||
           instruction.find("넣어") != std::string::npos ||
           instruction.find("내려놔") != std::string::npos;
  }

  void publish_twist(double linear_x, double angular_z)
  {
    if (cmd_vel_stamped_ && cmd_vel_stamped_pub_) {
      geometry_msgs::msg::TwistStamped ts;
      ts.header.stamp = now();
      ts.header.frame_id = "base_link";
      ts.twist.linear.x = linear_x;
      ts.twist.angular.z = angular_z;
      cmd_vel_stamped_pub_->publish(ts);
    } else if (cmd_vel_pub_) {
      geometry_msgs::msg::Twist tw;
      tw.linear.x = linear_x;
      tw.angular.z = angular_z;
      cmd_vel_pub_->publish(tw);
    }
  }

  struct DispatchOutcome
  {
    double eff_grip{0.0};
    double eff_vx{0.0};
    double eff_wz{0.0};
    std::string suppression_reason;
  };

  static std::string json_escape_str(const std::string & s)
  {
    std::ostringstream oss;
    for (unsigned char c : s) {
      switch (c) {
        case '"': oss << "\\\""; break;
        case '\\': oss << "\\\\"; break;
        case '\b': oss << "\\b"; break;
        case '\f': oss << "\\f"; break;
        case '\n': oss << "\\n"; break;
        case '\r': oss << "\\r"; break;
        case '\t': oss << "\\t"; break;
        default:
          if (c < 0x20) {
            oss << "\\u00" << std::hex << std::uppercase << std::setw(2) << std::setfill('0')
                << static_cast<int>(c) << std::dec;
          } else {
            oss << static_cast<char>(c);
          }
          break;
      }
    }
    return oss.str();
  }

  static std::string json_finite_num(double v, int prec)
  {
    if (!std::isfinite(v)) {
      return "null";
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
  }

  void publish_dispatch_note(
    uint64_t cand_seq,
    const std::string & corr_frame_id,
    const rclcpp::Time & cand_stamp,
    bool pure_accepted,
    const std::string & reject_reason,
    const std::vector<double> & adapter_cmd,
    bool has_base,
    bool dispatched,
    bool zero_twist_sent,
    bool done_zero_twist_sent,
    const DispatchOutcome & disp)
  {
    if (!dispatch_note_pub_) {return;}
    const size_t arm_off = has_base ? 2 : 0;
    const double ad_vx = has_base && adapter_cmd.size() >= 2 ? adapter_cmd[0] : 0.0;
    const double ad_wz = has_base && adapter_cmd.size() >= 2 ? adapter_cmd[1] : 0.0;
    const double ad_grip = adapter_cmd.size() >= arm_off + 5 ? adapter_cmd[arm_off + 4] : 0.0;
    const std::string sup = disp.suppression_reason.empty() ? std::string("none") : disp.suppression_reason;
    std::ostringstream oss;
    oss << "{\"run_id\":\"" << json_escape_str(run_id_) << "\""
        << ",\"candidate_seq\":" << cand_seq
        << ",\"frame_id\":\"" << json_escape_str(corr_frame_id) << "\""
        << ",\"stamp_ns\":" << static_cast<long long>(cand_stamp.nanoseconds())
        << ",\"pure_accepted\":" << (pure_accepted ? "true" : "false")
        << ",\"dispatched\":" << (dispatched ? "true" : "false")
        << ",\"safety_zero_twist_sent\":" << (zero_twist_sent ? "true" : "false")
        << ",\"done_zero_twist_sent\":" << (done_zero_twist_sent ? "true" : "false")
        << ",\"adapter_vx\":" << json_finite_num(ad_vx, 4)
        << ",\"dispatched_vx\":" << json_finite_num(dispatched ? disp.eff_vx : 0.0, 4)
        << ",\"adapter_wz\":" << json_finite_num(ad_wz, 4)
        << ",\"dispatched_wz\":" << json_finite_num(dispatched ? disp.eff_wz : 0.0, 4)
        << ",\"adapter_grip_m\":" << json_finite_num(ad_grip, 5)
        << ",\"dispatched_grip_m\":" << json_finite_num(dispatched ? disp.eff_grip : ad_grip, 5)
        << ",\"reject_reason\":\"" << json_escape_str(reject_reason) << "\""
        << ",\"suppression_reason\":\"" << json_escape_str(sup) << "\"}";
    std_msgs::msg::String note_msg;
    note_msg.data = oss.str();
    dispatch_note_pub_->publish(note_msg);
  }

  DispatchOutcome send_commands(
    const std::vector<double> & cmd,
    bool has_base,
    const std::array<double, 3> & ee_pos,
    const std::array<double, 4> & cur_q,
    bool is_place,
    bool is_empty_gripper = true)
  {
    const size_t arm_offset = has_base ? 2 : 0;
    DispatchOutcome out{};
    out.eff_grip = cmd[arm_offset + 4];
    if (!is_place && !grasp_pinch_latched_ && closed_cmd_steps_ == 0 && out.eff_grip < 0.005) {
      const auto act_ee = ActionAdapter::forward_kinematics_base(cur_q);
      // Reach-Before-Close guard (initial pre-grasp descent ONLY!): if physical arm is still descending >35 mm above
      // commanded grasp height in mid-air before any grasp pinch has started, hold jaws open (`0.016 m`) for this tick.
      // Once `grasp_pinch_latched_` is set, NEVER force jaws open during lift / chunk transitions!
      if (act_ee[2] > ee_pos[2] + 0.035 && act_ee[2] > 0.068) {
        out.eff_grip = 0.016;
        out.suppression_reason = "reach_before_close_hold_open";
      }
    }

    if (has_base && enable_base_) {
      // Non-latched base velocity gating: allow VLA micro-docking & P4 arm-fixed chassis glides whenever jaws are open
      // (or during bin placement), freezing base ONLY during the active low-height jaw pinch transient (`eff_grip < 2 mm`
      // near the floor `ee_z < 48 mm`) or after release during bin placement (`is_place && cmd_grip > 10 mm`).
      const bool freeze_now = is_place ? (cmd[arm_offset + 4] > 0.010) : (out.eff_grip < 0.002 && ee_pos[2] < 0.048);
      const bool had_nonzero_base = std::abs(cmd[0]) >= 0.015 || std::abs(cmd[1]) >= 0.050;
      out.eff_vx = freeze_now ? 0.0 : (std::abs(cmd[0]) >= 0.015 ? cmd[0] : 0.0);
      out.eff_wz = freeze_now ? 0.0 : (std::abs(cmd[1]) >= 0.050 ? cmd[1] : 0.0);

      // Enforce 3D Rear Depth + 2-Beam `/scan` Reverse Allowance (`out.eff_vx < 0.0`)!
      if (out.eff_vx < 0.0 && rear_depth_guard_enabled_ && !is_place) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        std::optional<double> live_lidar_obs_m = std::nullopt;
        if (latest_scan_) {
          live_lidar_obs_m = extract_rear_lidar_obstacle_m(*latest_scan_, rear_guard_cfg_);
        }
        if (live_lidar_obs_m.has_value() && (*live_lidar_obs_m - rear_guard_cfg_.stop_margin_m) < 0.015) {
          out.eff_vx = 0.0;
          const std::string tag = "rear_lidar_live_stop";
          out.suppression_reason = out.suppression_reason.empty() ? tag : (out.suppression_reason + "+" + tag);
        } else if (!is_empty_gripper) {
          // Holding item: wrist D435 is occluded by grasped object -> bound strictly by 2-beam rear `/scan` if present
          if (live_lidar_obs_m.has_value()) {
            const double allow_m = std::max(0.0, *live_lidar_obs_m - rear_guard_cfg_.stop_margin_m);
            const double cap_speed = std::min(std::abs(out.eff_vx), std::min(allow_m / 0.10, std::max(0.025, 2.2 * allow_m)));
            out.eff_vx = (cap_speed >= 0.015) ? -cap_speed : 0.0;
          }
        } else if (rear_blocked_latched_ || !rear_grant_.active || !odom_seen_) {
          out.eff_vx = 0.0;
          const std::string tag = "rear_depth_unverified_or_blocked_clamp";
          out.suppression_reason = out.suppression_reason.empty() ? tag : (out.suppression_reason + "+" + tag);
        } else {
          const double rev_done_m = -(
            (odom_x_ - rear_grant_.odom_x) * std::cos(rear_grant_.odom_yaw) +
            (odom_y_ - rear_grant_.odom_y) * std::sin(rear_grant_.odom_yaw));
          double rem_m = rear_grant_.permitted_rev_m - rev_done_m;
          if (live_lidar_obs_m.has_value()) {
            rem_m = std::min(rem_m, std::max(0.0, *live_lidar_obs_m - rear_guard_cfg_.stop_margin_m));
          }
          if (rem_m <= 0.005) {
            out.eff_vx = 0.0;
            const std::string tag = "rear_grant_partial_limit_reached";
            out.suppression_reason = out.suppression_reason.empty() ? tag : (out.suppression_reason + "+" + tag);
          } else {
            const double cap_speed = std::min(std::abs(out.eff_vx), std::min(rem_m / 0.10, std::max(0.025, 2.2 * rem_m)));
            if (cap_speed < std::abs(out.eff_vx) - 1e-4) {
              out.eff_vx = -cap_speed;
              const std::string tag = "rear_grant_smooth_decel_clamp";
              out.suppression_reason = out.suppression_reason.empty() ? tag : (out.suppression_reason + "+" + tag);
            }
          }
        }
      } else if (out.eff_vx > 0.015) {
        // Driving forward invalidates prior rear grant pose assumption so next reverse re-verifies cleanly
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (rear_grant_.active) {
          const double fwd_from_grant =
            (odom_x_ - rear_grant_.odom_x) * std::cos(rear_grant_.odom_yaw) +
            (odom_y_ - rear_grant_.odom_y) * std::sin(rear_grant_.odom_yaw);
          if (fwd_from_grant > 0.030) {
            rear_grant_.active = false;
          }
        }
      }

      if (freeze_now && had_nonzero_base) {
        const std::string tag = is_place ? "post_release_base_freeze" : "pinch_transient_base_freeze";
        out.suppression_reason = out.suppression_reason.empty() ? tag : (out.suppression_reason + "+" + tag);
      } else if (!freeze_now && out.suppression_reason.empty() &&
        (out.eff_vx != cmd[0] || out.eff_wz != cmd[1]) && (std::abs(cmd[0]) > 1e-4 || std::abs(cmd[1]) > 1e-4))
      {
        const std::string tag = "base_deadband_zeroed";
        out.suppression_reason = out.suppression_reason.empty() ? tag : (out.suppression_reason + "+" + tag);
      }
      publish_twist(out.eff_vx, out.eff_wz);
    }

    const double eff_move_s = std::max(0.14, move_time_s_);
    const std::array<double, 4> q_cmd{
      cmd[arm_offset + 0], cmd[arm_offset + 1], cmd[arm_offset + 2], cmd[arm_offset + 3]};

    trajectory_msgs::msg::JointTrajectory arm_traj;
    arm_traj.joint_names = {"joint1", "joint2", "joint3", "joint4"};
    // Streaming: one point "be at q_cmd in 0.2 s" (end velocity 0) replaced every 0.1 s made the arm brake to ~0 and
    // re-accelerate on every step (Isaac 20261210-104821: joint speed 0.1 -> 2.4 -> 0.2 rad/s per 50 ms). Instead pass
    // q_cmd at the step period with the velocity of the incoming step, then a short tail that stops past it in case the
    // next step is late / the stream ends (JTC allow_nonzero_velocity_at_trajectory_end is false: the last point
    // must have v = 0). The next step replaces this before the tail, so the arm keeps moving.
    const auto now_st = std::chrono::steady_clock::now();
    const double since_last_s = std::chrono::duration<double>(now_st - last_arm_cmd_steady_).count();
    // the worker paces steps to the arm (up to ~0.8 s apart on the real arm): pass each target over the interval the
    // last step actually took, so the planned speed is one the arm just showed it can hold
    const bool stream = stream_arm_ && has_last_arm_cmd_ && since_last_s < 1.2;
    const double pass_s = std::clamp(since_last_s, stream_step_s_, 0.8);
    if (stream) {
      const auto & lim = adapter_->config().joint_limits;
      const double margin = adapter_->config().joint_margin_rad;
      trajectory_msgs::msg::JointTrajectoryPoint pass_pt, tail_pt;
      pass_pt.positions = {q_cmd[0], q_cmd[1], q_cmd[2], q_cmd[3]};
      tail_pt.positions.resize(4);
      pass_pt.velocities.resize(4);
      tail_pt.velocities = {0.0, 0.0, 0.0, 0.0};
      for (size_t j = 0; j < 4; ++j) {
        const double v = std::clamp((q_cmd[j] - last_arm_cmd_[j]) / pass_s, -stream_max_vel_rps_, stream_max_vel_rps_);
        // tail: linear slow-down from v to 0 over stream_tail_s covers v * tail / 2; a tail past the adapter joint
        // limits -> that joint stops at q_cmd instead (v = 0)
        const double q_tail = q_cmd[j] + 0.5 * v * stream_tail_s_;
        const bool tail_ok = q_tail >= lim[j][0] + margin && q_tail <= lim[j][1] - margin;
        pass_pt.velocities[j] = tail_ok ? v : 0.0;
        tail_pt.positions[j] = tail_ok ? q_tail : q_cmd[j];
      }
      pass_pt.time_from_start = rclcpp::Duration::from_seconds(pass_s);
      tail_pt.time_from_start = rclcpp::Duration::from_seconds(pass_s + stream_tail_s_);
      arm_traj.points.push_back(pass_pt);
      arm_traj.points.push_back(tail_pt);
    } else {
      trajectory_msgs::msg::JointTrajectoryPoint arm_pt;
      arm_pt.positions = {q_cmd[0], q_cmd[1], q_cmd[2], q_cmd[3]};
      arm_pt.time_from_start = rclcpp::Duration::from_seconds(eff_move_s);
      arm_traj.points.push_back(arm_pt);
    }
    arm_pub_->publish(arm_traj);
    last_arm_cmd_ = q_cmd;
    last_arm_cmd_steady_ = now_st;
    has_last_arm_cmd_ = true;

    // Keep gripper close/hold horizon crisp (0.08 s) so JTC never relaxes PD squeeze torque on a grasped object.
    const double grip_dur_s = (out.eff_grip < 0.005) ? 0.08 : 0.12;
    trajectory_msgs::msg::JointTrajectory grip_traj;
    grip_traj.joint_names = {"gripper_left_joint"};
    trajectory_msgs::msg::JointTrajectoryPoint grip_pt;
    grip_pt.positions = {out.eff_grip};
    grip_pt.time_from_start = rclcpp::Duration::from_seconds(grip_dur_s);
    grip_traj.points.push_back(grip_pt);
    gripper_pub_->publish(grip_traj);
    return out;
  }

  enum class RearGuardState
  {
    IDLE,
    TUCK_TO_REAR,
    SWING_TO_REAR,
    SETTLE_AT_REAR,
    CAPTURE_CONSENSUS,
    WAIT_1HZ,
    RETURN_TUCK,
    RETURN_FRONT
  };

  struct RearReverseGrant
  {
    bool active{false};
    double odom_x{0.0};
    double odom_y{0.0};
    double odom_yaw{0.0};
    double permitted_rev_m{0.0};
    bool was_clamped{false};
    int clamped_exhausted_ticks{0};
    rclcpp::Time mint_stamp{0, 0, RCL_ROS_TIME};
  };

  void publish_rear_guard_busy(bool busy)
  {
    if (!rear_guard_busy_pub_) {return;}
    std_msgs::msg::Bool b;
    b.data = busy;
    rear_guard_busy_pub_->publish(b);
  }

  void publish_arm_pose_cmd(const std::array<double, 4> & q, double duration_s, double grip_m = 0.019)
  {
    if (dry_run_) {return;}
    trajectory_msgs::msg::JointTrajectory arm_traj;
    arm_traj.joint_names = {"joint1", "joint2", "joint3", "joint4"};
    trajectory_msgs::msg::JointTrajectoryPoint arm_pt;
    arm_pt.positions = {q[0], q[1], q[2], q[3]};
    arm_pt.time_from_start = rclcpp::Duration::from_seconds(duration_s);
    arm_traj.points.push_back(arm_pt);
    arm_pub_->publish(arm_traj);

    trajectory_msgs::msg::JointTrajectory grip_traj;
    grip_traj.joint_names = {"gripper_left_joint"};
    trajectory_msgs::msg::JointTrajectoryPoint grip_pt;
    grip_pt.positions = {grip_m};
    grip_pt.time_from_start = rclcpp::Duration::from_seconds(std::min(0.25, duration_s));
    grip_traj.points.push_back(grip_pt);
    gripper_pub_->publish(grip_traj);
  }

  static double max_joint_diff(const std::array<double, 4> & a, const std::array<double, 4> & b)
  {
    double m = 0.0;
    for (size_t i = 0; i < 4; ++i) {
      m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
  }

  void set_rear_frame_subscription(bool enable)
  {
    std::lock_guard<std::mutex> lk(frame_sub_mutex_);
    if (enable && !frame_sub_) {
      frame_sub_ = create_subscription<factrio_interfaces::msg::RgbdFrame>(
        frame_topic_,
        rclcpp::QoS(1).best_effort(),
        [this](factrio_interfaces::msg::RgbdFrame::ConstSharedPtr msg) {
          std::lock_guard<std::mutex> lock(state_mutex_);
          latest_frame_ = msg;
          ++latest_frame_seq_;
        });
    } else if (!enable && frame_sub_ && onnx_path_.empty()) {
      frame_sub_.reset();
    }
  }

  void start_rear_depth_check_locked(const std::array<double, 4> & cur_q, double want_rev_m)
  {
    set_rear_frame_subscription(true);
    saved_front_arm_q_ = cur_q;
    requested_rev_m_ = want_rev_m;
    rear_wait_polls_ = 0;
    captured_rear_analyses_.clear();
    rear_phase_t0_ = std::chrono::steady_clock::now();
    rear_poll_t0_ = rear_phase_t0_;
    rear_cmd_sent_in_phase_ = false;
    rear_state_ = (std::abs(cur_q[0] - 3.04) > 0.45) ?
      RearGuardState::TUCK_TO_REAR : RearGuardState::SWING_TO_REAR;
    RCLCPP_INFO(
      get_logger(),
      "[후방 확인] 빈 그리퍼 후진 요청 %.0fmm | 정지 후 후방 카메라 확인",
      want_rev_m * 1000.0);
    publish_rear_guard_busy(true);
  }

  void step_rear_guard_machine()
  {
    static constexpr std::array<double, 4> kRearLookQ{3.04, -0.82, 0.52, 1.03};
    const auto st_now = std::chrono::steady_clock::now();

    bool send_zero_twist = false;
    bool emit_busy_false = false;
    std::optional<std::pair<std::array<double, 4>, double>> arm_to_send;
    double grip_to_send = 0.019;

    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (rear_state_ == RearGuardState::IDLE) {
        return;
      }
      if (!live_authorized_ || dry_run_) {
        rear_state_ = RearGuardState::IDLE;
        emit_busy_false = true;
      } else {
        send_zero_twist = enable_base_;
        grip_to_send = std::max(0.016, gripper_q_);
        const double phase_elapsed_s = std::chrono::duration<double>(st_now - rear_phase_t0_).count();

        switch (rear_state_) {
          case RearGuardState::TUCK_TO_REAR: {
            const std::array<double, 4> q_tuck{std::clamp(arm_q_[0], -3.04, 3.04), -1.05, 0.05, 1.45};
            if (!rear_cmd_sent_in_phase_) {
              arm_to_send = std::make_pair(q_tuck, 0.42);
              rear_cmd_sent_in_phase_ = true;
            }
            const bool tucked = (std::abs(arm_q_[1] - (-1.05)) < 0.22 && std::abs(arm_q_[2] - 0.05) < 0.25);
            if (tucked || phase_elapsed_s >= 0.58) {
              rear_state_ = RearGuardState::SWING_TO_REAR;
              rear_phase_t0_ = st_now;
              rear_cmd_sent_in_phase_ = false;
            }
            break;
          }

          case RearGuardState::SWING_TO_REAR: {
            if (!rear_cmd_sent_in_phase_) {
              arm_to_send = std::make_pair(kRearLookQ, 0.85);
              rear_cmd_sent_in_phase_ = true;
            } else if (phase_elapsed_s > 1.35 && phase_elapsed_s < 1.45) {
              arm_to_send = std::make_pair(kRearLookQ, 0.60);
            }
            if (max_joint_diff(arm_q_, kRearLookQ) <= 0.11) {
              rear_state_ = RearGuardState::SETTLE_AT_REAR;
              rear_phase_t0_ = st_now;
            } else if (phase_elapsed_s >= 3.20) {
              RCLCPP_WARN(
                get_logger(),
                "[후방 차단] 카메라 자세 도달 시간 초과 | 오차=%.3frad",
                max_joint_diff(arm_q_, kRearLookQ));
              rear_blocked_latched_ = true;
              rear_state_ = RearGuardState::RETURN_TUCK;
              rear_phase_t0_ = st_now;
              rear_cmd_sent_in_phase_ = false;
            }
            break;
          }

          case RearGuardState::SETTLE_AT_REAR: {
            if (phase_elapsed_s >= 0.22) {
              rear_settled_stamp_ = now();
              last_analyzed_frame_seq_ = latest_frame_seq_;
              captured_rear_analyses_.clear();
              rear_poll_t0_ = st_now;
              rear_phase_t0_ = st_now;
              rear_state_ = RearGuardState::CAPTURE_CONSENSUS;
            }
            break;
          }

          case RearGuardState::CAPTURE_CONSENSUS: {
            if (latest_frame_ && latest_frame_seq_ > last_analyzed_frame_seq_) {
              const rclcpp::Time f_stamp(latest_frame_->header.stamp);
              if (f_stamp.nanoseconds() > rear_settled_stamp_.nanoseconds() &&
                max_joint_diff(arm_q_, kRearLookQ) <= 0.14)
              {
                last_analyzed_frame_seq_ = latest_frame_seq_;
                SingleFrameRearAnalysis fa;
                if (!latest_frame_->depth.data.empty()) {
                  cv::Mat db(
                    1, static_cast<int>(latest_frame_->depth.data.size()), CV_8UC1,
                    const_cast<unsigned char *>(latest_frame_->depth.data.data()));
                  const cv::Mat depth_mm = cv::imdecode(db, cv::IMREAD_UNCHANGED);
                  double R_bc[3][3] = {};
                  double t_bc[3] = {};
                  if (!latest_frame_->base_to_camera.child_frame_id.empty()) {
                    const auto & qr = latest_frame_->base_to_camera.transform.rotation;
                    const auto & tr = latest_frame_->base_to_camera.transform.translation;
                    const double ww = qr.w, xx = qr.x, yy = qr.y, zz = qr.z;
                    R_bc[0][0] = 1.0 - 2.0 * (yy * yy + zz * zz);
                    R_bc[0][1] = 2.0 * (xx * yy - zz * ww);
                    R_bc[0][2] = 2.0 * (xx * zz + yy * ww);
                    R_bc[1][0] = 2.0 * (xx * yy + zz * ww);
                    R_bc[1][1] = 1.0 - 2.0 * (xx * xx + zz * zz);
                    R_bc[1][2] = 2.0 * (yy * zz - xx * ww);
                    R_bc[2][0] = 2.0 * (xx * zz - yy * ww);
                    R_bc[2][1] = 2.0 * (yy * zz + xx * ww);
                    R_bc[2][2] = 1.0 - 2.0 * (xx * xx + yy * yy);
                    t_bc[0] = tr.x;
                    t_bc[1] = tr.y;
                    t_bc[2] = tr.z;
                  } else {
                    compute_urdf_base_footprint_from_optical(arm_q_, R_bc, t_bc);
                  }
                  const auto & k = latest_frame_->camera_info.k;
                  fa = analyze_rear_depth_frame(depth_mm, k[0], k[4], k[2], k[5], R_bc, t_bc, rear_guard_cfg_);
                }
                if (fa.valid_exposure) {
                  captured_rear_analyses_.push_back(fa);
                }
              }
            }

            const bool have_2_agreeing = (captured_rear_analyses_.size() == 2) &&
              two_frames_temporally_consistent(captured_rear_analyses_[0], captured_rear_analyses_[1]);
            const bool have_3_tiebreak = (captured_rear_analyses_.size() >= 3);
            const bool timed_out = (phase_elapsed_s >= 0.90);

            if (have_2_agreeing || have_3_tiebreak || timed_out) {
              std::optional<double> lidar_obs = std::nullopt;
              if (latest_scan_) {
                lidar_obs = extract_rear_lidar_obstacle_m(*latest_scan_, rear_guard_cfg_);
              }
              const auto dec = fuse_rear_depth_exposures(
                captured_rear_analyses_, requested_rev_m_, lidar_obs, rear_guard_cfg_);

              if (dec.status == RearClearanceDecision::Status::PROCEED_CLEAR ||
                dec.status == RearClearanceDecision::Status::PROCEED_CLAMPED)
              {
                rear_grant_.active = true;
                rear_grant_.odom_x = odom_x_;
                rear_grant_.odom_y = odom_y_;
                rear_grant_.odom_yaw = odom_yaw_;
                rear_grant_.permitted_rev_m = dec.permitted_reverse_m;
                rear_grant_.was_clamped = dec.was_obstacle_clamped;
                rear_grant_.clamped_exhausted_ticks = 0;
                rear_grant_.mint_stamp = now();
                RCLCPP_INFO(
                  get_logger(),
                  "[후방 통과] %s | 허용 후진=%.0fmm | 연속 바닥 거리=%.0fmm | 영상=%d장",
                  dec.summary.c_str(), dec.permitted_reverse_m * 1000.0,
                  dec.continuous_3band_floor_m * 1000.0, dec.frames_used);
                rear_state_ = RearGuardState::RETURN_TUCK;
                rear_phase_t0_ = st_now;
                rear_cmd_sent_in_phase_ = false;
              } else {
                ++rear_wait_polls_;
                if (rear_wait_polls_ < rear_max_wait_polls_) {
                  RCLCPP_WARN(
                    get_logger(),
                    "[후방 대기] %s | 정지 유지 후 재확인 %d/%d회",
                    dec.summary.c_str(), rear_wait_polls_, rear_max_wait_polls_);
                  rear_state_ = RearGuardState::WAIT_1HZ;
                  rear_phase_t0_ = st_now;
                } else {
                  RCLCPP_WARN(
                    get_logger(),
                    "[후방 차단] %d회 확인 후에도 통과 불가 | %s",
                    rear_wait_polls_, dec.summary.c_str());
                  rear_blocked_latched_ = true;
                  rear_state_ = RearGuardState::RETURN_TUCK;
                  rear_phase_t0_ = st_now;
                  rear_cmd_sent_in_phase_ = false;
                }
              }
            }
            break;
          }

          case RearGuardState::WAIT_1HZ: {
            // Exact 1.00 s poll-to-poll cadence while gripper is empty and rear path is blocked!
            const double since_poll_start_s = std::chrono::duration<double>(st_now - rear_poll_t0_).count();
            arm_to_send = std::make_pair(kRearLookQ, 0.20);
            if (since_poll_start_s >= 1.00) {
              rear_settled_stamp_ = now();
              last_analyzed_frame_seq_ = latest_frame_seq_;
              captured_rear_analyses_.clear();
              rear_poll_t0_ = st_now;
              rear_phase_t0_ = st_now;
              rear_state_ = RearGuardState::CAPTURE_CONSENSUS;
            }
            break;
          }

          case RearGuardState::RETURN_TUCK: {
            const std::array<double, 4> q_tuck{3.04, -1.05, 0.05, 1.45};
            if (!rear_cmd_sent_in_phase_) {
              arm_to_send = std::make_pair(q_tuck, 0.42);
              rear_cmd_sent_in_phase_ = true;
            }
            if ((std::abs(arm_q_[1] - (-1.05)) < 0.22 && std::abs(arm_q_[2] - 0.05) < 0.25) ||
              phase_elapsed_s >= 0.55)
            {
              rear_state_ = RearGuardState::RETURN_FRONT;
              rear_phase_t0_ = st_now;
              rear_cmd_sent_in_phase_ = false;
            }
            break;
          }

          case RearGuardState::RETURN_FRONT: {
            if (!rear_cmd_sent_in_phase_) {
              arm_to_send = std::make_pair(saved_front_arm_q_, 0.80);
              rear_cmd_sent_in_phase_ = true;
            }
            if (max_joint_diff(arm_q_, saved_front_arm_q_) <= 0.14 || phase_elapsed_s >= 1.15) {
              last_cmd_q_ = arm_q_;
              last_cmd_stamp_ = now();
              prev_dispatched_arm_q_.reset();
              if (rear_grant_.active) {
                rear_grant_.mint_stamp = now();
              }
              rear_state_ = RearGuardState::IDLE;
              emit_busy_false = true;
              RCLCPP_INFO(
                get_logger(),
                "[후방 확인 종료] 팔 복귀 | 후진 허용=%s, 허용 거리=%.0fmm",
                rear_grant_.active ? "예" : "아니오",
                rear_grant_.active ? rear_grant_.permitted_rev_m * 1000.0 : 0.0);
            }
            break;
          }

          case RearGuardState::IDLE:
            break;
        }
      }
    }

    if (send_zero_twist && !dry_run_) {
      publish_twist(0.0, 0.0);
    }
    if (arm_to_send.has_value()) {
      publish_arm_pose_cmd(arm_to_send->first, arm_to_send->second, grip_to_send);
    }
    if (emit_busy_false) {
      publish_rear_guard_busy(false);
      if (onnx_path_.empty()) {
        set_rear_frame_subscription(false);
      }
    }
  }

  std::string onnx_path_;
  std::string frame_topic_{"/rgbd/frame"};
  std::mutex frame_sub_mutex_;
  std::string env_;
  std::string run_id_;
  bool dry_run_{true};
  bool cmd_vel_stamped_{true};
  bool enable_base_{true};
  bool rear_depth_guard_enabled_{true};
  RearDepthGuardConfig rear_guard_cfg_{};
  int rear_max_wait_polls_{30};
  double move_time_s_{0.22};
  bool stream_arm_{true};
  double stream_step_s_{0.10};
  double stream_tail_s_{0.12};
  double stream_max_vel_rps_{3.0};
  bool has_last_arm_cmd_{false};
  std::array<double, 4> last_arm_cmd_{};
  std::chrono::steady_clock::time_point last_arm_cmd_steady_{};
  int img_size_{224};
  bool model_loaded_{false};
  int closed_cmd_steps_{0};
  int lifted_hold_steps_{0};
  bool grasp_pinch_latched_{false};
  bool arm_descended_{false};
  bool done_emitted_{false};

  std::unique_ptr<ActionAdapter> adapter_;

#ifdef FACTRIO_HAVE_ONNXRUNTIME
  std::unique_ptr<Ort::Env> ort_env_;
  std::unique_ptr<Ort::Session> ort_session_;
  std::vector<std::string> ort_input_names_;
  std::string ort_output_name_;
#else
  cv::dnn::Net dnn_net_;
#endif

  std::mutex state_mutex_;
  factrio_interfaces::msg::RgbdFrame::ConstSharedPtr latest_frame_;
  uint64_t latest_frame_seq_{0};
  sensor_msgs::msg::LaserScan::ConstSharedPtr latest_scan_;
  double odom_x_{0.0};
  double odom_y_{0.0};
  double odom_yaw_{0.0};
  bool odom_seen_{false};
  RearGuardState rear_state_{RearGuardState::IDLE};
  RearReverseGrant rear_grant_{};
  bool rear_blocked_latched_{false};
  std::array<double, 4> saved_front_arm_q_{0.0, -0.92, 0.60, 0.94};
  double requested_rev_m_{0.12};
  int rear_wait_polls_{0};
  uint64_t last_analyzed_frame_seq_{0};
  rclcpp::Time rear_settled_stamp_{0, 0, RCL_ROS_TIME};
  std::chrono::steady_clock::time_point rear_phase_t0_{};
  std::chrono::steady_clock::time_point rear_poll_t0_{};
  bool rear_cmd_sent_in_phase_{false};
  std::vector<SingleFrameRearAnalysis> captured_rear_analyses_;
  std::array<double, 4> arm_q_{0.0, 0.0, 0.0, 0.0};
  std::array<std::chrono::steady_clock::time_point, 4> arm_rx_steady_{};
  std::array<int64_t, 4> arm_stamp_ns_{0, 0, 0, 0};
  std::optional<std::array<double, 4>> last_cmd_q_;
  rclcpp::Time last_cmd_stamp_{0, 0, RCL_ROS_TIME};
  std::optional<std::array<double, 4>> prev_dispatched_arm_q_;
  rclcpp::Time prev_dispatched_stamp_{0, 0, RCL_ROS_TIME};
  double gripper_q_{0.0};
  std::chrono::steady_clock::time_point gripper_rx_steady_{};
  int64_t gripper_stamp_ns_{0};
  bool gripper_seen_{false};
  unsigned arm_seen_mask_{0};
  double joint_state_max_age_s_{0.50};
  bool live_authorized_{false};
  std::string active_instruction_;
  std::string active_episode_token_;
  uint64_t episode_seq_{0};
  uint64_t candidate_seq_{0};

  rclcpp::Publisher<factrio_interfaces::msg::ActionCandidate>::SharedPtr candidate_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr dispatch_note_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr episode_lease_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr rear_guard_busy_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr done_pub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_vel_stamped_pub_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr arm_pub_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr gripper_pub_;

  rclcpp::Subscription<factrio_interfaces::msg::RgbdFrame>::SharedPtr frame_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr trigger_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr inst_sub_;
  rclcpp::Subscription<factrio_interfaces::msg::ActionCandidate>::SharedPtr model_raw_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr stop_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr test_sub_;
  rclcpp::Subscription<factrio_interfaces::msg::ActionCandidate>::SharedPtr replay_sub_;
  rclcpp::TimerBase::SharedPtr rear_guard_timer_;
};

}  // namespace factrio_policy

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<factrio_policy::VlaPolicyNode>());
  rclcpp::shutdown();
  return 0;
}
