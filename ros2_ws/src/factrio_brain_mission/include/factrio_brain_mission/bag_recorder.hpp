// ros2 bag record 를 자식 프로세스 묶음으로 띄우고, 끝낼 때 SIGINT로 깨끗이 마감한다(metadata.yaml 보존).
// 노드가 갑자기 죽어도 bag이 열린 채 남지 않도록, 자식은 부모가 죽으면 SIGINT를 받는다(PR_SET_PDEATHSIG).
#pragma once

#include <signal.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace factrio_brain_mission
{

class BagRecorder
{
public:
  BagRecorder() = default;
  BagRecorder(const BagRecorder &) = delete;
  BagRecorder & operator=(const BagRecorder &) = delete;
  ~BagRecorder() {stop();}

  // 남은 디스크(GB). 실패하면 -1.
  static double free_gb(const std::string & path)
  {
    struct statvfs s{};
    if (::statvfs(path.c_str(), &s) != 0) {return -1.0;}
    return static_cast<double>(s.f_bavail) * s.f_frsize / 1e9;
  }

  // out_dir는 아직 없어야 한다(ros2 bag이 만든다). 성공하면 true, 실패 이유는 error().
  bool start(const std::string & out_dir, const std::vector<std::string> & topics, const std::string & storage,
    const std::string & preset, const std::string & log_path)
  {
    stop();
    error_.clear();
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(fs::path(out_dir).parent_path(), ec);
    if (fs::exists(out_dir)) {error_ = "출력 폴더가 이미 있음: " + out_dir; return false;}
    std::vector<std::string> args{"ros2", "bag", "record", "-o", out_dir, "-s", storage};
    if (!preset.empty() && preset != "none") {args.insert(args.end(), {"--storage-preset-profile", preset});}
    args.push_back("--topics");
    args.insert(args.end(), topics.begin(), topics.end());
    const pid_t parent = ::getpid();
    const pid_t pid = ::fork();
    if (pid < 0) {error_ = "fork 실패"; return false;}
    if (pid == 0) {
      ::setpgid(0, 0);                               // 자식 묶음: 한 번에 SIGINT
      ::prctl(PR_SET_PDEATHSIG, SIGINT);
      if (::getppid() != parent) {::_exit(1);}
      const int fd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
      if (fd >= 0) {::dup2(fd, 1); ::dup2(fd, 2); ::close(fd);}
      std::vector<char *> argv;
      for (auto & a : args) {argv.push_back(const_cast<char *>(a.c_str()));}
      argv.push_back(nullptr);
      ::execvp("ros2", argv.data());
      ::_exit(127);
    }
    ::setpgid(pid, pid);
    pid_ = pid;
    dir_ = out_dir;
    started_ = std::chrono::steady_clock::now();
    // 바로 죽었는지(잘못된 인자 등) 잠깐 본다
    std::this_thread::sleep_for(std::chrono::milliseconds(800));
    int st = 0;
    if (::waitpid(pid_, &st, WNOHANG) == pid_) {
      pid_ = -1;
      error_ = "ros2 bag record가 바로 끝남(기록: " + log_path + ")";
      return false;
    }
    return true;
  }

  bool running() const {return pid_ > 0;}
  const std::string & dir() const {return dir_;}
  const std::string & error() const {return error_;}
  double elapsed_s() const
  {
    return pid_ > 0 ? std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count() : 0.0;
  }

  // SIGINT → 최대 timeout_s 기다림 → SIGTERM → SIGKILL. metadata.yaml이 있으면 true.
  bool stop(double timeout_s = 15.0)
  {
    if (pid_ <= 0) {return !dir_.empty() && std::filesystem::exists(std::filesystem::path(dir_) / "metadata.yaml");}
    ::kill(-pid_, SIGINT);
    const auto t0 = std::chrono::steady_clock::now();
    int st = 0;
    bool done = false;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < timeout_s) {
      if (::waitpid(pid_, &st, WNOHANG) == pid_) {done = true; break;}
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (!done) {
      ::kill(-pid_, SIGTERM);
      std::this_thread::sleep_for(std::chrono::seconds(2));
      if (::waitpid(pid_, &st, WNOHANG) != pid_) {::kill(-pid_, SIGKILL); ::waitpid(pid_, &st, 0);}
    }
    pid_ = -1;
    return std::filesystem::exists(std::filesystem::path(dir_) / "metadata.yaml");
  }

private:
  pid_t pid_ = -1;
  std::string dir_, error_;
  std::chrono::steady_clock::time_point started_{};
};

}  // namespace factrio_brain_mission
