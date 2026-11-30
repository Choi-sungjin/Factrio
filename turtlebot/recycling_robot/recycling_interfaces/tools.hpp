#pragma once
#include <nlohmann/json.hpp>
#include <chrono>
#include <fstream>
#include <mutex>
#include <set>
#include <string>

namespace recycling {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

Json configuration(const std::string &filename);
Json schemas(bool mcp);
void validate(const std::string &name, const Json &args);
bool is_motion(const std::string &name);
Json without_pixels(Json value);

class Audit {
  std::mutex mutex_;
  std::ofstream stream_;

public:
  explicit Audit(const std::string &path);
  void write(const std::string &event, const Json &payload);
};

class Backend {
public:
  virtual ~Backend() = default;
  virtual Json status() = 0;
  virtual Json perform(const std::string &, const Json &) = 0;
  virtual void stop() = 0;
};

class Registry {
  Backend &backend_;
  std::mutex active_, ids_mutex_;
  std::set<std::string> issued_;

public:
  explicit Registry(Backend &backend) : backend_(backend) {}
  Json call(const std::string &id, const std::string &name, const Json &args);
};
} // namespace recycling
