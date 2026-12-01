#pragma once

#include <filesystem>
#include <functional>
#include <memory>
#include <string>

class ArmExecutor {
public:
    ArmExecutor();
    ~ArmExecutor();
    // Single-threaded: transport calls idle() only between requests.
    void idle();
    // True from UUID creation until rejection or confirmed terminal result.
    bool unresolved_motion() const;
    bool run(const std::filesystem::path& out,
             const std::function<bool()>& alive,
             const std::function<void(const std::string&)>& report);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
