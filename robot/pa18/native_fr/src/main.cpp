#include "executor.hpp"
#include <rclcpp/rclcpp.hpp>
#include <openssl/evp.h>
#include <sys/random.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Ns = std::chrono::nanoseconds;
using I64 = int64_t;
constexpr I64 second = 1'000'000'000;
constexpr size_t packet_size = 4096;
#ifndef FR_MOTION_LOCK
#define FR_MOTION_LOCK "/tmp/pa18-policy-motion.lock"
#endif
const fs::path motion_lock = FR_MOTION_LOCK;
volatile sig_atomic_t stopping = 0;
void stop(int) { stopping = 1; }
void exit_client(int sig) { _exit(128 + sig); }
using Error = std::runtime_error;
void require(bool ok, const std::string &message) { if (!ok) throw Error(message); }
int checked(int n, const char *operation) {
    if (n < 0) throw std::system_error(errno, std::generic_category(), operation);
    return n;
}

struct Fd {
    int n = -1;
    explicit Fd(int n = -1) : n(n) {}
    ~Fd() { if (n >= 0) ::close(n); }
    Fd(const Fd &) = delete;
    Fd &operator=(const Fd &) = delete;
    Fd(Fd &&other) noexcept : n(std::exchange(other.n, -1)) {}
};
I64 now_ns() {
    timespec ts{};
    checked(clock_gettime(CLOCK_MONOTONIC, &ts), "clock_gettime");
    return ts.tv_sec * second + ts.tv_nsec;
}
I64 number(std::string_view text) {
    I64 v = 0;
    auto parsed = std::from_chars(text.data(), text.data() + text.size(), v);
    require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() && v >= 0, "잘못된 숫자");
    return v;
}
bool fresh(I64 stamp) {
    const auto now = now_ns();
    return stamp >= now - second && stamp <= now;
}
fs::path env_path(const char *name) {
    const char *value = getenv(name);
    require(value && fs::path(value).is_absolute(), std::string(name) + " 절대 경로 필요");
    return value;
}
void private_directory(const fs::path &path) {
    struct stat st{};
    checked(lstat(path.c_str(), &st), "lstat");
    require(S_ISDIR(st.st_mode) && st.st_uid == getuid() && !(st.st_mode & 077), "개인 디렉터리 필요");
}
fs::path runtime() {
    auto path = env_path("XDG_RUNTIME_DIR");
    private_directory(path);
    return path;
}
sockaddr_un address(const fs::path &path) {
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    require(path.native().size() < sizeof(addr.sun_path), "소켓 경로가 너무 길어");
    std::memcpy(addr.sun_path, path.c_str(), path.native().size() + 1);
    return addr;
}
void peer(int fd) {
    ucred cred{};
    socklen_t size = sizeof(cred);
    checked(getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &size), "SO_PEERCRED");
    require(size == sizeof(cred) && cred.uid == getuid(), "다른 사용자의 소켓 연결");
}
void timeout(int fd, long us) {
    timeval tv{us / 1000000, us % 1000000};
    for (int opt : {SO_SNDTIMEO, SO_RCVTIMEO})
        checked(setsockopt(fd, SOL_SOCKET, opt, &tv, sizeof(tv)), "setsockopt timeout");
}
void send_packet(int fd, const std::string &text, int descriptor = -1) {
    require(!text.empty() && text.size() <= packet_size, "잘못된 메시지 길이");
    iovec io{const_cast<char *>(text.data()), text.size()};
    msghdr msg{};
    msg.msg_iov = &io;
    msg.msg_iovlen = 1;
    alignas(cmsghdr) char buf[CMSG_SPACE(sizeof(int))]{};
    if (descriptor >= 0) {
        msg.msg_control = buf;
        msg.msg_controllen = sizeof(buf);
        auto *c = CMSG_FIRSTHDR(&msg);
        c->cmsg_level = SOL_SOCKET;
        c->cmsg_type = SCM_RIGHTS;
        c->cmsg_len = CMSG_LEN(sizeof(int));
        std::memcpy(CMSG_DATA(c), &descriptor, sizeof(descriptor));
    }
    auto n = checked(sendmsg(fd, &msg, MSG_NOSIGNAL), "sendmsg");
    require(size_t(n) == text.size(), "불완전한 메시지");
}
struct Packet { std::string body; std::vector<Fd> fds; };
std::optional<Packet> receive(int fd, bool nonblocking = false) {
    std::array<char, packet_size> buffer;
    iovec io{buffer.data(), buffer.size()};
    alignas(cmsghdr) char ctrl[CMSG_SPACE(4 * sizeof(int))]{};
    msghdr msg{};
    msg.msg_iov = &io;
    msg.msg_iovlen = 1;
    msg.msg_control = ctrl;
    msg.msg_controllen = sizeof(ctrl);
    int n = recvmsg(fd, &msg, MSG_CMSG_CLOEXEC | (nonblocking ? MSG_DONTWAIT : 0));
    if (n < 0 && nonblocking && (errno == EAGAIN || errno == EWOULDBLOCK)) return {};
    checked(n, "recvmsg");
    Packet packet;
    for (auto *c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c)) {
        if (c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS) continue;
        auto count = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
        for (size_t i = 0; i < count; ++i) {
            int received;
            std::memcpy(&received, CMSG_DATA(c) + i * sizeof(int), sizeof(int));
            packet.fds.emplace_back(received);
        }
    }
    require(n && !(msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)), "연결 종료 또는 잘린 메시지");
    packet.body.assign(buffer.data(), n);
    require(packet.body.find('\0') == std::string::npos, "잘못된 메시지");
    return packet;
}
std::string receive_text(int fd) {
    auto packet = receive(fd);
    require(packet->fds.empty(), "예상치 않은 파일 디스크립터");
    return packet->body;
}
void finish(int fd, const std::string &result) noexcept {
    try {
        timeout(fd, 250000);
        send_packet(fd, result.substr(0, packet_size));
        shutdown(fd, SHUT_WR);
        const auto end = Clock::now() + 500ms;
        std::array<char, packet_size> discard;
        while (Clock::now() < end) {
            auto left = std::chrono::duration_cast<std::chrono::milliseconds>(end - Clock::now());
            pollfd pfd{fd, POLLIN, 0};
            if (poll(&pfd, 1, std::max(1L, long(left.count()))) <= 0 ||
                recv(fd, discard.data(), discard.size(), MSG_DONTWAIT) <= 0) break;
        }
    } catch (const std::exception &) {}
}
std::string hex(const unsigned char *bytes, size_t count) {
    std::string s;
    constexpr char chars[] = "0123456789abcdef";
    for (size_t i = 0; i < count; ++i) {
        s += chars[bytes[i] >> 4];
        s += chars[bytes[i] & 15];
    }
    return s;
}
std::string nonce() {
    unsigned char bytes[16];
    require(getrandom(bytes, sizeof(bytes), 0) == sizeof(bytes), "난수 생성 실패");
    return hex(bytes, sizeof(bytes));
}
std::string digest(const fs::path &path) {
    std::ifstream input(path, std::ios::binary);
    require(input.is_open(), "파일 열기 실패: " + path.string());
    auto hash = std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)>(EVP_MD_CTX_new(), &EVP_MD_CTX_free);
    require(hash && EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr) == 1, "SHA256 초기화 실패");
    std::array<char, 65536> chunk;
    while (input.read(chunk.data(), chunk.size()) || input.gcount() > 0)
        require(EVP_DigestUpdate(hash.get(), chunk.data(), input.gcount()) == 1, "SHA256 읽기 실패");
    require(input.eof() && !input.bad(), "파일 읽기 실패: " + path.string());
    unsigned char bytes[EVP_MAX_MD_SIZE];
    unsigned len = 0;
    require(EVP_DigestFinal_ex(hash.get(), bytes, &len) == 1 && len == 32, "SHA256 계산 실패");
    return hex(bytes, len);
}
std::string read_file(const fs::path &p) {
    std::ifstream in(p, std::ios::binary);
    require(in.is_open(), "파일 열기 실패: " + p.string());
    std::ostringstream bytes;
    bytes << in.rdbuf();
    require(!in.bad(), "파일 읽기 실패: " + p.string());
    return bytes.str();
}
struct Pins {
    fs::path root = fs::current_path();
    fs::path manifest = root / "fr_native.sha256";
    std::string contents = read_file(manifest);
    std::map<std::string, std::string> files;
    Pins() {
        std::istringstream lines(contents);
        std::string row;
        while (std::getline(lines, row)) {
            require(row.size() > 66 && row.substr(64,2) == "  ", "잘못된 SHA256 목록");
            auto hash = row.substr(0,64), name = row.substr(66);
            require(hash.find_first_not_of("0123456789abcdef") == std::string::npos &&
                name != "." && name != ".." && name != "fr_native.sha256" &&
                name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.") == std::string::npos &&
                files.emplace(name, hash).second, "잘못된 SHA256 항목");
        }
        for (auto name : {"fr_native","plan.bin","plan.npz","scene.json","command.npz","collision.npz"})
            require(files.count(name), std::string("지문 누락: ") + name);
        require(fs::equivalent("/proc/self/exe", root / "fr_native"), "실행 파일 위치 불일치");
        verify();
    }
    void verify() const {
        require(read_file(manifest) == contents, "배포 파일 지문 목록 변경");
        for (const auto &[name, expected] : files)
            require(digest(root / name) == expected, "배포 파일 변경: " + name);
    }
    void verify_run(const fs::path &out) const {
        verify();
        for (auto name : {"plan.npz", "scene.json"})
            require(digest(out / name) == files.at(name), std::string("실행 사본 변경: ") + name);
    }
};
struct LockId {
    struct stat id{};
    LockId() {
        checked(lstat(motion_lock.c_str(), &id), "동작 잠금");
        require(S_ISREG(id.st_mode) && id.st_uid == getuid(), "잘못된 동작 잠금");
    }
    bool matches(int fd) const {
        struct stat st{};
        return fstat(fd, &st) == 0 && st.st_dev == id.st_dev && st.st_ino == id.st_ino;
    }
};
int inherited_lock() {
    LockId id;
    for (int fd : {9, 3}) if (id.matches(fd)) return fd;
    for (const auto &entry : fs::directory_iterator("/proc/self/fd")) {
        int fd = int(number(entry.path().filename().string()));
        if (id.matches(fd)) return fd;
    }
    throw Error("fr 래퍼의 동작 잠금이 필요해");
}
void check_request_time(const fs::path &out) {
    std::istringstream stream(read_file(out / "request.time"));
    double stamp = 0;
    require(bool(stream >> stamp), "잘못된 입력 시간");
    stream >> std::ws;
    double now = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    require(stream.eof() && std::isfinite(stamp) && now >= stamp && now - stamp <= 3.0, "전진 입력 만료");
}
void run_request(int fd, Packet &request, const Pins &pins, ArmExecutor &arm) {
    auto split = request.body.find(' ', 4);
    require(request.body.rfind("RUN ", 0) == 0 && split != std::string::npos && request.fds.size() == 1, "잘못된 실행 요청");
    auto stamp = number(request.body.substr(4, split - 4));
    require(fresh(stamp), "실행 요청 만료");
    require(LockId().matches(request.fds[0].n), "잘못된 동작 잠금");
    checked(flock(request.fds[0].n, LOCK_EX | LOCK_NB), "동작 잠금 확보 실패");
    fs::path out = request.body.substr(split + 1);
    require(out == fs::canonical(out) && out.parent_path() == fs::canonical(env_path("HOME") / "api_grasp/runs") &&
        out.filename().string().rfind("forward-", 0) == 0, "잘못된 실행 경로");
    private_directory(out);

    auto prefix = "GO " + nonce() + " ";
    send_packet(fd, "READY " + prefix.substr(3,32));
    auto go = receive_text(fd);
    require(go.rfind(prefix, 0) == 0, "실행 확인 실패");
    auto last = number(go.substr(prefix.size()));
    require(fresh(stamp) && fresh(last) && last >= stamp, "실행 확인 만료");
    pins.verify_run(out);
    require(!fs::exists(out/"STOP"), "이미 종료한 실행");
    check_request_time(out);
    require(fresh(stamp), "실행 요청 만료");
    bool connected = true;
    auto alive = [&]() {
        if (!connected || stopping) return false;
        try {
            for (int count = 0; count < 64; ++count) {
                auto beat = receive(fd, true);
                if (!beat) return connected = fresh(last);
                require(beat->fds.empty() && beat->body.rfind("BEAT ", 0) == 0, "잘못된 연결");
                auto tick = number(beat->body.substr(5));
                require(tick >= last && tick <= now_ns() && tick - last <= second, "연결 만료");
                last = tick;
            }
        } catch (const std::exception &) {}
        return connected = false;
    };
    require(alive(), "실행 전 연결 종료");
    Fd claim(checked(open((out / ".fr-claimed").c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | O_EXCL, 0600), "실행 요청 중복"));
    auto report = [fd](const std::string &line) {
        auto message = "INFO " + line.substr(0, packet_size - 5);
        send(fd, message.data(), message.size(), MSG_DONTWAIT | MSG_NOSIGNAL);
    };
    bool success = false;
    try {
        success = arm.run(out, alive, report);
        if (arm.unresolved_motion()) throw Error("정지 확인 실패");
    } catch (const std::exception &e) {
        if (!arm.unresolved_motion()) throw;
        finish(fd, "ERR 팔 정지 확인 실패. 동작 잠금 유지 중");
        std::cerr << "팔 정지 미확인 " << out << " " << e.what() << std::endl;
        while (true) std::this_thread::sleep_for(60s);
    }
    finish(fd, success ? "OK" : "ERR 전진 중단. 실행 기록을 확인해.");
}
void handle(int fd, const Pins &pins, ArmExecutor &arm) {
    timeout(fd, 1000000);
    peer(fd);
    auto request = receive(fd);
    if (request->body == "STATUS" && request->fds.empty()) finish(fd, "OK ready");
    else run_request(fd, *request, pins, arm);
}
void server_loop(const fs::path &dir, const Pins &pins, ArmExecutor &arm) {
    auto path = dir / "pa18-fr.sock";
    auto addr = address(path);
    Fd listener(checked(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0), "socket"));
    fs::remove(path);
    checked(bind(listener.n, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)), "bind");
    struct RemoveSocket {
        fs::path path;
        ~RemoveSocket() { std::error_code ec; fs::remove(path, ec); }
    } remove{path};
    checked(chmod(path.c_str(), 0600), "chmod");
    checked(listen(listener.n, 8), "listen");
    std::mutex mu;
    std::condition_variable ready;
    std::optional<Fd> pending;
    std::atomic_bool busy{false}, done{false};
    std::thread acceptor([&] {
        try {
            while (!stopping && !done) {
                pollfd pfd{listener.n, POLLIN, 0};
                int polled = poll(&pfd, 1, 50);
                if (polled < 0 && errno == EINTR) continue;
                if (checked(polled, "poll listener") == 0) continue;
                int client = accept4(listener.n, nullptr, nullptr, SOCK_CLOEXEC);
                if (client < 0 && (errno == EINTR || errno == EAGAIN || errno == ECONNABORTED)) continue;
                Fd connection(checked(client, "accept4"));
                if (busy.exchange(true)) {
                    try {
                        timeout(client, 100000);
                        receive(client);
                        send_packet(client, "ERR 다른 요청 처리 중");
                    } catch (const std::exception &) {}
                } else {
                    std::lock_guard<std::mutex> lock(mu);
                    pending.emplace(std::move(connection));
                    ready.notify_one();
                }
            }
        } catch (const std::exception &e) {
            std::cerr << e.what() << std::endl;
            done = true;
            ready.notify_one();
        }
    });
    auto join = [&] { done = true; acceptor.join(); };
    try {
        while (!stopping && !done) {
            std::optional<Fd> client;
            {
                std::unique_lock<std::mutex> lock(mu);
                ready.wait_for(lock, 10ms, [&] { return bool(pending) || done; });
                if (pending) {
                    client.emplace(std::move(*pending));
                    pending.reset();
                }
            }
            if (!client) {
                arm.idle();
                continue;
            }
            try { handle(client->n, pins, arm); }
            catch (const std::exception &e) { finish(client->n, "ERR " + std::string(e.what())); }
            client.reset();
            busy = false;
        }
    } catch (...) { join(); throw; }
    const bool failed = done;
    join();
    require(!failed, "소켓 접수 스레드 중단");
}
void serve() {
    auto dir = runtime();
    Fd singleton(checked(open((dir / "pa18-fr.service.lock").c_str(), O_WRONLY | O_NOFOLLOW | O_CREAT | O_CLOEXEC, 0600), "open singleton"));
    checked(flock(singleton.n, LOCK_EX | LOCK_NB), "서버 이미 실행 중");
    for (int sig : {SIGTERM, SIGINT, SIGHUP}) std::signal(sig, stop);
    Pins pins;
    rclcpp::init(0, nullptr, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
    try {
        ArmExecutor arm;
        pins.verify();
        server_loop(dir, pins, arm);
    } catch (...) { rclcpp::shutdown(); throw; }
    rclcpp::shutdown();
}
std::string wait_result(int fd) {
    auto next = Clock::now() + 120ms;
    bool draining = false;
    while (true) {
        pollfd pfd{fd, POLLIN, 0};
        auto left = std::chrono::ceil<std::chrono::milliseconds>(next - Clock::now()).count();
        if (checked(poll(&pfd, 1, std::max(0L, long(left))), "poll") > 0) {
            auto text = receive_text(fd);
            if (text.rfind("INFO ", 0) != 0) return text;
            std::cout << text.substr(5) << std::endl;
        }
        if (Clock::now() >= next) {
            require(!draining, "종료 응답 대기 만료");
            try { send_packet(fd, "BEAT " + std::to_string(now_ns())); }
            catch (const std::system_error &) { draining = true; }
            next = Clock::now() + (draining ? 500ms : 120ms);
        }
    }
}
int client(const char *out) {
    for (int sig : {SIGTERM, SIGINT, SIGHUP}) std::signal(sig, exit_client);
    auto addr = address(runtime() / "pa18-fr.sock");
    Fd conn(checked(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0), "socket"));
    timeout(conn.n, 1000000);
    // Check the wrapper before opening a connection so an invalid CLI cannot occupy the server.
    int lock = out ? inherited_lock() : -1;
    checked(connect(conn.n, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)), "connect");
    peer(conn.n);
    auto stamp = now_ns();
    if (out) send_packet(conn.n, "RUN " + std::to_string(stamp) + " " + out, lock);
    else send_packet(conn.n, "STATUS");
    auto text = receive_text(conn.n);
    if (out && text.rfind("READY ", 0) == 0) {
        require(fresh(stamp) && text.size() == 38, "실행 확인 만료");
        send_packet(conn.n, "GO " + text.substr(6) + " " + std::to_string(now_ns()));
        text = wait_result(conn.n);
    }
    shutdown(conn.n, SHUT_WR);
    std::cout << text << std::endl;
    return (text == "OK" || text == "OK ready") ? 0 : 1;
}
}  // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "serve") { serve(); return 0; }
        if (argc == 2 && std::string(argv[1]) == "status") return client(nullptr);
        if (argc == 3 && std::string(argv[1]) == "run") return client(argv[2]);
        throw Error("사용법: fr_native serve | status | run OUTDIR");
    } catch (const std::exception &e) {
        std::cerr << "전진 서비스: " << e.what() << std::endl;
        return 1;
    }
}
