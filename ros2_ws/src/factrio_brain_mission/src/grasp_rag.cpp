#include "factrio_brain_mission/grasp_rag.hpp"

#include <sqlite3.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace factrio_brain_mission
{
namespace
{

const char * kSchema =
  "PRAGMA journal_mode=WAL;"
  "CREATE TABLE IF NOT EXISTS grasp ("
  " episode_id TEXT PRIMARY KEY, ts TEXT, instruction TEXT, target_kind TEXT, pose_type TEXT,"
  " grasp_result TEXT, matched_bin_tag INTEGER, attempts INTEGER, estops INTEGER, arm_mode TEXT,"
  " bag_uri TEXT, t_start_ns INTEGER, t_end_ns INTEGER, wrist_image_path TEXT, dry_run INTEGER,"
  " vec TEXT, record TEXT);"
  "CREATE INDEX IF NOT EXISTS grasp_kind ON grasp(target_kind, pose_type, grasp_result);"
  "CREATE VIRTUAL TABLE IF NOT EXISTS grasp_fts USING fts5(episode_id UNINDEXED, text);";

std::string str(const nlohmann::json & r, const char * k)
{
  const auto it = r.find(k);
  if (it == r.end() || it->is_null()) {return {};}
  return it->is_string() ? it->get<std::string>() : it->dump();
}

int64_t num(const nlohmann::json & r, const char * k, int64_t def = 0)
{
  const auto it = r.find(k);
  return (it != r.end() && it->is_number()) ? it->get<int64_t>() : def;
}

}  // namespace

GraspRagStore::~GraspRagStore()
{
  if (db_) {sqlite3_close(db_);}
}

bool GraspRagStore::open(const std::string & dir, std::string * error)
{
  std::lock_guard<std::mutex> l(mu_);
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::create_directories(fs::path(dir) / "keyframes", ec);
  if (ec) {if (error) {*error = "폴더를 만들 수 없음: " + dir;} return false;}
  dir_ = dir;
  if (sqlite3_open((fs::path(dir) / "grasp_rag.db").c_str(), &db_) != SQLITE_OK) {
    if (error) {*error = sqlite3_errmsg(db_);}
    sqlite3_close(db_);
    db_ = nullptr;
    return false;
  }
  sqlite3_busy_timeout(db_, 2000);
  char * msg = nullptr;
  if (sqlite3_exec(db_, kSchema, nullptr, nullptr, &msg) != SQLITE_OK) {
    if (error) {*error = msg ? msg : "schema";}
    sqlite3_free(msg);
    return false;
  }
  return true;
}

std::string GraspRagStore::keyframe_path(const std::string & episode_id) const
{
  return (std::filesystem::path(dir_) / "keyframes" / (episode_id + ".jpg")).string();
}

std::vector<double> GraspRagStore::features(const nlohmann::json & r)
{
  const std::string kind = str(r, "target_kind"), pose = str(r, "pose_type");
  std::vector<double> v{kind == "can" ? 1.0 : 0.0, kind == "bottle" ? 1.0 : 0.0, kind == "carton" ? 1.0 : 0.0,
    pose == "lying" ? 1.0 : 0.0};
  // 긴 축과 접근 방향 사이 각(누운 물체, 180° 대칭이라 두 배 각)
  const double rel = r.value("axis_rel_rad", 0.0);
  v.push_back(pose == "lying" ? std::cos(2 * rel) : 0.0);
  v.push_back(pose == "lying" ? std::sin(2 * rel) : 0.0);
  const auto a = r.value("approach_base_xyzyaw", nlohmann::json::array());
  const double ax = a.size() > 0 ? a[0].get<double>() : 0.0, ay = a.size() > 1 ? a[1].get<double>() : 0.0;
  const double az = a.size() > 2 ? a[2].get<double>() : 0.0;
  v.push_back(ax / 0.3);
  v.push_back(ay / 0.1);
  v.push_back(az / 0.1);
  v.push_back(r.value("height_m", 0.0) / 0.2);
  return v;
}

std::string GraspRagStore::fts_text(const nlohmann::json & r)
{
  std::ostringstream s;
  s << str(r, "target_kind") << ' ' << str(r, "pose_type") << ' ' << str(r, "grasp_result") << ' ' << str(r, "arm_mode")
    << " bin" << num(r, "matched_bin_tag") << " attempts" << num(r, "attempts") << ' ' << str(r, "instruction")
    << (r.value("dry_run", false) ? " dry_run" : " real") << ' ' << str(r, "source");
  return s.str();
}

bool GraspRagStore::add(const nlohmann::json & r, std::string * error)
{
  std::lock_guard<std::mutex> l(mu_);
  if (!db_) {if (error) {*error = "DB가 열리지 않음";} return false;}
  {
    std::ofstream f(std::filesystem::path(dir_) / "grasp_rag_index.jsonl", std::ios::app);
    f << r.dump() << '\n';
    if (!f) {if (error) {*error = "JSONL 쓰기 실패";} return false;}
  }
  const auto vec = features(r);
  const auto w = r.value("grasp_window_ns", nlohmann::json::array());
  sqlite3_stmt * st = nullptr;
  const char * sql =
    "INSERT OR REPLACE INTO grasp(episode_id, ts, instruction, target_kind, pose_type, grasp_result, matched_bin_tag,"
    " attempts, estops, arm_mode, bag_uri, t_start_ns, t_end_ns, wrist_image_path, dry_run, vec, record)"
    " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)";
  if (sqlite3_prepare_v2(db_, sql, -1, &st, nullptr) != SQLITE_OK) {if (error) {*error = sqlite3_errmsg(db_);} return false;}
  const std::string id = str(r, "episode_id");
  const std::string fields[] = {id, str(r, "timestamp"), str(r, "instruction"), str(r, "target_kind"), str(r, "pose_type"),
    str(r, "grasp_result")};
  for (int k = 0; k < 6; ++k) {sqlite3_bind_text(st, k + 1, fields[k].c_str(), -1, SQLITE_TRANSIENT);}
  sqlite3_bind_int64(st, 7, num(r, "matched_bin_tag"));
  sqlite3_bind_int64(st, 8, num(r, "attempts"));
  sqlite3_bind_int64(st, 9, num(r, "estops"));
  const std::string arm = str(r, "arm_mode"), bag = str(r, "bag_uri"), img = str(r, "wrist_image_path");
  sqlite3_bind_text(st, 10, arm.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_text(st, 11, bag.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_int64(st, 12, w.size() > 0 && w[0].is_number() ? w[0].get<int64_t>() : 0);
  sqlite3_bind_int64(st, 13, w.size() > 1 && w[1].is_number() ? w[1].get<int64_t>() : 0);
  sqlite3_bind_text(st, 14, img.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_int(st, 15, r.value("dry_run", false) ? 1 : 0);
  const std::string vj = nlohmann::json(vec).dump(), rec = r.dump();
  sqlite3_bind_text(st, 16, vj.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_text(st, 17, rec.c_str(), -1, SQLITE_TRANSIENT);
  bool ok = sqlite3_step(st) == SQLITE_DONE;
  sqlite3_finalize(st);
  if (!ok) {if (error) {*error = sqlite3_errmsg(db_);} return false;}
  // FTS: 같은 id는 지우고 다시
  sqlite3_stmt * del = nullptr;
  sqlite3_prepare_v2(db_, "DELETE FROM grasp_fts WHERE episode_id = ?", -1, &del, nullptr);
  sqlite3_bind_text(del, 1, id.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_step(del);
  sqlite3_finalize(del);
  sqlite3_stmt * ins = nullptr;
  sqlite3_prepare_v2(db_, "INSERT INTO grasp_fts(episode_id, text) VALUES(?, ?)", -1, &ins, nullptr);
  const std::string text = fts_text(r);
  sqlite3_bind_text(ins, 1, id.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_text(ins, 2, text.c_str(), -1, SQLITE_TRANSIENT);
  ok = sqlite3_step(ins) == SQLITE_DONE;
  sqlite3_finalize(ins);
  if (!ok && error) {*error = sqlite3_errmsg(db_);}
  return ok;
}

int GraspRagStore::count()
{
  std::lock_guard<std::mutex> l(mu_);
  if (!db_) {return 0;}
  sqlite3_stmt * st = nullptr;
  int n = 0;
  if (sqlite3_prepare_v2(db_, "SELECT COUNT(*) FROM grasp", -1, &st, nullptr) == SQLITE_OK && sqlite3_step(st) == SQLITE_ROW) {
    n = sqlite3_column_int(st, 0);
  }
  sqlite3_finalize(st);
  return n;
}

}  // namespace factrio_brain_mission
