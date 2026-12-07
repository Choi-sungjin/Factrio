// 집기 에피소드 RAG 저장소: 시도·성공·투입마다 기록 한 줄을 grasp_rag_index.jsonl에 덧붙이고,
// 같은 기록을 로컬 SQLite(grasp_rag.db: 구조화 표 grasp + FTS5 전문 검색 grasp_fts + 특징 벡터 vec)에 넣는다.
// 표 구조는 learning/brain/grasp_rag.py와 같다(PC 두뇌 서버의 /v1/rag/retrieve가 같은 형식을 읽는다).
#pragma once

#include <mutex>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

struct sqlite3;

namespace factrio_brain_mission
{

class GraspRagStore
{
public:
  GraspRagStore() = default;
  GraspRagStore(const GraspRagStore &) = delete;
  GraspRagStore & operator=(const GraspRagStore &) = delete;
  ~GraspRagStore();

  // dir 아래 grasp_rag_index.jsonl, grasp_rag.db, keyframes/ 를 만든다.
  bool open(const std::string & dir, std::string * error = nullptr);
  bool is_open() const {return db_ != nullptr;}
  const std::string & dir() const {return dir_;}
  std::string keyframe_path(const std::string & episode_id) const;

  // JSONL에 덧붙이고 SQLite에 넣는다(episode_id가 같으면 덮어씀).
  bool add(const nlohmann::json & record, std::string * error = nullptr);
  int count();

  // 검색용 특징 벡터·전문 검색 문장(파이썬 grasp_rag.py와 같은 정의)
  static std::vector<double> features(const nlohmann::json & r);
  static std::string fts_text(const nlohmann::json & r);

private:
  std::mutex mu_;
  sqlite3 * db_ = nullptr;
  std::string dir_;
};

}  // namespace factrio_brain_mission
