#pragma once

#include <array>
#include <cmath>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <ament_index_cpp/get_package_share_path.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <moveit/planning_scene/planning_scene.hpp>
#include <moveit_msgs/msg/collision_object.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>
#include <srdfdom/model.h>
#include <urdf_parser/urdf_parser.h>

namespace astra {

class LocalScene {
 public:
  LocalScene() {
    try {
      const std::string urdf_path =
          (ament_index_cpp::get_package_share_path("waffle_description") / "urdf/waffle.urdf").string();
      const std::string srdf_path =
          (ament_index_cpp::get_package_share_path("waffle_bringup") / "config/waffle.srdf").string();
      const auto urdf = urdf::parseURDFFile(urdf_path);
      if (!urdf) {
        error_ = "failed to parse URDF: " + urdf_path;
        return;
      }
      auto srdf = std::make_shared<srdf::Model>();
      if (!srdf->initFile(*urdf, srdf_path) || srdf->getDisabledCollisionPairs().empty()) {
        error_ = "failed to parse SRDF: " + srdf_path;
        return;
      }
      auto model = std::make_shared<moveit::core::RobotModel>(urdf, srdf);
      if (!model->getSRDF()) {
        error_ = "robot model missing SRDF";
        return;
      }
      for (const char* j : {"joint1", "joint2", "joint3", "joint4", "gripper_left_joint", "gripper_right_joint"}) {
        if (!model->hasJointModel(j)) {
          error_ = std::string("robot model missing joint ") + j;
          return;
        }
      }
      if (!model->hasJointModelGroup("arm")) {
        error_ = "robot model missing arm group";
        return;
      }
      for (const char* l : {"wheel_left_link", "wheel_right_link", "caster_back_left_link", "caster_back_right_link"}) {
        if (!model->hasLinkModel(l)) {
          error_ = std::string("robot model missing link ") + l;
          return;
        }
      }
      for (const auto& [name, link] : urdf->links_) {
        if (!link || (!link->collision && link->collision_array.empty())) continue;
        const auto* lm = model->getLinkModel(name);
        if (!lm || lm->getShapes().empty()) {
          error_ = "failed to load collision geometry for " + name;
          return;
        }
      }
      model_ = std::move(model);
    } catch (const std::exception& e) {
      error_ = e.what();
      model_.reset();
    }
  }

  bool Prepare(const std::vector<moveit_msgs::msg::CollisionObject>& world, double finger, std::string& why,
               const std::vector<std::pair<std::string, std::string>>& allowed = {}) {
    scene_.reset();
    if (!model_) {
      why = error_.empty() ? "missing collision model" : error_;
      return false;
    }
    if (!std::isfinite(finger)) {
      why = "non-finite gripper finger position";
      return false;
    }
    const auto& bounds = model_->getJointModel("gripper_left_joint")->getVariableBounds();
    if (!bounds.empty() && bounds[0].position_bounded_ &&
        (finger < bounds[0].min_position_ - 2e-5 || finger > bounds[0].max_position_ + 2e-5)) {
      why = "gripper finger position outside model bounds";
      return false;
    }
    auto scene = std::make_unique<planning_scene::PlanningScene>(model_);
    auto& state = scene->getCurrentStateNonConst();
    state.setToDefaultValues();
    state.setVariablePosition("gripper_left_joint", finger);
    state.setVariablePosition("gripper_right_joint", finger);
    state.update();
    auto& acm = scene->getAllowedCollisionMatrixNonConst();
    for (const char* link : {"wheel_left_link", "wheel_right_link", "caster_back_left_link", "caster_back_right_link"}) {
      acm.setEntry("floor", link, true);
    }
    for (const auto& o : world) {
      if (!ValidObject(o) || !scene->processCollisionObjectMsg(o)) {
        why = "FCL could not place " + (o.id.empty() ? std::string("<unnamed>") : o.id);
        return false;
      }
      const auto placed = scene->getWorld()->getObject(o.id);
      const size_t expected = o.primitives.size() + o.meshes.size() + o.planes.size();
      if (!placed || placed->shapes_.size() != expected) {
        why = "FCL placed incomplete geometry for " + o.id;
        return false;
      }
    }
    for (const auto& [link, object] : allowed) {
      if (!model_->hasLinkModel(link) || !scene->getWorld()->hasObject(object)) {
        why = "FCL allowance names unknown pair " + link + " / " + object;
        return false;
      }
      acm.setEntry(link, object, true);
    }
    scene_ = std::move(scene);
    return true;
  }

  bool Clear(const std::array<double, 4>& q, std::string& why) {
    if (!SetArm(q, why)) return false;
    auto& state = scene_->getCurrentStateNonConst();
    collision_detection::CollisionRequest req;
    req.contacts = true;
    req.max_contacts = 1;
    collision_detection::CollisionResult res;
    scene_->checkCollision(req, res, state);
    if (!res.collision) return true;
    why = "FCL collision";
    if (!res.contacts.empty()) why += " " + res.contacts.begin()->first.first + " / " + res.contacts.begin()->first.second;
    return false;
  }

  std::optional<std::vector<std::pair<std::string, std::string>>> Contacts(const std::array<double, 4>& q,
                                                                          std::string& why) {
    if (!SetArm(q, why)) return std::nullopt;
    auto& state = scene_->getCurrentStateNonConst();
    collision_detection::CollisionRequest req;
    req.contacts = true;
    req.max_contacts = 256;
    req.max_contacts_per_pair = 1;
    collision_detection::CollisionResult res;
    scene_->checkCollision(req, res, state);
    std::vector<std::pair<std::string, std::string>> out;
    for (const auto& [pair, list] : res.contacts) out.push_back(pair);
    if (res.collision && out.empty()) {
      why = "FCL reported a collision without contact pairs";
      return std::nullopt;
    }
    return out;
  }

 private:
  bool SetArm(const std::array<double, 4>& q, std::string& why) {
    if (!scene_) {
      why = "collision scene not prepared";
      return false;
    }
    for (double v : q) {
      if (!std::isfinite(v)) {
        why = "non-finite joint angle";
        return false;
      }
    }
    auto& state = scene_->getCurrentStateNonConst();
    for (size_t i = 0; i < q.size(); ++i) state.setVariablePosition("joint" + std::to_string(i + 1), q[i]);
    state.update();
    if (!state.satisfiesBounds(model_->getJointModelGroup("arm"))) {
      why = "outside robot joint bounds";
      return false;
    }
    return true;
  }

  static bool ValidPose(const geometry_msgs::msg::Pose& p) {
    const auto& t = p.position;
    const auto& q = p.orientation;
    const double n2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    return std::isfinite(t.x) && std::isfinite(t.y) && std::isfinite(t.z) && std::isfinite(q.x) &&
           std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w) && n2 > 1e-12;
  }

  static bool ValidObject(const moveit_msgs::msg::CollisionObject& o) {
    if (o.id.empty() || o.operation != moveit_msgs::msg::CollisionObject::ADD || !ValidPose(o.pose)) return false;
    if (o.primitives.empty() && o.meshes.empty() && o.planes.empty()) return false;
    if (o.primitives.size() != o.primitive_poses.size() || o.meshes.size() != o.mesh_poses.size() ||
        o.planes.size() != o.plane_poses.size()) {
      return false;
    }
    for (size_t i = 0; i < o.primitives.size(); ++i) {
      const auto& prim = o.primitives[i];
      const size_t need = prim.type == shape_msgs::msg::SolidPrimitive::BOX        ? 3
                        : prim.type == shape_msgs::msg::SolidPrimitive::CYLINDER ? 2
                        : prim.type == shape_msgs::msg::SolidPrimitive::SPHERE   ? 1
                        : prim.type == shape_msgs::msg::SolidPrimitive::CONE     ? 2
                                                                                 : 0;
      if (need == 0 || prim.dimensions.size() < need || !ValidPose(o.primitive_poses[i])) return false;
      for (size_t k = 0; k < need; ++k) {
        if (!std::isfinite(prim.dimensions[k]) || prim.dimensions[k] <= 0.0) return false;
      }
    }
    for (const auto& p : o.mesh_poses) {
      if (!ValidPose(p)) return false;
    }
    for (const auto& p : o.plane_poses) {
      if (!ValidPose(p)) return false;
    }
    return true;
  }

  moveit::core::RobotModelPtr model_;
  std::unique_ptr<planning_scene::PlanningScene> scene_;
  std::string error_;
};

}
