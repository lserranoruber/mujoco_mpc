// Copyright 2022 DeepMind Technologies Limited
// Adapted for exo tracking

#include "mjpc/tasks/exo/tracking/tracking.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <string>
#include <tuple>

#include <mujoco/mujoco.h>
#include "mjpc/utilities.h"

namespace {
// compute interpolation between mocap frames
std::tuple<int, int, double, double> ComputeInterpolationValues(double index,
                                                                int max_index) {
  int index_0 = std::floor(std::clamp(index, 0.0, (double)max_index));
  int index_1 = std::min(index_0 + 1, max_index);

  double weight_1 = std::clamp(index, 0.0, (double)max_index) - index_0;
  double weight_0 = 1.0 - weight_1;

  return {index_0, index_1, weight_0, weight_1};
}

// Hardcoded fps for keyframes (reuse same constant as humanoid tasks)
constexpr double kFps = 30.0;

// Names of exo bodies/sites to track (must match names in exo.xml)
const std::array<std::string, 2> body_names = {
    "backpack",
    "pos_L_HFE",  // hip/front upper leg site
    // "pos_R_HFE",
    // "pos_L_KFE",
    // "pos_R_KFE",
    // "pos_L_foot",
    // "pos_R_foot",
};

}  // namespace

namespace mjpc::exo {

std::string Tracking::XmlPath() const { return GetModelPath("exo/tracking/task.xml"); }
std::string Tracking::Name() const { return "Exo Track"; }

Tracking::~Tracking() = default;
Tracking::ResidualFn::~ResidualFn() = default;

void Tracking::ResidualFn::Residual(const mjModel *model, const mjData *data,
                                    double *residual) const {

  // ------ get mocap frames ------ //
  // get motion indices based on model keyframes (single motion)
  double current_index = (data->time - reference_time_) * kFps;
  int last_key_index = 0;
  if (model->nkey > 0) last_key_index = model->nkey - 1;

  // Positions:
  // We interpolate linearly between two consecutive key frames in order to
  // provide smoother signal for tracking.
  int key_index_0, key_index_1;
  double weight_0, weight_1;
  std::tie(key_index_0, key_index_1, weight_0, weight_1) =
      ComputeInterpolationValues(current_index, last_key_index);

  // ----- residual ----- //
  int counter = 0;

  // ----- joint velocity ----- //
  if (model->nv > 6) {
    mju_copy(residual + counter, data->qvel + 6, model->nv - 6);
    counter += model->nv - 6;
  }

  // ----- action ----- //
  mju_copy(&residual[counter], data->ctrl, model->nu);
  counter += model->nu;

  // ----- position ----- //
  // helper to compute interpolated mocap/body positions from key frames
  auto get_body_mpos = [&](const std::string &body_name, double result[3]) {
    std::string mocap_body_name = "mocap[" + body_name + "]";
    int mocap_body_id = mj_name2id(model, mjOBJ_BODY, mocap_body_name.c_str());
    assert(0 <= mocap_body_id);
    int body_mocapid = model->body_mocapid[mocap_body_id];
    assert(0 <= body_mocapid);

    // current frame
    mju_scl3(
        result,
        model->key_mpos + model->nmocap * 3 * key_index_0 + 3 * body_mocapid,
        weight_0);

    // next frame
    mju_addToScl3(
        result,
        model->key_mpos + model->nmocap * 3 * key_index_1 + 3 * body_mocapid,
        weight_1);
  };

  auto get_body_sensor_pos = [&](const std::string &body_name, double result[3]) {
    std::string pos_sensor_name = "tracking_pos[" + body_name + "]";
    double *sensor_pos = SensorByName(model, data, pos_sensor_name.c_str());
    // if (sensor_pos == nullptr) {
    //   result[0] = result[1] = result[2] = 0.0;
    // } else {
      mju_copy3(result, sensor_pos);
    // }
  };

  // compute marker and sensor averages
  double avg_mpos[3] = {0};
  double avg_sensor_pos[3] = {0};
  int num_body = 0;
  for (const auto &body_name : body_names) {
    double body_mpos[3];
    double body_sensor_pos[3];
    get_body_mpos(body_name, body_mpos);
    mju_addTo3(avg_mpos, body_mpos);
    get_body_sensor_pos(body_name, body_sensor_pos);
    mju_addTo3(avg_sensor_pos, body_sensor_pos);
    num_body++;
  }
  if (num_body > 0) {
    mju_scl3(avg_mpos, avg_mpos, 1.0 / num_body);
    mju_scl3(avg_sensor_pos, avg_sensor_pos, 1.0 / num_body);
  }

  // residual for averages
  mju_sub3(&residual[counter], avg_mpos, avg_sensor_pos);
  counter += 3;

  // residual per body in body_names
  for (const auto &body_name : body_names) {
    double body_mpos[3];
    get_body_mpos(body_name, body_mpos);

    // current position
    double body_sensor_pos[3];
    get_body_sensor_pos(body_name, body_sensor_pos);

    mju_subFrom3(body_mpos, avg_mpos);
    mju_subFrom3(body_sensor_pos, avg_sensor_pos);

    mju_sub3(&residual[counter], body_mpos, body_sensor_pos);

    counter += 3;
  }

  // ----- velocity ----- //
  for (const auto &body_name : body_names) {
    std::string mocap_body_name = "mocap[" + body_name + "]";
    std::string linvel_sensor_name = "tracking_linvel[" + body_name + "]";
    int mocap_body_id = mj_name2id(model, mjOBJ_BODY, mocap_body_name.c_str());
    assert(0 <= mocap_body_id);
    int body_mocapid = model->body_mocapid[mocap_body_id];
    assert(0 <= body_mocapid);

    // compute finite-difference velocity
    mju_copy3(
        &residual[counter],
        model->key_mpos + model->nmocap * 3 * key_index_1 + 3 * body_mocapid);
    mju_subFrom3(
        &residual[counter],
        model->key_mpos + model->nmocap * 3 * key_index_0 + 3 * body_mocapid);
    mju_scl3(&residual[counter], &residual[counter], kFps);

    // subtract current velocity
    double *sensor_linvel = SensorByName(model, data, linvel_sensor_name.c_str());
    if (sensor_linvel == nullptr) {
      // if missing, zero the residual component
      residual[counter + 0] = 0.0;
      residual[counter + 1] = 0.0;
      residual[counter + 2] = 0.0;
    } else {
      mju_subFrom3(&residual[counter], sensor_linvel);
    }

    counter += 3;
  }

  CheckSensorDim(model, counter);
}

// --------------------- Transition for exo task -------------------------
//   Set `data->mocap_pos` based on `data->time` to move the mocap sites.
//   Linearly interpolate between two consecutive key frames in order to
//   provide smoother signal for tracking.
// ----------------------------------------------------------------------
void Tracking::TransitionLocked(mjModel *model, mjData *d) {
  // if keyframes exist, ensure mocap positions are set to interpolated values
  int last_key_index = 0;
  if (model->nkey > 0) last_key_index = model->nkey - 1;

  // check for motion switch and initialize reference time/state
  if (model->nkey > 0) {
    int start = 0;  // single motion assumed, starts at 0
    if (residual_.current_mode_ != mode || d->time == 0.0) {
      residual_.current_mode_ = mode;       // set motion id
      residual_.reference_time_ = d->time;  // set reference time

      // set initial state from first keyframe
      mju_copy(d->qpos, model->key_qpos + model->nq * start, model->nq);
      mju_copy(d->qvel, model->key_qvel + model->nv * start, model->nv);
    }
  } else {
    // no keyframes, ensure reference time is set at start
    if (d->time == 0.0) residual_.reference_time_ = d->time;
  }

  double current_index = (d->time - residual_.reference_time_) * kFps;
  int key_index_0, key_index_1;
  double weight_0, weight_1;
  std::tie(key_index_0, key_index_1, weight_0, weight_1) =
      ComputeInterpolationValues(current_index, last_key_index);

  mj_markStack(d);

  mjtNum *mocap_pos_0 = mj_stackAllocNum(d, 3 * model->nmocap);
  mjtNum *mocap_pos_1 = mj_stackAllocNum(d, 3 * model->nmocap);

  // Compute interpolated frame.
  mju_scl(mocap_pos_0, model->key_mpos + model->nmocap * 3 * key_index_0,
          weight_0, model->nmocap * 3);

  mju_scl(mocap_pos_1, model->key_mpos + model->nmocap * 3 * key_index_1,
          weight_1, model->nmocap * 3);

  mju_copy(d->mocap_pos, mocap_pos_0, model->nmocap * 3);
  mju_addTo(d->mocap_pos, mocap_pos_1, model->nmocap * 3);

  mj_freeStack(d);
}

}  // namespace mjpc::exo
