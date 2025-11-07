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
// std::tuple<int, int, double, double> ComputeInterpolationValues(double index,
//                                                                 int max_index) {
//   int index_0 = std::floor(std::clamp(index, 0.0, (double)max_index));
//   int index_1 = std::min(index_0 + 1, max_index);

//   double weight_1 = std::clamp(index, 0.0, (double)max_index) - index_0;
//   double weight_0 = 1.0 - weight_1;

//   return {index_0, index_1, weight_0, weight_1};
// }

// Hardcoded fps for keyframes (reuse same constant as humanoid tasks)
constexpr double kFps = 30.0;

// // Names of exo bodies/sites to track (must match names in exo.xml)
// const std::array<std::string, 2> body_names = {
//     "backpack",
//     "pos_L_HFE",  // hip/front upper leg site
//     // "pos_R_HFE",
//     // "pos_L_KFE",
//     // "pos_R_KFE",
//     // "pos_L_foot",
//     // "pos_R_foot",
// };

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
  // double current_index = data->time * kFps;
  // std::cout << "frame: " << current_index << std::endl;
  // int prev_key_index = 0;
  // if (model->nkey > 0){
  //   prev_key_index = model->nkey - 1;
  // }


  // Clamp to last keyframe (don't loop, just hold)
  // int last_key_index = model->nkey - 1;
  // if (current_index > last_key_index) {
  //   current_index = last_key_index;
  // }

  // // Loop: when reaching end, wrap back to beginning
  // int last_key_index = model->nkey - 1;
  // current_index = fmod(current_index, last_key_index);

  // std::cout << "current_index: " << current_index << std::endl;
  // // std::cout << "current time: " << data->time << std::endl;
  // // std::cout << "reference_time: " << reference_time_ << std::endl;
  // std::cout << "last key index: " << last_key_index << std::endl;

  // int last_key_time = model->key_time[model->nkey];
  // float ref_time = fmod(data->time, last_key_time);

  // Positions:
  // We interpolate linearly between two consecutive key frames in order to
  // provide smoother signal for tracking.
  int key_index_0, key_index_1;
  double weight_0, weight_1;
  // std::tie(key_index_0, key_index_1, weight_0, weight_1) =
  //     ComputeInterpolationValues(current_index, prev_key_index);

  //interpolate over key TIMES
  for (int i=0; i<model->nkey - 1; i++) {
    double time_0 = model->key_time[i];
    double time_1 = model->key_time[i+1];

    if (data->time >= time_0 && data->time <= time_1) {
      key_index_0 = i;
      key_index_1 = i + 1;

      // Linear interpolation weight. 
      //more importance to one side or the other depending on how close you are to it
      double duration = time_1 - time_0;
      if (duration > 1e-6) {
        weight_1 = (data->time - time_0) / duration;
        weight_0 = 1.0 - weight_1;
      }
      break;
    }
  }

  // If past last keyframe, clamp to last
  if (data->time > model->key_time[model->nkey - 1]) {
    key_index_0 = model->nkey - 1;
    key_index_1 = model->nkey - 1;
    weight_0 = 1.0;
    weight_1 = 0.0;
  }

  // std::tie(key_index_0, key_index_1, weight_0, weight_1);
      // std::cout << "key_index_0: " << key_index_0 << std::endl;
      // std::cout << "key_index_1: " << key_index_1 << std::endl;
      // std::cout << "weight_0: " << weight_0 << std::endl;
      // std::cout << "weight_1: " << weight_1 << std::endl;

  // ----- residual ----- //
  int counter = 0;

  // ----- joint position tracking ------ //
  double target_qpos[10];
  // // std::cout << "nv: " << model->nv << std::endl; //10 degrees of freedom
  // // std::cout << "nq: " << model->nv << std::endl; //10 generalized coordinates


  // // Compute target joint positions by interpolating between keyframes
  for (int i = 0; i < 10; i++) {
    // std::cout << i << std::endl;
    target_qpos[i] = weight_0 * model->key_qpos[key_index_0 * model->nq + i] +
                     weight_1 * model->key_qpos[key_index_1 * model->nq + i];

  }
  // std::cout << "key_qpos: " << model->key_qpos[key_index_0 * model->nq + 9] << std::endl;
  // std::cout << "target_qpos: " << std::endl;
  // for(double& q : target_qpos) {
  //   std::cout << "qpos: " << q << std::endl;
  // } 

  // mju_copy(&residual[counter], target_qpos_err, model->nv);
  // mju_copy(residual + counter, data->qpos, model->nv);
  //mju_sub expects a pointer, so we are giving it the pointer and adding `counter` to point the pointer to the memory address of the current place where it needs to change data? 
  // mju_sub(residual + counter, target_qpos, data->qpos, model->nv)
  mju_sub(residual + counter, target_qpos, data->qpos, model->nv);
  counter += model->nv;
  // std::cout << "residual: " << &residual << std::endl;


  CheckSensorDim(model, counter);
}

  //From mujoco docs:
  //" The transition function is called at every step, 
  // and is meant to allow the task specification to adapt 
  // to the agent's behavior (e.g., moving the target whenever 
  // the agent reaches it). This function should test whether a 
  // transition condition is fulfilled, and at that event it should 
  // mutate the task specification."
  //https://github.com/google-deepmind/mujoco_mpc/blob/main/docs/OVERVIEW.md#task-transitions
// void Tracking::TransitionLocked(mjModel* model, mjData* data) {
//   int last_key_time = model->key_time[model->nkey];
//   residual_.reference_time_ = fmod(data->time, last_key_time);
// }

}  // namespace mjpc::exo
