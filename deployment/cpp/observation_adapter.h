#ifndef AVID_DEPLOYMENT_CPP_OBSERVATION_ADAPTER_H
#define AVID_DEPLOYMENT_CPP_OBSERVATION_ADAPTER_H

#include "deployment/cpp/model_loader.h"
#include <string>

namespace avid {
namespace deployment {

constexpr double R2D2_POSTERIOR_VAR_EPS = 1.0e-8;

struct Layer3PosteriorInputV2 {
    double posterior_mean_21[21]{};
    double posterior_var_21[21]{};
    double hist_x_16[16]{};
    double hist_z_16[16]{};
    double syndrome_density_x = 0.0;
    double syndrome_density_z = 0.0;
    double adjacent_coactivation_x = 0.0;
    double adjacent_coactivation_z = 0.0;
    double posterior_innovation_l2 = 0.0;
    double burst_score = 0.0;
    double estimator_residual_tvd = 0.0;
    double decoder_config_age_norm = 0.0;
};

/**
 * Validate a serialized 82-element V2 observation contract:
 *  - [0:21]  posterior means in [0.0, 0.49] (with 1e-9 numerical tolerance)
 *  - [21:42] log(sigma^2 + 1e-8) in [-18.5, 0.0] (with 1e-6 numerical tolerance)
 *  - [42:58] X-check 16-state histogram >= 0, sum == 1.0
 *  - [58:74] Z-check 16-state histogram >= 0, sum == 1.0
 *  - [74:82] finite telemetry in [0.0, 5.0] at index 78 (posterior_innovation_l2)
 *            and [0.0, 1.0] at indices 74..77, 79..81 (with 1e-9 numerical tolerance)
 */
bool validate_observation_v2(
    const double obs82[R2D2_INPUT_DIM],
    std::string* err_msg = nullptr);

/**
 * Serialize a Layer 3 posterior + syndrome summary struct into the 82-element R2D2 V2 observation,
 * clamping posterior means to [0.0, 0.49], log-variances to [-18.5, 0.0], index 78 to [0.0, 5.0],
 * and all other telemetry features to [0.0, 1.0] prior to contract validation.
 */
bool serialize_layer3_to_observation_v2(
    const Layer3PosteriorInputV2& input,
    double out_obs82[R2D2_INPUT_DIM],
    std::string* err_msg = nullptr);

}  // namespace deployment
}  // namespace avid

#endif  // AVID_DEPLOYMENT_CPP_OBSERVATION_ADAPTER_H
