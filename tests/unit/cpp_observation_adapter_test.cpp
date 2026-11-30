#include "deployment/cpp/observation_adapter.h"

#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <string>

using avid::deployment::Layer3PosteriorInputV2;
using avid::deployment::R2D2_INPUT_DIM;
using avid::deployment::serialize_layer3_to_observation_v2;
using avid::deployment::validate_observation_v2;

int main() {
    Layer3PosteriorInputV2 packet{};
    packet.posterior_mean_21[0] = -0.1;
    packet.posterior_mean_21[20] = 0.7;
    packet.posterior_var_21[20] = 0.01;
    packet.hist_x_16[3] = 1.0;
    packet.hist_z_16[15] = 1.0;
    packet.syndrome_density_x = 1.2;
    packet.syndrome_density_z = 0.25;
    packet.adjacent_coactivation_x = 0.125;
    packet.adjacent_coactivation_z = 0.375;
    packet.posterior_innovation_l2 = 1.5;
    packet.burst_score = -0.5;
    packet.estimator_residual_tvd = 0.625;
    packet.decoder_config_age_norm = 0.875;

    std::array<double, R2D2_INPUT_DIM> obs{};
    std::string error;
    assert(serialize_layer3_to_observation_v2(packet, obs.data(), &error));
    assert(obs[0] == 0.0);
    assert(obs[20] == 0.49);
    assert(std::abs(obs[21] - std::log(1e-8)) < 1e-12);
    assert(std::abs(obs[41] - std::log(0.01000001)) < 1e-12);
    assert(obs[45] == 1.0);
    assert(obs[73] == 1.0);
    const std::array<double, 8> telemetry{1.0, 0.25, 0.125, 0.375, 1.5, 0.0, 0.625, 0.875};
    for (std::size_t i = 0; i < telemetry.size(); ++i) {
        assert(obs[74 + i] == telemetry[i]);
    }

    struct InvalidFeature {
        std::size_t index;
        double value;
        const char* message;
    };
    const InvalidFeature invalid_features[] = {
        {20, 0.495, "Posterior mean"},
        {20, 0.6, "Posterior mean"},
        {41, -20.0, "Posterior log-variance"},
        {41, 0.1, "Posterior log-variance"},
        {42, -0.1, "Negative syndrome histogram"},
        {45, 0.8, "X syndrome histogram"},
        {73, 0.8, "Z syndrome histogram"},
        {74, 1.2, "Telemetry feature exceeds upper bound"},
        {78, 5.5, "Telemetry feature exceeds upper bound"},
        {81, -0.1, "Negative telemetry"},
        {81, std::numeric_limits<double>::infinity(), "Non-finite value"},
    };
    for (const auto& invalid : invalid_features) {
        auto malformed = obs;
        malformed[invalid.index] = invalid.value;
        error.clear();
        assert(!validate_observation_v2(malformed.data(), &error));
        assert(error.find(invalid.message) != std::string::npos);
    }

    assert(!validate_observation_v2(nullptr));
    assert(!serialize_layer3_to_observation_v2(packet, nullptr));
    packet.posterior_var_21[20] = -0.01;
    assert(!serialize_layer3_to_observation_v2(packet, obs.data(), &error));
    assert(error.find("Invalid posterior mean or variance") != std::string::npos);
}
