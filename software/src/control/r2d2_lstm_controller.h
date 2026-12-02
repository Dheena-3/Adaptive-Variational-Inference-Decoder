/* ===========================================================================
 * r2d2_lstm_controller.h — Trained 64-Unit Dueling LSTM R2D2 Meta-Controller
 * Connects active Layer 3 controller to Layer 2 V2 (82-D syndrome-conditioned
 * R2D2Runtime + observation_adapter), while retaining an opt-in V1 8-D
 * compatibility mode for V1/V2 regression comparisons.
 * =========================================================================*/
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

#include "deployment/cpp/observation_adapter.h"
#include "deployment/cpp/r2d2_runtime.h"

struct AvidR2D2MemoryAudit {
    uint32_t input_dim;
    uint32_t hidden_dim;
    uint32_t output_dim;
    uint32_t lstm_gate_params;
    uint32_t head_params;
    uint32_t total_params;
    uint32_t fp32_bytes;
    uint32_t int8_uncompressed_bytes;
    uint32_t lbfgs_workspace_bytes;
};

struct AvidR2D2ControlDecision {
    int action_id = 0;
    const char* action_name = "STATIC_PRIOR_K3";
    double pair_weight_scale = 0.0;
    uint32_t bp_iterations = 3;
    double temporal_beta = 0.75;
    bool recalibrate = false;
    bool fallback = false;
    double state_value = 0.0;
    double q_values[6] = {0.0};
    double qubit_gains[9] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    int observation_dim = avid::deployment::R2D2_INPUT_DIM;
    int runtime_model_version = 2;
    bool used_v2_controller = true;
    bool valid_observation = false;
};

class AvidR2D2LSTMController {
public:
    static constexpr int INPUT_DIM    = avid::deployment::R2D2_INPUT_DIM;
    static constexpr int V1_INPUT_DIM = avid::deployment::R2D2_V1_INPUT_DIM;
    static constexpr int HIDDEN_DIM   = avid::deployment::R2D2_HIDDEN_DIM;
    static constexpr int OUTPUT_DIM   = 16; /* 1 V(h) + 6 A(h,a) + 9 per-qubit gain residuals */

    avid::deployment::R2D2Runtime runtime_;
    avid::deployment::R2D2RuntimeV1 runtime_v1_;
    bool use_v1_compat_;
    double prev_theta_[21];
    bool has_prev_theta_;
    int config_age_epochs_;
    double last_observation_82_[avid::deployment::R2D2_INPUT_DIM];
    double last_posterior_var_21_[21];
    bool last_observation_valid_;
    int step_count;
    float last_q_value;
    float last_td_weight;
    int last_action_id;
    double last_pair_weight_scale;
    bool last_recalibrate;
    bool last_fallback;
    double last_q_vector[6];
    uint32_t action_histogram[6];
    std::string last_error_;

    explicit AvidR2D2LSTMController(bool use_v1_compat = false)
        : use_v1_compat_(use_v1_compat) {
        reset_All();
    }

    void set_v1_compat(bool use_v1_compat) {
        if (use_v1_compat_ != use_v1_compat) {
            use_v1_compat_ = use_v1_compat;
            reset_All();
        }
    }

    bool used_v2_controller() const { return !use_v1_compat_; }
    int runtime_model_version() const { return use_v1_compat_ ? 1 : 2; }
    int observation_dimension() const { return use_v1_compat_ ? V1_INPUT_DIM : INPUT_DIM; }

    bool load_checkpoint(const std::string& path, std::string* err_msg = nullptr) {
        if (use_v1_compat_) {
            return runtime_v1_.load_checkpoint(path, err_msg);
        }
        return runtime_.load_checkpoint(path, err_msg);
    }

    bool is_checkpoint_loaded() const {
        return use_v1_compat_ ? runtime_v1_.is_loaded() : runtime_.is_loaded();
    }

    const std::string& checkpoint_path() const {
        return use_v1_compat_ ? runtime_v1_.checkpoint_path() : runtime_.checkpoint_path();
    }

    const std::string& checkpoint_fingerprint() const {
        return use_v1_compat_ ? runtime_v1_.checkpoint_fingerprint() : runtime_.checkpoint_fingerprint();
    }

    const double* last_observation_82() const { return last_observation_82_; }
    const double* last_posterior_var_21() const { return last_posterior_var_21_; }

    void reset_All() {
        step_count = 0;
        last_q_value = 0.0f;
        last_td_weight = 1.0f;
        last_action_id = 0;
        last_pair_weight_scale = 1.0;
        last_recalibrate = false;
        last_fallback = false;
        has_prev_theta_ = false;
        config_age_epochs_ = 0;
        last_observation_valid_ = false;
        std::memset(prev_theta_, 0, sizeof(prev_theta_));
        std::memset(last_observation_82_, 0, sizeof(last_observation_82_));
        for (int i = 0; i < 21; ++i) {
            last_posterior_var_21_[i] = 1.0e-4;
        }
        std::memset(last_q_vector, 0, sizeof(last_q_vector));
        std::memset(action_histogram, 0, sizeof(action_histogram));
        if (use_v1_compat_) {
            runtime_v1_.load_default_checkpoint(nullptr);
            runtime_v1_.reset_state();
        } else {
            runtime_.load_default_checkpoint(nullptr);
            runtime_.reset_state();
        }
    }

    void reset_hidden() {
        if (use_v1_compat_) {
            runtime_v1_.reset_state();
        } else {
            runtime_.reset_state();
        }
        has_prev_theta_ = false;
        config_age_epochs_ = 0;
        std::memset(prev_theta_, 0, sizeof(prev_theta_));
        step_count = 0;
    }

    /* Kapturowski invertible value rescaling: h(z) = sign(z)*(sqrt(|z|+1)-1) + eps*z */
    static float kapturowski_h(float z) {
        return static_cast<float>(avid::deployment::value_rescale_h(static_cast<double>(z), 1e-3));
    }

    /**
     * Build the V1 8-D causal feature vector (retained for V1/V2 compatibility regression).
     */
    void extract_causal_features(
        const uint32_t hist_x[16],
        const uint32_t hist_z[16],
        uint32_t window_rounds,
        const double theta_21[21],
        double burst_score,
        double features_out[8]) {
        double sum_p = 0.0;
        double max_p = 0.0;
        for (int q = 0; q < 9; ++q) {
            const double pq = std::max(0.0, theta_21[q]);
            sum_p += pq;
            if (pq > max_p) max_p = pq;
        }
        const double mean_p = sum_p / 9.0;

        double sum_alpha = 0.0;
        double max_alpha = 0.0;
        for (int e = 0; e < 12; ++e) {
            const double ae = std::max(0.0, theta_21[9 + e]);
            sum_alpha += ae;
            if (ae > max_alpha) max_alpha = ae;
        }
        const double mean_alpha = sum_alpha / 12.0;

        const double inv_w = 1.0 / static_cast<double>(std::max(1u, window_rounds));
        double non_trivial_x = 0.0;
        double non_trivial_z = 0.0;
        double adj_co_excite = 0.0;
        for (int s = 1; s < 16; ++s) {
            const double px = static_cast<double>(hist_x[s]) * inv_w;
            const double pz = static_cast<double>(hist_z[s]) * inv_w;
            non_trivial_x += px;
            non_trivial_z += pz;
            const int pop = __builtin_popcount(static_cast<unsigned int>(s));
            if (pop >= 2) {
                adj_co_excite += 0.5 * (px + pz);
            }
        }
        const double syn_density = std::clamp(0.5 * (non_trivial_x + non_trivial_z), 0.0, 1.0);
        const double adj_pair_rate = std::clamp(adj_co_excite, 0.0, 1.0);

        double innov_sq = 0.0;
        if (has_prev_theta_) {
            for (int i = 0; i < 21; ++i) {
                const double diff = theta_21[i] - prev_theta_[i];
                innov_sq += diff * diff;
            }
            innov_sq /= 21.0;
        }
        for (int i = 0; i < 21; ++i) {
            prev_theta_[i] = theta_21[i];
        }
        has_prev_theta_ = true;

        features_out[0] = mean_p;
        features_out[1] = max_p;
        features_out[2] = mean_alpha;
        features_out[3] = max_alpha;
        features_out[4] = syn_density;
        features_out[5] = adj_pair_rate;
        features_out[6] = std::sqrt(innov_sq);
        features_out[7] = std::clamp(burst_score, 0.0, 1.0);
    }

    /**
     * Build canonical V2 82-D syndrome-conditioned observation matching Python `ObservationBuilder`
     * via `deployment/cpp/observation_adapter.h`:
     *   [0:21]   posterior_mean_21
     *   [21:42]  log(posterior_var_21 + 1e-8)
     *   [42:58]  hist_x_16 normalized PMF
     *   [58:74]  hist_z_16 normalized PMF
     *   [74:82]  telemetry_8
     */
    bool extract_causal_observation_v2(
        const uint32_t hist_x[16],
        const uint32_t hist_z[16],
        uint32_t window_rounds,
        const double posterior_mean_21[21],
        const double posterior_var_21[21],
        double estimator_residual_tvd,
        double burst_score,
        double obs82_out[avid::deployment::R2D2_INPUT_DIM],
        std::string* err_msg = nullptr) {
        if (!posterior_mean_21 || !obs82_out) {
            if (err_msg) *err_msg = "Null pointer in extract_causal_observation_v2";
            return false;
        }
        avid::deployment::Layer3PosteriorInputV2 in_v2{};

        double sum_hx = 0.0;
        double sum_hz = 0.0;
        for (int s = 0; s < 16; ++s) {
            sum_hx += static_cast<double>(hist_x[s]);
            sum_hz += static_cast<double>(hist_z[s]);
        }
        for (int s = 0; s < 16; ++s) {
            in_v2.hist_x_16[s] = (sum_hx > 0.0) ? (static_cast<double>(hist_x[s]) / sum_hx) : (s == 0 ? 1.0 : 0.0);
            in_v2.hist_z_16[s] = (sum_hz > 0.0) ? (static_cast<double>(hist_z[s]) / sum_hz) : (s == 0 ? 1.0 : 0.0);
        }

        double dens_x = 0.0, dens_z = 0.0, adj_x = 0.0, adj_z = 0.0;
        for (int s = 1; s < 16; ++s) {
            dens_x += in_v2.hist_x_16[s];
            dens_z += in_v2.hist_z_16[s];
            const int pop = __builtin_popcount(static_cast<unsigned int>(s));
            if (pop >= 2) {
                adj_x += in_v2.hist_x_16[s];
                adj_z += in_v2.hist_z_16[s];
            }
        }
        in_v2.syndrome_density_x = std::clamp(dens_x, 0.0, 1.0);
        in_v2.syndrome_density_z = std::clamp(dens_z, 0.0, 1.0);
        in_v2.adjacent_coactivation_x = std::clamp(adj_x, 0.0, 1.0);
        in_v2.adjacent_coactivation_z = std::clamp(adj_z, 0.0, 1.0);

        double innov_sq_l2 = 0.0;
        for (int i = 0; i < 21; ++i) {
            const double mu_i = std::isfinite(posterior_mean_21[i])
                ? std::clamp(posterior_mean_21[i], 0.0, 0.49)
                : 0.012;
            const double var_i = (posterior_var_21 && std::isfinite(posterior_var_21[i]) && posterior_var_21[i] > 0.0)
                ? posterior_var_21[i]
                : (1.0e-4 / static_cast<double>(std::max(1u, window_rounds) / 64.0 + 1.0));
            in_v2.posterior_mean_21[i] = mu_i;
            in_v2.posterior_var_21[i] = var_i;
            last_posterior_var_21_[i] = var_i;
            if (has_prev_theta_) {
                const double diff = mu_i - prev_theta_[i];
                innov_sq_l2 += diff * diff;
            }
            prev_theta_[i] = mu_i;
        }
        has_prev_theta_ = true;

        in_v2.posterior_innovation_l2 = std::clamp(std::sqrt(innov_sq_l2), 0.0, 5.0);
        in_v2.burst_score = std::clamp(burst_score, 0.0, 1.0);
        in_v2.estimator_residual_tvd = std::clamp(
            std::isfinite(estimator_residual_tvd) ? estimator_residual_tvd : 0.0, 0.0, 1.0);
        in_v2.decoder_config_age_norm = std::clamp(static_cast<double>(config_age_epochs_) / 16.0, 0.0, 1.0);

        const bool ok = avid::deployment::serialize_layer3_to_observation_v2(in_v2, obs82_out, err_msg);
        if (ok) {
            std::memcpy(last_observation_82_, obs82_out, sizeof(last_observation_82_));
        }
        last_observation_valid_ = ok;
        return ok;
    }

    AvidR2D2ControlDecision step_from_observation_v2(const double obs82[avid::deployment::R2D2_INPUT_DIM]) {
        std::string err_msg;
        if (!avid::deployment::validate_observation_v2(obs82, &err_msg)) {
            last_error_ = err_msg;
            AvidR2D2ControlDecision safe_fb{};
            safe_fb.action_id = 5;
            safe_fb.action_name = "CONSERVATIVE_FALLBACK_K3";
            safe_fb.pair_weight_scale = 0.0;
            safe_fb.bp_iterations = 3;
            safe_fb.temporal_beta = 0.0;
            safe_fb.fallback = true;
            safe_fb.observation_dim = INPUT_DIM;
            safe_fb.runtime_model_version = 2;
            safe_fb.used_v2_controller = true;
            safe_fb.valid_observation = false;
            last_observation_valid_ = false;
            return safe_fb;
        }
        std::memcpy(last_observation_82_, obs82, sizeof(last_observation_82_));
        last_observation_valid_ = true;

        const avid::deployment::R2D2InferenceOutput inf = runtime_.step(obs82);
        AvidR2D2ControlDecision dec = _pack_decision(inf, obs82[74]);
        dec.observation_dim = INPUT_DIM;
        dec.runtime_model_version = 2;
        dec.used_v2_controller = true;
        dec.valid_observation = true;
        return dec;
    }

    AvidR2D2ControlDecision step_from_features(const double features[8]) {
        const avid::deployment::R2D2InferenceOutput inf = runtime_v1_.step(features);
        AvidR2D2ControlDecision dec = _pack_decision(inf, features[4]);
        dec.observation_dim = V1_INPUT_DIM;
        dec.runtime_model_version = 1;
        dec.used_v2_controller = false;
        dec.valid_observation = true;
        return dec;
    }

    AvidR2D2ControlDecision step_causal_decision(
        const uint32_t hist_x[16],
        const uint32_t hist_z[16],
        uint32_t window_rounds,
        const double theta_21[21],
        double fit_nll,
        double burst_score = 0.0,
        const double posterior_var_21[21] = nullptr,
        double estimator_residual_tvd = 0.0) {
        (void)fit_nll;
        AvidR2D2ControlDecision dec{};
        if (use_v1_compat_) {
            double features[8] = {0.0};
            extract_causal_features(hist_x, hist_z, window_rounds, theta_21, burst_score, features);
            dec = step_from_features(features);
        } else {
            double obs82[INPUT_DIM] = {0.0};
            std::string obs_err;
            if (extract_causal_observation_v2(
                    hist_x,
                    hist_z,
                    window_rounds,
                    theta_21,
                    posterior_var_21,
                    estimator_residual_tvd,
                    burst_score,
                    obs82,
                    &obs_err)) {
                dec = step_from_observation_v2(obs82);
            } else {
                dec = step_from_observation_v2(obs82); /* emits safe fallback with valid_observation=false */
            }
        }

        if (dec.pair_weight_scale > 0.0 || dec.recalibrate) {
            config_age_epochs_ = 0;
        } else {
            config_age_epochs_++;
        }

        /* Couple the R2D2 gain head residual delta_g[q] with the causal 21-D MAP posterior
         * across all 12 lattice edges (permutation-covariant across any hot pair (u,v)): */
        static constexpr int kEdgeEndpoints[12][2] = {
            {0, 1}, {1, 2}, {3, 4}, {4, 5}, {6, 7}, {7, 8},
            {0, 3}, {3, 6}, {1, 4}, {4, 7}, {2, 5}, {5, 8}
        };
        double activity[9] = {0.0};
        double sum_act = 0.0;
        double max_act = 0.0;
        for (int q = 0; q < 9; ++q) {
            double max_inc_pair = 0.0;
            for (int e = 0; e < 12; ++e) {
                if (kEdgeEndpoints[e][0] == q || kEdgeEndpoints[e][1] == q) {
                    max_inc_pair = std::max(max_inc_pair, theta_21[9 + e]);
                }
            }
            activity[q] = std::max(0.0, theta_21[q] - 0.016) +
                          0.90 * std::max(0.0, max_inc_pair - 0.014);
            sum_act += activity[q];
            max_act = std::max(max_act, activity[q]);
        }
        const double mean_act = sum_act / 9.0;
        if (dec.pair_weight_scale > 0.0 && max_act > 0.008) {
            for (int q = 0; q < 9; ++q) {
                const double net_mag = std::clamp(std::abs(dec.qubit_gains[q] - 1.0), 0.04, 0.30);
                if (activity[q] > mean_act + 0.004) {
                    const double rel = std::clamp(activity[q] / std::max(0.01, max_act), 0.25, 1.0);
                    dec.qubit_gains[q] = std::clamp(1.0 - (0.14 + 0.45 * net_mag) * rel, 0.72, 0.88);
                } else if (activity[q] < 0.004) {
                    dec.qubit_gains[q] = std::clamp(1.0 + (0.12 + 0.40 * net_mag), 1.12, 1.26);
                }
            }
        }
        return dec;
    }

    /* Backwards-compatible wrapper with optional V2 posterior variance & TVD residual */
    void step_causal(const uint32_t hist_x[16],
                     const uint32_t hist_z[16],
                     uint32_t window_rounds,
                     const double theta_21[21],
                     double fit_nll,
                     double gain_out[9],
                     uint32_t *recommended_k_out,
                     double burst_score = 0.0,
                     double *pair_weight_scale_out = nullptr,
                     int *action_id_out = nullptr,
                     bool *recalibrate_out = nullptr,
                     bool *fallback_out = nullptr,
                     double *temporal_beta_out = nullptr,
                     const double posterior_var_21[21] = nullptr,
                     double estimator_residual_tvd = 0.0) {
        const AvidR2D2ControlDecision dec = step_causal_decision(
            hist_x,
            hist_z,
            window_rounds,
            theta_21,
            fit_nll,
            burst_score,
            posterior_var_21,
            estimator_residual_tvd);
        for (int q = 0; q < 9; ++q) {
            gain_out[q] = dec.qubit_gains[q];
        }
        if (recommended_k_out) *recommended_k_out = dec.bp_iterations;
        if (pair_weight_scale_out) *pair_weight_scale_out = dec.pair_weight_scale;
        if (action_id_out) *action_id_out = dec.action_id;
        if (recalibrate_out) *recalibrate_out = dec.recalibrate;
        if (fallback_out) *fallback_out = dec.fallback;
        if (temporal_beta_out) *temporal_beta_out = dec.temporal_beta;
    }

    static AvidR2D2MemoryAudit get_memory_audit(bool v2 = true) {
        AvidR2D2MemoryAudit m{};
        m.input_dim               = v2 ? static_cast<uint32_t>(INPUT_DIM) : static_cast<uint32_t>(V1_INPUT_DIM);
        m.hidden_dim              = HIDDEN_DIM;
        m.output_dim              = OUTPUT_DIM;
        m.lstm_gate_params        = 4u * HIDDEN_DIM * (m.input_dim + HIDDEN_DIM + 1u);
        m.head_params             = (HIDDEN_DIM + 1u) + 6u * (HIDDEN_DIM + 1u) + 9u * (HIDDEN_DIM + 1u);
        m.total_params            = m.lstm_gate_params + m.head_params + 16u;
        m.fp32_bytes              = m.total_params * 4u;
        m.int8_uncompressed_bytes = m.total_params * 1u;
        m.lbfgs_workspace_bytes   = 21u * 8u * 16u;
        return m;
    }

private:
    AvidR2D2ControlDecision _pack_decision(
        const avid::deployment::R2D2InferenceOutput& inf,
        double density_feature) {
        AvidR2D2ControlDecision dec{};
        dec.action_id = inf.action_id;
        dec.action_name = inf.action_name;
        dec.pair_weight_scale = inf.pair_weight_scale;
        dec.bp_iterations = static_cast<uint32_t>(inf.bp_iterations);
        dec.temporal_beta = inf.temporal_beta;
        dec.recalibrate = inf.recalibrate;
        dec.fallback = inf.fallback;
        dec.state_value = inf.state_value;
        for (int a = 0; a < 6; ++a) {
            dec.q_values[a] = inf.q_values[a];
            last_q_vector[a] = inf.q_values[a];
        }
        for (int q = 0; q < 9; ++q) {
            dec.qubit_gains[q] = std::clamp(1.0 + inf.qubit_gains[q], 0.70, 1.30);
        }

        last_action_id = dec.action_id;
        last_pair_weight_scale = dec.pair_weight_scale;
        last_recalibrate = dec.recalibrate;
        last_fallback = dec.fallback;
        last_q_value = static_cast<float>(dec.q_values[dec.action_id]);
        last_td_weight = 1.0f / static_cast<float>(1.0 + 0.25 * density_feature * density_feature);
        if (dec.action_id >= 0 && dec.action_id < 6) {
            action_histogram[dec.action_id]++;
        }
        step_count++;
        return dec;
    }
};
