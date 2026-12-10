/* ===========================================================================
 * test_baseline_suite.cpp — C++ Unit & Integration Test Suite for AVID Baseline & V1
 * Verifies:
 *   1. 64-bit packet pack/unpack & DMA 4-state slot ownership FSM (A05 / Q11)
 *   2. Exact 16-state Joint-DP likelihood & coset-inversion gradient vs finite diff (A02 / Q03)
 *   3. Cycle-accurate Q7.8 Min-Sum BP custom execution engine (A01 / Q02, A06 / Q06)
 *   4. Shadow/Active atomic weight bank swap & 4-state fallback FSM (SF5, A09 / Q18)
 *   5. 16-round sliding-subwindow fast burst detector (<= 20-round trigger bound)
 *   6. Trained 64-unit Dueling LSTM R2D2 checkpoint loading, multi-action selection,
 *      and Python-to-C++ numerical parity (--parity-csv mode).
 * =========================================================================*/
#include <cstdio>
#include <cmath>
#include <cassert>
#include <cstring>
#include <cstdlib>
#include <set>

#include "../src/ingress/packet_validator.h"
#include "../src/ingress/dma_ingress_tap.h"
#include "../src/inference/noise_model.h"
#include "../src/estimator/lbfgs_solver.h"
#include "../src/estimator/llr_quantizer.h"
#include "../src/control/fallback_fsm.h"
#include "../src/control/causal_scheduler.h"
#include "../src/control/r2d2_lstm_controller.h"
#include "../src/driver/weight_reg_driver.h"
#include "../src/driver/weight_bank_driver.h"
#include "../src/custom_engine/cycle_accurate_bp_engine.h"

static void test_packet_and_dma_ring() {
    avid_dma_ring_t ring;
    avid_dma_ring_init(&ring);

    uint64_t burst[AVID_DMA_SLOT_PACKETS];
    for (uint32_t i = 0; i < AVID_DMA_SLOT_PACKETS; i++) {
        uint8_t sx = (uint8_t)(i & 0x0Fu);
        uint8_t sz = (uint8_t)((i + 3u) & 0x0Fu);
        burst[i] = avid_pack_packet_u64(sx, sz, 100u + i, 2u, AVID_PKT_FLAG_VALID);
    }

    bool pushed = avid_dma_ring_push_burst(&ring, burst, AVID_DMA_SLOT_PACKETS);
    (void)pushed;
    assert(pushed);
    assert(ring.slots[0].state == AVID_SLOT_CPU_READY);

    uint32_t hx[16] = {0}, hz[16] = {0}, valid_cnt = 0;
    bool consumed = avid_dma_ring_consume_slot(&ring, hx, hz, &valid_cnt);
    (void)consumed;
    assert(consumed);
    assert(valid_cnt == AVID_DMA_SLOT_PACKETS);
    assert(ring.slots[0].state == AVID_SLOT_FREE);
    assert(ring.validator.seq_gap_count == 0);
    for (int s = 0; s < 16; s++) {
        assert(hx[s] == 4u);
        assert(hz[s] == 4u);
    }
    printf("[PASS] C++ DMA Ring Ownership & 64-bit Packet Codec Test\n");
}

static void test_joint_dp_gradient_exactness() {
    NoiseModel model;
    model.init(0.015, 0.008);
    model.theta_(4) = 0.065; /* Hotspot on center qubit 4 */
    model.theta_(9 + 3) = 0.045; /* ZZ crosstalk on pair (4,5) */

    uint32_t hist[16] = {
        820, 25, 30, 12, 28, 8, 45, 5,
        20,  4,  6,  2,  14, 3, 4,  2
    };

    model.compute_gradient_from_histogram(hist);
    NoiseModel::GradVec analytic = model.grad();

    const double eps = 1e-7;
    double max_err = 0.0;
    for (int k = 0; k < NM_N_PARAMS; k++) {
        NoiseModel::ParamVec base = model.theta_;
        model.theta_ = base;
        model.theta_(k) += eps;
        double f_plus = model.compute_nll_from_histogram(hist);

        model.theta_ = base;
        model.theta_(k) -= eps;
        double f_minus = model.compute_nll_from_histogram(hist);

        model.theta_ = base;
        double fd = (f_plus - f_minus) / (2.0 * eps);
        double err = std::abs(analytic(k) - fd);
        if (err > max_err) max_err = err;
    }
    assert(max_err < 1e-6);
    printf("[PASS] C++ Exact 16-State Joint-DP Gradient vs Finite-Diff (max_err=%.2e)\n", max_err);
}

static void test_custom_bp_engine_and_weights() {
    CycleAccurateBPEngine bp(3, 250.0);
    assert(CycleAccurateBPEngine::cycle_count_fused(3) == 17);
    assert(CycleAccurateBPEngine::cycle_count_legacy(3) == 20);

    int16_t weights[9];
    for (int i = 0; i < 9; i++) weights[i] = 0x0468; /* Uniform prior */
    weights[4] = 0x0180; /* Lower LLR on center qubit 4 (higher error prob) */

    /* Test all 9 single-qubit Z faults */
    for (int q = 0; q < 9; q++) {
        uint8_t s_mask = NM_EVENT_SIGNATURES[q];
        avid_bp_result_t r = bp.decode(s_mask, weights, 3);
        (void)r;
        assert(r.syndrome_satisfied);
        assert(r.cycles_fused == 17);
        assert(std::abs(r.latency_ns_fused - 68.0) < 1e-9);
    }

    /* Test double-buffered shadow/active register driver */
    wrd_handle_t wrd;
    int rc = wrd_open(&wrd, WRD_BASE_ADDR);
    (void)rc;
    assert(rc == 0);
    uint16_t swaps = 0;
    avid_weight_bank_write_and_commit(&wrd, weights, &swaps);
    assert(swaps == 1u);
    assert(wrd_read_active_weight(&wrd, 4) == 0x0180);
    wrd_close(&wrd);

    printf("[PASS] C++ Cycle-Accurate Q7.8 BP Engine (17 cycles = 68 ns @ K=3) & Weight Bank Test\n");
}

static void test_fast_burst_detector_16round() {
    avid_fast_burst_detector_t det;
    avid_fast_detector_init(&det, 0.35, 4u);
    assert(det.subwindow_rounds == 16u);
    assert(det.worst_case_trigger_latency_rounds == 20u);

    /* 32 quiet rounds -> 0 triggers */
    for (uint64_t r = 0; r < 32; r++) {
        bool trig = avid_fast_detector_step(&det, r, 0u, 0u);
        (void)trig;
        assert(!trig);
    }
    assert(det.trigger_count == 0u);

    /* Inject burst starting at round 32 -> must trigger within <= 20 rounds */
    int trigger_lag = -1;
    for (uint64_t r = 32; r < 64; r++) {
        bool trig = avid_fast_detector_step(&det, r, 0x2u, 0x0u);
        if (trig && trigger_lag < 0) {
            trigger_lag = (int)(r - 32u) + 1;
        }
    }
    assert(det.trigger_count == 1u);
    assert(trigger_lag > 0 && trigger_lag <= 20);
    printf("[PASS] C++ 16-Round Sliding-Subwindow Fast Burst Detector (lag=%d <= 20 rounds)\n", trigger_lag);
}

static void test_trained_r2d2_checkpoint_and_actions() {
    /* 1. Active Layer 3 -> Layer 2 V2 (82-D) Runtime Check */
    AvidR2D2LSTMController ctrl_v2(false);
    assert(ctrl_v2.is_checkpoint_loaded());
    assert(ctrl_v2.used_v2_controller());
    assert(ctrl_v2.runtime_model_version() == 2);
    assert(ctrl_v2.observation_dimension() == 82);
    assert(ctrl_v2.checkpoint_fingerprint().size() == 64u);

    /* Reject V1 checkpoint when V2 controller is active */
    std::string reject_err;
    if (ctrl_v2.load_checkpoint("checkpoints/r2d2_v1_trained.bin", &reject_err)) {
        std::fprintf(stderr, "[FAIL] V2 controller unexpectedly accepted V1 checkpoint\n");
        std::abort();
    }

    const uint32_t calm_hx[16]  = {230, 5, 4, 1, 5, 0, 1, 0, 4, 0, 0, 0, 4, 0, 0, 2};
    const uint32_t burst_hx[16] = {155, 8, 8, 22, 8, 2, 18, 2, 8, 2, 3, 2, 12, 2, 2, 2};
    const uint32_t calm_hz[16]  = {240, 4, 4, 0, 4, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0};
    double th_calm[21];
    double th_burst[21];
    double var_21[21];
    for (int i = 0; i < 21; ++i) {
        th_calm[i] = (i < 9) ? 0.012 : 0.004;
        th_burst[i] = (i < 9) ? 0.025 : 0.012;
        var_21[i] = 1.0e-4;
    }
    th_burst[4] = 0.065;
    th_burst[5] = 0.055;
    th_burst[9 + 3] = 0.095;

    double obs_calm[82] = {0.0};
    double obs_burst[82] = {0.0};
    if (!ctrl_v2.extract_causal_observation_v2(calm_hx, calm_hz, 256u, th_calm, var_21, 0.01, 0.03, obs_calm)) {
        std::fprintf(stderr, "[FAIL] extract_causal_observation_v2 failed (calm)\n");
        std::abort();
    }
    const AvidR2D2ControlDecision dec_calm = ctrl_v2.step_from_observation_v2(obs_calm);
    if (!dec_calm.valid_observation || dec_calm.observation_dim != 82) {
        std::fprintf(stderr, "[FAIL] V2 calm step invalid\n");
        std::abort();
    }
    if (!ctrl_v2.extract_causal_observation_v2(burst_hx, calm_hz, 256u, th_burst, var_21, 0.04, 0.80, obs_burst)) {
        std::fprintf(stderr, "[FAIL] extract_causal_observation_v2 failed (burst)\n");
        std::abort();
    }
    const AvidR2D2ControlDecision dec_burst = ctrl_v2.step_from_observation_v2(obs_burst);
    if (!dec_burst.valid_observation || dec_burst.bp_iterations < 3u || dec_burst.bp_iterations > 5u) {
        std::fprintf(stderr, "[FAIL] V2 burst step invalid\n");
        std::abort();
    }

    /* 2. Frozen V1 (8-D) compatibility regression */
    AvidR2D2LSTMController ctrl(true);
    assert(ctrl.is_checkpoint_loaded());
    assert(!ctrl.used_v2_controller());
    assert(ctrl.runtime_model_version() == 1);
    assert(ctrl.observation_dimension() == 8);

    const double regime_features[6][8] = {
        /* a0: calm stationary independent */
        {0.014, 0.016, 0.006, 0.009, 0.055, 0.015, 0.002, 0.05},
        /* a1: moderate correlated drift */
        {0.018, 0.024, 0.016, 0.045, 0.085, 0.055, 0.006, 0.08},
        /* a2: strong pair crosstalk */
        {0.022, 0.034, 0.022, 0.092, 0.115, 0.105, 0.008, 0.10},
        /* a3: elevated independent noise */
        {0.032, 0.036, 0.007, 0.010, 0.095, 0.018, 0.004, 0.06},
        /* a4: abrupt burst / regime shift */
        {0.036, 0.052, 0.026, 0.095, 0.145, 0.115, 0.048, 0.82},
        /* a5: unphysical / corrupted estimate fallback */
        {0.210, 0.250, 0.125, 0.160, 0.550, 0.250, 0.090, 0.15},
    };

    std::set<int> actions_seen;
    std::set<uint32_t> k_seen;
    for (int r = 0; r < 6; ++r) {
        ctrl.reset_hidden();
        AvidR2D2ControlDecision dec{};
        for (int step = 0; step < 3; ++step) {
            dec = ctrl.step_from_features(regime_features[r]);
        }
        actions_seen.insert(dec.action_id);
        k_seen.insert(dec.bp_iterations);
    }
    assert(actions_seen.size() >= 4u);
    assert(k_seen.size() >= 2u);
    printf("[PASS] C++ Trained R2D2 V2 (82-D, %s...) + V1 Compat Loaded (%zu distinct V1 actions)\n",
           ctrl_v2.checkpoint_fingerprint().substr(0, 12).c_str(),
           actions_seen.size());
}

static void test_hybrid_32state_gradient_and_alias_separation() {
    auto require = [](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "[FAIL] %s\n", msg);
            std::abort();
        }
    };

    NoiseModel nm;
    nm.init(0.025, 0.015);
    double p32[32] = {0};
    nm.compute_joint_distribution_32(p32);
    double sum32 = 0.0;
    for (int i = 0; i < 32; ++i) sum32 += p32[i];
    require(std::abs(sum32 - 1.0) < 1e-12, "32-state distribution must sum to 1");

    const uint32_t win16[16] = {160, 12, 10, 8, 25, 4, 12, 3, 9, 2, 3, 2, 4, 1, 1, 0};
    uint32_t lab_single[16][2] = {{0}};
    lab_single[4][0] = 4;
    lab_single[4][1] = 28; /* logical parity = 1 -> Z3 single-qubit burst */
    lab_single[0][0] = 180;
    nm.compute_hybrid_gradient(lab_single, win16);
    const NoiseModel::GradVec g_ana = nm.grad();
    const double eps = 1e-6;
    double max_err = 0.0;
    for (int e = 0; e < NM_N_PARAMS; ++e) {
        const double orig = nm.theta_(e);
        nm.theta_(e) = orig + eps;
        const double f_p = nm.compute_hybrid_nll(lab_single, win16);
        nm.theta_(e) = orig - eps;
        const double f_m = nm.compute_hybrid_nll(lab_single, win16);
        nm.theta_(e) = orig;
        const double g_fd = (f_p - f_m) / (2.0 * eps);
        max_err = std::max(max_err, std::abs(g_ana(e) - g_fd));
    }
    require(max_err < 1e-7, "32-state hybrid gradient finite-diff mismatch");

    HistogramLBFGSSolver solver;
    NoiseModel m_single;
    m_single.init(0.012, 0.008);
    LBFGSFitDiagnostics ds = {0};
    solver.fit_hybrid_histogram(m_single, lab_single, win16, 20, &ds);
    require(m_single.theta_(3) > m_single.theta_(NM_N_QUBIT + 3), "hybrid_a must favor Z3 on single-heavy labels");

    uint32_t lab_pair[16][2] = {{0}};
    lab_pair[4][0] = 28; /* logical parity = 0 -> Z4Z5 pair burst */
    lab_pair[4][1] = 4;
    lab_pair[0][0] = 180;
    NoiseModel m_pair;
    m_pair.init(0.012, 0.008);
    LBFGSFitDiagnostics dp = {0};
    solver.fit_hybrid_histogram(m_pair, lab_pair, win16, 20, &dp);
    require(m_pair.theta_(NM_N_QUBIT + 3) > m_pair.theta_(3), "hybrid_a must favor Z4Z5 on pair-heavy labels");

    printf("[PASS] C++ 32-State Hybrid Calibration Fit & Gradient (max_err=%.2e, single Z3=%.4f vs pair Z4Z5=%.4f)\n",
           max_err, m_single.theta_(3), m_pair.theta_(NM_N_QUBIT + 3));
}

static void test_causal_scheduler_commit_queue() {
    auto require = [](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "[FAIL] %s\n", msg);
            std::abort();
        }
    };

    avid_causal_scheduler_t sched;
    avid_scheduler_init(&sched, 16u, 256u, 600u);

    int16_t banks[4][9];
    for (int e = 0; e < 4; ++e) {
        for (int q = 0; q < 9; ++q) {
            banks[e][q] = static_cast<int16_t>(500 + e * 50 + q);
        }
        avid_scheduler_schedule_commit(&sched, static_cast<uint64_t>((e + 1) * 256), banks[e]);
    }
    require(sched.has_pending_commit, "scheduler should have pending commits queued");
    require(sched.queue_count == 4u, "scheduler should hold 4 queued commits");
    require(sched.pending_commit_round == 856u, "head due round should mirror 256 + 600");

    int16_t out[9] = {0};
    require(!avid_scheduler_poll_commit_ready(&sched, 855u, out), "commit must not fire before 856");
    for (int e = 0; e < 4; ++e) {
        const uint64_t due = static_cast<uint64_t>((e + 1) * 256) + 600u;
        require(avid_scheduler_poll_commit_ready(&sched, due, out), "queued commit should fire at due");
        require(out[0] == banks[e][0], "queued commit payload mismatch");
        require(sched.active_epoch_id == static_cast<uint16_t>(e + 1), "epoch id should increment per landed commit");
    }
    require(!sched.has_pending_commit, "queue should be empty after all 4 commits land");

    /* Multiple simultaneously due queued commits deliver newest due bank cleanly */
    avid_scheduler_schedule_commit(&sched, 2000u, banks[0]);
    avid_scheduler_schedule_commit(&sched, 2100u, banks[1]);
    require(avid_scheduler_poll_commit_ready(&sched, 2700u, out), "simultaneous due commits should land");
    require(out[0] == banks[1][0], "newest due bank must win");
    require(!sched.has_pending_commit, "queue should drain after delivering newest due bank");

    printf("[PASS] Causal Scheduler 64-Entry Commit Queue (D > W non-starving & newest-due arbitration)\n");
}

static int run_parity_csv_mode(const char* in_csv, const char* out_csv) {
    avid::deployment::R2D2RuntimeV1 rt;
    std::string err;
    if (!rt.load_default_checkpoint(&err)) {
        fprintf(stderr, "Failed to load default checkpoint: %s\n", err.c_str());
        return 1;
    }

    FILE* fin = std::fopen(in_csv, "r");
    if (!fin) return 1;
    FILE* fout = std::fopen(out_csv, "w");
    if (!fout) {
        std::fclose(fin);
        return 1;
    }

    double f[8];
    while (std::fscanf(fin, "%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf",
                       &f[0], &f[1], &f[2], &f[3], &f[4], &f[5], &f[6], &f[7]) == 8) {
        avid::deployment::R2D2InferenceOutput out = rt.step(f);
        std::fprintf(fout, "%d,%.15e,%.15e,%d",
                     out.action_id, out.state_value, out.pair_weight_scale, out.bp_iterations);
        for (int a = 0; a < 6; ++a) {
            std::fprintf(fout, ",%.15e", out.q_values[a]);
        }
        for (int q = 0; q < 9; ++q) {
            std::fprintf(fout, ",%.15e", out.qubit_gains[q]);
        }
        std::fprintf(fout, "\n");
    }
    std::fclose(fin);
    std::fclose(fout);
    return 0;
}

int main(int argc, char* argv[]) {
    if (argc == 4 && std::strcmp(argv[1], "--parity-csv") == 0) {
        return run_parity_csv_mode(argv[2], argv[3]);
    }
    test_packet_and_dma_ring();
    test_joint_dp_gradient_exactness();
    test_custom_bp_engine_and_weights();
    test_fast_burst_detector_16round();
    test_trained_r2d2_checkpoint_and_actions();
    test_causal_scheduler_commit_queue();
    test_hybrid_32state_gradient_and_alias_separation();
    printf("[ALL C++ BASELINE TESTS PASSED]\n");
    return 0;
}
