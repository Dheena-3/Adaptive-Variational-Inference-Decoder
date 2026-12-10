import pathlib, sys
root = pathlib.Path(sys.argv[1])
def sub(rel, old, new):
    p = root / rel; t = p.read_text()
    n = t.count(old); assert n == 1, (rel, old[:70], n)
    p.write_text(t.replace(old, new))

# ---- NoiseModel: per-syndrome pair-rule veto (default 0 = no change) ----
sub("software/src/inference/noise_model.h", "    bool     basis_z_;\n",
    "    bool     basis_z_;\n    /* ADDED (Sachin, analysis only): bit g set = labeled calibration vetoes the pair rule at syndrome g */\n    uint16_t pair_rule_veto_mask_ = 0u;\n")
sub("software/src/inference/noise_model.cpp", "    for (uint8_t g = 1u; g < NM_N_STATES; g++) {\n",
    "    for (uint8_t g = 1u; g < NM_N_STATES; g++) {\n        if ((pair_rule_veto_mask_ >> g) & 1u) {\n            continue; /* ADDED (Sachin): labeled calibration says the single fault is the cause at g */\n        }\n")

D = "software/src/inference/avid_daemon.cpp"
# ---- globals + helper ----
sub(D, "/* Populate exact 21-parameter ground-truth vector",
"""/* ADDED (Sachin, analysis only): burst window for the burst_len scenario (set by --burst-start/--burst-rounds) */
static int g_burst_start  = 2048;
static int g_burst_rounds = 0;

/* ADDED (Sachin, analysis only): single-qubit rate a that keeps an aliased orbit's parity rate unchanged when a
 * pair at rate p_pair is replaced by background p_pair_bg: (1-2a)(1-2 p_pair_bg) = (1-2 p_single_bg)(1-2 p_pair) */
static double alias_match_rate(double p_single_bg, double p_pair, double p_pair_bg) {
    return 0.5 * (1.0 - (1.0 - 2.0 * p_single_bg) * (1.0 - 2.0 * p_pair) / (1.0 - 2.0 * p_pair_bg));
}

/* Populate exact 21-parameter ground-truth vector""")
# ---- scenarios ----
sub(D, '    } else if (std::strcmp(scenario, "heldout_multi_pair_12_67") == 0) {\n',
"""    } else if (std::strcmp(scenario, "alias_single_hot_matched") == 0) {
        /* ADDED (Sachin, analysis only): exact syndrome-histogram match to correlated_noise; Z3 replaces pair (4,5) */
        true_theta_z(4) = 0.055;
        true_theta_z(3) = alias_match_rate(p_base_z, 0.075, p_base_zz);
        in_burst = true;
    } else if (std::strcmp(scenario, "heldout_alias_single_08") == 0) {
        /* ADDED (Sachin, analysis only): exact histogram match to heldout_multi_pair_12_67; Z0 replaces pair (1,2), Z8 replaces pair (6,7) */
        true_theta_z(1) = 0.042;
        true_theta_z(2) = 0.042;
        true_theta_z(6) = 0.045;
        true_theta_z(7) = 0.045;
        true_theta_z(0) = alias_match_rate(p_base_z, 0.078, p_base_zz);
        true_theta_z(8) = alias_match_rate(p_base_z, 0.082, p_base_zz);
        in_burst = true;
    } else if (std::strcmp(scenario, "burst_len") == 0) {
        /* ADDED (Sachin, analysis only): correlated_noise rates inside [g_burst_start, g_burst_start + g_burst_rounds) */
        if ((int)round_idx >= g_burst_start && (int)round_idx < g_burst_start + g_burst_rounds) {
            true_theta_z(4) = 0.055;
            true_theta_z(9 + 3) = 0.075;
            in_burst = true;
        }
    } else if (std::strcmp(scenario, "heldout_multi_pair_12_67") == 0) {
""")
sub(D, '        "alias_single_hot",\n', '        "alias_single_hot",\n        "alias_single_hot_matched",\n        "heldout_alias_single_08",\n        "burst_len",\n')
# ---- flags ----
sub(D, "    int         calibration_shots    = 0;\n",
    "    int         calibration_shots    = 0;\n    int         calibration_labels   = 0;   /* ADDED (Sachin) */\n    long long   calibration_seed     = -1;  /* ADDED (Sachin) */\n")
def intflag(name, target, lo, hi):
    return f"""        }} else if (std::strcmp(argv[i], "{name}") == 0) {{
            if (i + 1 >= argc) {{
                std::fprintf(stderr, "[avid_daemon] Missing value for {name}\\n");
                return 2;
            }}
            long long v = 0;
            if (!parse_strict_i64(argv[++i], &v) || v < {lo} || v > {hi}) {{
                std::fprintf(stderr, "[avid_daemon] Invalid {name} value\\n");
                return 2;
            }}
            {target} = static_cast<decltype({target})>(v);
"""
sub(D, '        } else if (std::strcmp(argv[i], "--trace-out") == 0) {\n',
    intflag("--calibration-labels", "calibration_labels", 0, 1000000)
    + intflag("--calibration-seed", "calibration_seed", 0, "4000000000LL")
    + intflag("--burst-start", "g_burst_start", 0, 100000000)
    + intflag("--burst-rounds", "g_burst_rounds", 0, 100000000)
    + '        } else if (std::strcmp(argv[i], "--trace-out") == 0) {\n')
# ---- labeled calibration block (runs before the unlabeled pass) ----
sub(D, "    /* Isolated Bridge 4 pre-evaluation calibration pass",
"""    /* ADDED (Sachin, analysis only): labeled calibration -> per-syndrome pair-rule veto.
     * N labeled shots from the device at round 0 on a separate RNG (declared calibration split). Label = whether the
     * static single-qubit correction leaves a logical error. Veto the pair rule at syndrome g when the Wilson 95%
     * upper bound of that failure rate is below 0.5. Labels are never used during evaluation rounds. */
    int lab_n[16] = {0};
    int lab_k[16] = {0};
    unsigned lab_veto = 0u;
    int lab_used = 0;
    double lab_elapsed_us = 0.0;
    std::string lab_nk;
    if (calibration_labels > 0) {
        avid_stage_profiler_t lab_prof;
        avid_profiler_init(&lab_prof, "labeled_calibration", slow_deadline_us);
        avid_profiler_begin(&lab_prof);
        const uint64_t lab_seed_base = (calibration_seed >= 0) ? static_cast<uint64_t>(calibration_seed) : (seed + 0x1000000ULL);
        uint64_t lab_rng = ((lab_seed_base * 0x9E3779B97F4A7C15ULL) ^ 0xC2B2AE3D27D4EB4FULL) | 1ULL;
        NoiseModel::ParamVec lab_tz;
        NoiseModel::ParamVec lab_tx;
        bool lab_b = false;
        double lab_s3 = 0.0, lab_pm = 0.0;
        populate_ground_truth_theta(scenario, 0u, total_rounds, window_rounds, lab_tz, lab_tx, &lab_b, &lab_s3, &lab_pm);
        for (int li = 0; li < calibration_labels; ++li) {
            uint16_t ez = 0;
            for (int q = 0; q < 9; ++q) {
                if (rand_uniform01(&lab_rng) < lab_tz(q)) ez ^= static_cast<uint16_t>(1u << q);
            }
            for (int k = 0; k < 12; ++k) {
                if (rand_uniform01(&lab_rng) < lab_tz(9 + k)) {
                    ez ^= static_cast<uint16_t>((1u << NM_CROSSTALK_PAIRS[k].i) | (1u << NM_CROSSTALK_PAIRS[k].j));
                }
            }
            if (lab_s3 > 0.0 && rand_uniform01(&lab_rng) < lab_s3) {
                ez ^= static_cast<uint16_t>((1u << 3) | (1u << 4) | (1u << 5));
            }
            uint8_t ls = compute_sx_d3(ez);
            if (lab_pm > 0.0) {
                for (int b = 0; b < 4; ++b) {
                    if (rand_uniform01(&lab_rng) < lab_pm) ls ^= static_cast<uint8_t>(1u << b);
                }
            }
            lab_n[ls & 0xFu]++;
            if (is_logical_z_error_d3(ez, decode_static_b0_z_d3(ls))) lab_k[ls & 0xFu]++;
        }
        for (int g = 1; g < 16; ++g) {
            if (lab_n[g] <= 0) continue;
            double lo = 0.0, hi = 1.0;
            wilson_ci95(lab_k[g], lab_n[g], &lo, &hi);
            if (hi < 0.5) lab_veto |= (1u << g);
            lab_nk += std::to_string(g) + ":" + std::to_string(lab_n[g]) + ":" + std::to_string(lab_k[g]) + ";";
        }
        g_model_z.pair_rule_veto_mask_ = static_cast<uint16_t>(lab_veto);
        avid_profiler_end(&lab_prof);
        lab_elapsed_us = lab_prof.last_elapsed_us;
        lab_used = calibration_labels;
    }

    /* Isolated Bridge 4 pre-evaluation calibration pass""")
# ---- metrics JSON ----
sub(D, '                "    \\"input_hash\\": \\"%s\\"\\n"\n',
    '                "    \\"input_hash\\": \\"%s\\",\\n"\n'
    '                "    \\"labels_used\\": %d,\\n"\n'
    '                "    \\"label_veto_mask\\": %u,\\n"\n'
    '                "    \\"label_elapsed_us\\": %.2f,\\n"\n'
    '                "    \\"label_counts_g_n_k\\": \\"%s\\"\\n"\n')
sub(D, "                cal_input_hash.c_str(),\n",
    "                cal_input_hash.c_str(),\n                lab_used,\n                lab_veto,\n                lab_elapsed_us,\n                lab_nk.c_str(),\n")
# ---- trace: cumulative failure counts per epoch ----
sub(D, '                             "\\"safety_state\\":%u}\\n",\n',
    '                             "\\"safety_state\\":%u,\\"cum_static_fail\\":%d,\\"cum_avid_fail\\":%d,\\"rounds\\":%u}\\n",\n')
sub(D, "                             (unsigned)g_fallback.state);\n",
    "                             (unsigned)g_fallback.state,\n                             static_b0_failures,\n                             logical_z_failures,\n                             (unsigned)rounds_attempted);\n")
print("patched")
