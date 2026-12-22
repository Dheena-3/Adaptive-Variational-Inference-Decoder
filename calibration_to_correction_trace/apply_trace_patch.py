#!/usr/bin/env python3
"""Logging-only patch for avid_daemon.cpp at a832073.  Adds three side files next to --trace-out:
   <trace>.calib.json     labelled counts lab_sl[16][2], rule, flip, seeds, veto mask   (written once)
   <trace>.weights.jsonl  per epoch: fitted theta_z, committed Q7.8 weights, hw epoch, commit cycles
   <trace>.rounds.jsonl   per decoded round: syndromes, true error, RTL correction, static correction
It changes no decoding decision and does not touch the existing --trace-out format.
Usage: python3 apply_trace_patch.py software/src/inference/avid_daemon.cpp   (refuses to run twice)"""
import sys
p = sys.argv[1]; s = open(p).read()
if "TRACE-PATCH" in s: sys.exit("already patched")

def once(anchor, new, after=True):
    global s
    assert s.count(anchor) == 1, f"anchor must occur exactly once, found {s.count(anchor)}: {anchor[:70]!r}"
    s = s.replace(anchor, anchor + new if after else new + anchor)

CALIB = '''
    /* TRACE-PATCH (logging only): labelled counts and selected rule, written once next to --trace-out */
    if (!trace_out_str.empty()) {
        FILE *cfp = std::fopen((trace_out_str + ".calib.json").c_str(), "w");
        if (cfp) {
            unsigned long long lsum = 0;
            for (int s_ = 0; s_ < 16; ++s_) lsum += (unsigned long long)lab_sl[s_][0] + lab_sl[s_][1];
            std::fprintf(cfp,
                         "{\\"scenario\\":\\"%s\\",\\"controller_mode\\":\\"%s\\",\\"seed\\":%lld,\\"rule\\":\\"%s\\","
                         "\\"labels_requested\\":%d,\\"label_flip\\":%.6f,\\"calibration_seed\\":%lld,\\"use_hybrid_fit\\":%s,"
                         "\\"lab_veto_raw\\":%u,\\"pair_rule_veto_mask_effective\\":%u,\\"counts_sl_sum\\":%llu,\\"counts_sl\\":[",
                         scenario, controller_mode, (long long)seed, calibration_rule_str.c_str(), (int)calibration_labels,
                         (double)calibration_label_flip, (long long)calibration_seed, use_hybrid_fit ? "true" : "false",
                         (unsigned)lab_veto, (unsigned)g_model_z.pair_rule_veto_mask_, lsum);
            for (int s_ = 0; s_ < 16; ++s_)
                std::fprintf(cfp, "%s[%u,%u]", s_ ? "," : "", (unsigned)lab_sl[s_][0], (unsigned)lab_sl[s_][1]);
            std::fprintf(cfp, "]}\\n");
            std::fclose(cfp);
        }
    }
'''
once('(calibration_rule_str == "hybrid_a" || calibration_rule_str == "hybrid_ab");', CALIB)

OPEN = '''
    /* TRACE-PATCH (logging only) */
    FILE *wfp = nullptr;
    FILE *rfp = nullptr;
    if (!trace_out_str.empty()) {
        wfp = std::fopen((trace_out_str + ".weights.jsonl").c_str(), "w");
        rfp = std::fopen((trace_out_str + ".rounds.jsonl").c_str(), "w");
    }
'''
once('''    if (!trace_out_str.empty()) {
        trace_fp = std::fopen(trace_out_str.c_str(), "w");
    }''', OPEN)

ROUND = '''
                        /* TRACE-PATCH (logging only): final RTL correction for this round */
                        if (rfp) {
                            std::fprintf(rfp,
                                         "{\\"round\\":%llu,\\"sx\\":%u,\\"sz\\":%u,\\"truth\\":%s,\\"err_z\\":%d,\\"err_x\\":%d,"
                                         "\\"cz\\":%u,\\"cx\\":%u,\\"static_cz\\":%u,\\"z_fail\\":%d,\\"x_fail\\":%d,\\"hw_epoch\\":%u}\\n",
                                         (unsigned long long)rounds_attempted, (unsigned)sx, (unsigned)sz,
                                         have_truth ? "true" : "false",
                                         have_truth ? (int)err_z : -1, have_truth ? (int)err_x : -1,
                                         (unsigned)cz, (unsigned)cx, (unsigned)c_static_z,
                                         z_fail ? 1 : 0, x_fail ? 1 : 0, (unsigned)hw_epoch);
                        }'''
once('if (in_burst_window && z_fail) burst_avid_failures++;', ROUND)

WEIGHTS = '''            /* TRACE-PATCH (logging only): committed Q7.8 weights and fitted theta for this epoch */
            if (wfp) {
                std::fprintf(wfp, "{\\"epoch\\":%d,\\"hw_epoch\\":%u,\\"commit_requested\\":%s,\\"commit_acked\\":%s,"
                                  "\\"commit_cycles\\":%llu,\\"rounds\\":%u,\\"nll\\":%.6f,\\"theta_z\\":[",
                             epochs, (unsigned)hw_epoch, epoch_commit_requested ? "true" : "false",
                             epoch_commit_acked ? "true" : "false", (unsigned long long)commit_cyc_delta,
                             (unsigned)rounds_attempted, (double)last_nll);
                for (int i_ = 0; i_ < 21; ++i_) std::fprintf(wfp, "%s%.8f", i_ ? "," : "", (double)g_model_z.theta_(i_));
                std::fprintf(wfp, "],\\"q78_z\\":[");
                for (int i_ = 0; i_ < 9; ++i_) std::fprintf(wfp, "%s%d", i_ ? "," : "", (int)last_committed_q78_z[i_]);
                std::fprintf(wfp, "],\\"q78_x\\":[");
                for (int i_ = 0; i_ < 9; ++i_) std::fprintf(wfp, "%s%d", i_ ? "," : "", (int)last_committed_q78_x[i_]);
                std::fprintf(wfp, "]}\\n");
            }
'''
once('            if (trace_fp) {\n', WEIGHTS, after=False)
once('if (trace_fp) std::fclose(trace_fp);', '\n    if (wfp) std::fclose(wfp);\n    if (rfp) std::fclose(rfp);')
open(p, "w").write(s); print("patched", p)
