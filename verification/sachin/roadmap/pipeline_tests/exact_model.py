"""Self-contained exact reference for the d=3 Z-error model (numpy only; no Stim, no repository imports).

What it provides, independent of any AVID implementation:
  * the 21-mechanism model (9 singles, 12 nearest-neighbour pairs), exact joint P(s, l) by XOR-convolution,
  * the static B0 decision table, the Bayes-optimal table, and exact logical error rates (LER) of any table,
  * the test scenarios as exact parameter vectors (mirrors the daemon's scenario definitions),
  * a stimulus sampler with true-error sidecar and the packet codec (same bit layout as avid_pack_packet_u64).
Check: python exact_model.py   (prints the reference values that the tests compare against)."""
import functools, hashlib, json, math
import numpy as np

N_Q = 9
EDGES = [(0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8), (0, 3), (3, 6), (1, 4), (4, 7), (2, 5), (5, 8)]
XCHECKS = [(0, 1), (1, 2, 4, 5), (3, 4, 6, 7), (7, 8)]       # repository layout (NM_CHECK_CONN)
LOGICAL = (0, 3, 6)                                            # l = parity of error on qubits {0, 3, 6}
BASE_SINGLE, BASE_PAIR = 0.012, 0.004


def qubit_sig(q):
    return sum(1 << c for c, sup in enumerate(XCHECKS) if q in sup)


SIG = np.array([qubit_sig(q) for q in range(N_Q)] + [qubit_sig(i) ^ qubit_sig(j) for i, j in EDGES])
ELL = np.array([int(q in LOGICAL) for q in range(N_Q)] + [int(i in LOGICAL) ^ int(j in LOGICAL) for i, j in EDGES])
M = len(SIG)
assert list(SIG) == [1, 3, 2, 4, 6, 2, 4, 12, 8, 2, 1, 2, 4, 8, 4, 5, 0, 5, 10, 0, 10]   # repository NM_EVENT_SIGNATURES


@functools.lru_cache(maxsize=None)
def _syn_table():
    return np.array([_syn(e) for e in range(512)])


def _syn(err):
    """X-check syndrome (4 bits) of a 9-bit Z error pattern."""
    s = 0
    for c, sup in enumerate(XCHECKS):
        s |= (sum((err >> q) & 1 for q in sup) & 1) << c
    return s


def syndrome_of(err):
    return int(_syn_table()[err])


def logical_of(err):
    return sum((err >> q) & 1 for q in LOGICAL) & 1


def idx_edge(i, j):
    return N_Q + EDGES.index((i, j))


def theta_base():
    t = np.full(M, BASE_PAIR); t[:N_Q] = BASE_SINGLE
    return t


def alias_match_rate(p_single_bg, p_pair, p_pair_bg):
    """Single rate that gives the same orbit histogram as `p_pair` on a pair whose background is `p_pair_bg`."""
    return 0.5 * (1.0 - (1.0 - 2.0 * p_single_bg) * (1.0 - 2.0 * p_pair) / (1.0 - 2.0 * p_pair_bg))


def scenario_theta(name):
    t = theta_base()
    if name == "correlated_noise":                       # hot qubit 4 and hot pair (4,5): the alias pair side
        t[4] = 0.055; t[idx_edge(4, 5)] = 0.075
    elif name == "alias_single_hot_matched":              # same 16-bin histogram, cause is the single Z3
        t[4] = 0.055; t[3] = alias_match_rate(BASE_SINGLE, 0.075, BASE_PAIR)
    elif name == "heldout_multi_pair_12_67":              # held-out pairs (1,2) and (6,7)
        t[1] = t[2] = 0.042; t[6] = t[7] = 0.045
        t[idx_edge(1, 2)] = 0.078; t[idx_edge(6, 7)] = 0.082
    elif name == "heldout_alias_single_08":               # same histogram, causes are singles Z0 and Z8
        t[1] = t[2] = 0.042; t[6] = t[7] = 0.045
        t[0] = alias_match_rate(BASE_SINGLE, 0.078, BASE_PAIR); t[8] = alias_match_rate(BASE_SINGLE, 0.082, BASE_PAIR)
    elif name == "burst_len_inside":                      # burst_len scenario while the burst is on
        t[4] = 0.055; t[idx_edge(4, 5)] = 0.075
    elif name in ("baseline", "stationary"):
        pass
    else:
        raise KeyError(name)
    return t


def dp_joint(theta):
    """Exact P(s, l) as a (16, 2) array."""
    P = np.zeros((16, 2)); P[0, 0] = 1.0
    ix = np.arange(16)
    for k in range(M):
        s_k, l_k, p = SIG[k], ELL[k], theta[k]
        shifted = np.stack([P[ix ^ s_k, 0 ^ l_k], P[ix ^ s_k, 1 ^ l_k]], axis=1)
        P = (1 - p) * P + p * shifted
    return P


def p_syndrome(theta):
    return dp_joint(theta).sum(axis=1)


def ler_of(P, table):
    return float(sum(P[s, 1 - int(table[s])] for s in range(16)))


def bayes_table(P):
    return np.array([int(P[s, 1] > P[s, 0]) for s in range(16)])


def ler_optimal(theta):
    P = dp_joint(theta); return float(np.minimum(P[:, 0], P[:, 1]).sum())


def _effective_p(theta):
    p = np.clip(theta[:N_Q], 1e-6, 0.49).copy()
    for k, (i, j) in enumerate(EDGES):
        pe = np.clip(theta[N_Q + k], 1e-6, 0.49)
        for v in (i, j):
            p[v] = p[v] * (1 - pe) + (1 - p[v]) * pe
    return np.clip(p, 1e-5, 0.49)


def _min_weight_table(llr):
    pats = np.arange(512)
    bits = ((pats[:, None] >> np.arange(9)) & 1).astype(float)
    syn = np.array([syndrome_of(int(e)) for e in pats]); ell = np.array([logical_of(int(e)) for e in pats])
    with np.errstate(all="ignore"):
        w = bits @ np.asarray(llr, float)
    table = np.zeros(16, int)
    for s in range(16):
        c = np.where(syn == s)[0]; table[s] = ell[c[np.argmin(w[c])]]
    return table


@functools.lru_cache(maxsize=None)
def _static_table_cached():
    """Static B0: minimum-weight decoding with the fixed baseline prior (picks the single-qubit explanation)."""
    p = _effective_p(theta_base())
    return _min_weight_table([max(16, min(0x3FFF, int(math.floor(math.log((1 - x) / x) * 256.0 + 0.5)))) for x in p])


def static_table():
    return _static_table_cached().copy()


def pair_rule_table():
    """Table of a controller that always applies the pair explanation at the aliased syndromes (what the AVID
    projection does after seeing excess mass there): decide l = 0 at 0x1, 0x4, 0x8, as for a pair cause."""
    t = static_table().copy()
    for s in (1, 4, 8):
        t[s] = 0
    return t


def reference(name):
    """Exact reference LERs for a scenario."""
    th = scenario_theta(name); P = dp_joint(th)
    return {"static": ler_of(P, static_table()), "optimal": float(np.minimum(P[:, 0], P[:, 1]).sum()),
            "pair_rule": ler_of(P, pair_rule_table()), "p_syndrome": P.sum(axis=1)}


# ------------------------------------------------------------------ stimulus and packet codec
FLAG_VALID = 0x01


def sample_errors(name, rounds, seed, burst_start=2048, burst_rounds=0):
    """Independent Bernoulli sampler (numpy PCG64): returns the true Z-error pattern per round (uint16)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    if name == "burst_len":
        th_bg = theta_base()
        th_in = scenario_theta("burst_len_inside")
        in_burst = np.zeros(rounds, dtype=bool)
        s0 = max(0, int(burst_start))
        s1 = min(rounds, int(burst_start) + max(0, int(burst_rounds)))
        if s1 > s0:
            in_burst[s0:s1] = True
        err = np.zeros(rounds, dtype=np.uint16)
        for k in range(M):
            probs = np.where(in_burst, th_in[k], th_bg[k])
            hit = rng.random(rounds) < probs
            mask = (1 << k) if k < N_Q else ((1 << EDGES[k - N_Q][0]) | (1 << EDGES[k - N_Q][1]))
            err ^= (hit * mask).astype(np.uint16)
        return err
    th = scenario_theta(name)
    err = np.zeros(rounds, dtype=np.uint16)
    for k in range(M):
        hit = rng.random(rounds) < th[k]
        mask = (1 << k) if k < N_Q else ((1 << EDGES[k - N_Q][0]) | (1 << EDGES[k - N_Q][1]))
        err ^= (hit * mask).astype(np.uint16)
    return err


def pack_packet(s_x, s_z, seq_id, epoch_id, flags):
    """Same layout as avid_pack_packet_u64: s_x bits 0-3, s_z 4-7, flags 8-15, epoch 16-31, seq 32-63."""
    return (s_x & 0xF) | ((s_z & 0xF) << 4) | ((flags & 0xFF) << 8) | ((epoch_id & 0xFFFF) << 16) | ((seq_id & 0xFFFFFFFF) << 32)


def write_stimulus(name, rounds, seed, outdir, window=256, kinds=("sidecar", "zeros", "seqno"), burst_start=2048, burst_rounds=0):
    """Write replay files: <name>_<seed>_<kind>.bin (u64 little endian packets). kinds:
       sidecar: monotonic seq_id in upper 32 bits + a separate truth file <...>.truth.u16 (true Z-error per round, little endian)
       zeros:   upper 32 bits zero, no truth anywhere (unscorable)
       seqno:   sequence numbers in the upper bits, no truth sidecar (unscorable)."""
    import os
    os.makedirs(outdir, exist_ok=True)
    err = sample_errors(name, rounds, seed, burst_start=burst_start, burst_rounds=burst_rounds); sx = np.array([syndrome_of(int(e)) for e in err])
    meta = {"scenario": name, "seed": seed, "rounds": rounds, "window": window, "files": {}}
    for kind in kinds:
        words = np.array([pack_packet(int(sx[i]), 0, i if kind in ("sidecar", "seqno") else 0, i // window, FLAG_VALID) for i in range(rounds)], dtype="<u8")
        path = os.path.join(outdir, f"{name}_{seed}_{kind}.bin"); words.tofile(path)
        meta["files"][kind] = {"path": os.path.basename(path), "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()}
        if kind == "sidecar":
            tp = os.path.join(outdir, f"{name}_{seed}_{kind}.truth.u16"); err.astype("<u2").tofile(tp)
            meta["files"][kind]["truth"] = {"path": os.path.basename(tp), "sha256": hashlib.sha256(open(tp, "rb").read()).hexdigest()}
    meta["exact_static_failures_expected"] = int(sum(1 for e in err if ler_logical_failure(int(e))))
    json.dump(meta, open(os.path.join(outdir, f"{name}_{seed}.meta.json"), "w"), indent=1)
    return meta


def ler_logical_failure(e, table=None):
    """1 if the static decoder leaves a logical error on this true error pattern."""
    t = _static_table_cached() if table is None else table
    return int(logical_of(e) != int(t[syndrome_of(e)]))


if __name__ == "__main__":
    for n in ("correlated_noise", "alias_single_hot_matched", "heldout_multi_pair_12_67", "heldout_alias_single_08"):
        r = reference(n); print(f"{n:28s} static {100*r['static']:.3f}%  optimal {100*r['optimal']:.3f}%  pair-rule table {100*r['pair_rule']:.3f}%")
    d1 = np.abs(reference("correlated_noise")["p_syndrome"] - reference("alias_single_hot_matched")["p_syndrome"]).max()
    d2 = np.abs(reference("heldout_multi_pair_12_67")["p_syndrome"] - reference("heldout_alias_single_08")["p_syndrome"]).max()
    print(f"histogram identity: matched single vs pair max |dP(s)| = {d1:.1e}; held-out single vs pair = {d2:.1e}")
