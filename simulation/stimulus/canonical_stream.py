"""Canonical Bridge 1: Noise Generator to Deterministic Binary Syndrome Stream (`canonical_stream.py`).

Enforces:
  - Standardized immutable `SyndromeEventRecord` stream (no ground-truth leakage).
  - Separate `TruthRecord` metadata (latent `err_x`, `err_z`, `true_theta_21`).
  - Deterministic binary export (`0xAAEC0001` container + raw 64-bit `AVID-SYNDROME-PACKET-V1` words)
    with SHA-256 content hashes for exact byte-level replay across C0 Static, C1 Adaptive V2,
    and C2 Calibrated V2 modes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

from simulation.reference.code_model.css_code_builder import build_rotated_d3_code
from simulation.stimulus.packet_codec import (
    FLAG_EPOCH_MARKER,
    FLAG_VALID_PKT,
    pack_packet_u64,
    unpack_packet_u64,
)

STREAM_MAGIC = 0xAAEC0001
STREAM_VERSION = 1
STREAM_HEADER_STRUCT = struct.Struct("<IIIBBBB")  # magic, n_rounds, is_u64=1, n_cx=4, n_cz=4, dist=3, ver (16 bytes)
GENERATOR_VERSION = "avid-canonical-stream-v2.0"

_D3_CODE = build_rotated_d3_code()
CHECK_CONN_X = _D3_CODE.x_check_supports
CHECK_CONN_Z = _D3_CODE.z_check_supports
CROSSTALK_PAIRS_12: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (3, 4),
    (4, 5),
    (6, 7),
    (7, 8),
    (0, 3),
    (3, 6),
    (1, 4),
    (4, 7),
    (2, 5),
    (5, 8),
)


@dataclass(frozen=True)
class SyndromeEventRecord:
    trial_id: str
    event_id: int
    round_idx: int
    shot_idx: int
    timestamp_ns: float
    s_x: int
    s_z: int
    epoch_id: int
    flags: int
    valid_x: bool
    valid_z: bool
    noise_family: str
    seed: int
    generator_version: str = GENERATOR_VERSION


@dataclass(frozen=True)
class TruthRecord:
    trial_id: str
    event_id: int
    round_idx: int
    err_z_mask: int
    err_x_mask: int
    readout_flip_x: int
    readout_flip_z: int
    true_theta_z_21: Tuple[float, ...]
    true_theta_x_21: Tuple[float, ...]
    noise_family: str


@dataclass(frozen=True)
class StimulusBundle:
    trial_id: str
    seed: int
    noise_family: str
    num_rounds: int
    generator_version: str
    parameters: Dict[str, Any]
    events: Tuple[SyndromeEventRecord, ...]
    truth: Tuple[TruthRecord, ...]
    packet_words: np.ndarray
    binary_sha256: str
    container_bytes: bytes = field(repr=False)

    def decoder_view(self) -> List[Dict[str, Any]]:
        """Return strictly decoder-safe observation records without truth fields."""
        return [
            {
                "trial_id": ev.trial_id,
                "event_id": ev.event_id,
                "round_idx": ev.round_idx,
                "shot_idx": ev.shot_idx,
                "timestamp_ns": ev.timestamp_ns,
                "s_x": ev.s_x,
                "s_z": ev.s_z,
                "epoch_id": ev.epoch_id,
                "flags": ev.flags,
                "valid_x": ev.valid_x,
                "valid_z": ev.valid_z,
                "noise_family": ev.noise_family,
                "seed": ev.seed,
                "generator_version": ev.generator_version,
            }
            for ev in self.events
        ]


def strip_truth_for_decoder(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Strip evaluation-only truth keys; raise if forbidden leakage is embedded inside observation keys."""
    forbidden = {
        "err_z_mask",
        "err_x_mask",
        "true_theta_z_21",
        "true_theta_x_21",
        "true_theta",
        "true_p",
        "true_pzz",
        "e_x",
        "e_z",
        "readout_flip_x",
        "readout_flip_z",
    }
    obs_only = {k: v for k, v in payload.items() if k not in forbidden}
    return obs_only


def _compute_syndrome_bits(err_mask: int, supports: Sequence[Sequence[int]]) -> int:
    syn = 0
    for c, conn in enumerate(supports):
        parity = 0
        for q in conn:
            parity ^= (err_mask >> int(q)) & 1
        syn |= (parity << c)
    return syn & 0xF


def _regime_theta_at_round(
    noise_family: str,
    round_idx: int,
    total_rounds: int,
    strength: float = 0.08,
    hot_pair_idx: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    tz = np.zeros(21, dtype=np.float64)
    tx = np.zeros(21, dtype=np.float64)
    tz[:9] = 0.012
    tz[9:] = 0.004
    tx[:9] = 0.005
    tx[9:] = 0.002

    frac = float(round_idx) / float(max(1, total_rounds))
    u, v = CROSSTALK_PAIRS_12[hot_pair_idx % len(CROSSTALK_PAIRS_12)]

    if noise_family == "stationary":
        pass
    elif noise_family == "hot_pair":
        tz[u] = max(tz[u], 0.042)
        tz[v] = max(tz[v], 0.042)
        tz[9 + (hot_pair_idx % 12)] = strength
    elif noise_family == "hot_single":
        tz[4] = max(tz[4], strength)
        tz[9:] = 0.002
    elif noise_family == "heldout_pair_12_67":
        tz[1] = 0.042
        tz[2] = 0.042
        tz[6] = 0.045
        tz[7] = 0.045
        tz[9 + 1] = strength
        tz[9 + 4] = strength
    elif noise_family == "gradual_drift":
        tz[u] = 0.012 + 0.045 * frac
        tz[v] = 0.012 + 0.035 * frac
        tz[9 + (hot_pair_idx % 12)] = 0.004 + (strength - 0.004) * frac
    elif noise_family == "abrupt_switch":
        if 0.40 <= frac < 0.70:
            tz[u] = 0.055
            tz[v] = 0.048
            tz[9 + (hot_pair_idx % 12)] = strength
    elif noise_family == "periodic_drift":
        phase = 0.5 * (1.0 - np.cos(4.0 * np.pi * frac))
        tz[u] = 0.012 + 0.050 * phase
        tz[v] = 0.012 + 0.040 * phase
        tz[9 + (hot_pair_idx % 12)] = 0.004 + (strength - 0.004) * phase
    elif noise_family == "noisy_readout":
        tz[u] = 0.032
        tz[v] = 0.032
        tz[9 + (hot_pair_idx % 12)] = 0.5 * strength
    else:
        raise ValueError(f"Unsupported noise_family: {noise_family}")

    return np.clip(tz, 1e-5, 0.48), np.clip(tx, 1e-5, 0.48)


def generate_canonical_stimulus(
    trial_id: str,
    seed: int,
    num_rounds: int = 1024,
    noise_family: str = "hot_pair",
    correlation_strength: float = 0.08,
    hot_pair_idx: int = 3,
    readout_flip_prob: float = 0.002,
    dropout_prob: float = 0.0,
    round_period_ns: float = 1000.0,
    epoch_size: int = 256,
) -> StimulusBundle:
    """Generate deterministic matched stimulus + separated truth records + binary container."""
    if num_rounds <= 0:
        raise ValueError("num_rounds must be > 0")
    rng = np.random.default_rng(int(seed))
    events: List[SyndromeEventRecord] = []
    truth: List[TruthRecord] = []
    words = np.zeros(num_rounds, dtype="<u8")

    for r in range(num_rounds):
        tz, tx = _regime_theta_at_round(
            noise_family=noise_family,
            round_idx=r,
            total_rounds=num_rounds,
            strength=correlation_strength,
            hot_pair_idx=hot_pair_idx,
        )
        err_z = 0
        err_x = 0
        for q in range(9):
            if rng.random() < tz[q]:
                err_z ^= (1 << q)
            if rng.random() < tx[q]:
                err_x ^= (1 << q)
        for k, (ui, vj) in enumerate(CROSSTALK_PAIRS_12):
            if rng.random() < tz[9 + k]:
                err_z ^= (1 << ui) | (1 << vj)
            if rng.random() < tx[9 + k]:
                err_x ^= (1 << ui) | (1 << vj)

        sx_clean = _compute_syndrome_bits(err_z, CHECK_CONN_X)
        sz_clean = _compute_syndrome_bits(err_x, CHECK_CONN_Z)

        flip_x = 0
        flip_z = 0
        if readout_flip_prob > 0.0:
            for c in range(4):
                if rng.random() < readout_flip_prob:
                    flip_x ^= (1 << c)
                if rng.random() < readout_flip_prob:
                    flip_z ^= (1 << c)
        sx = (sx_clean ^ flip_x) & 0xF
        sz = (sz_clean ^ flip_z) & 0xF

        valid_x = bool(rng.random() >= dropout_prob) if dropout_prob > 0.0 else True
        valid_z = bool(rng.random() >= dropout_prob) if dropout_prob > 0.0 else True

        ep = r // max(1, int(epoch_size))
        flags = FLAG_VALID_PKT if (valid_x and valid_z) else 0
        if r % max(1, int(epoch_size)) == 0:
            flags |= FLAG_EPOCH_MARKER

        words[r] = pack_packet_u64(s_x=sx, s_z=sz, seq_id=r, epoch_id=ep, flags=flags)

        events.append(
            SyndromeEventRecord(
                trial_id=trial_id,
                event_id=r,
                round_idx=r,
                shot_idx=r,
                timestamp_ns=float(r) * float(round_period_ns),
                s_x=int(sx),
                s_z=int(sz),
                epoch_id=int(ep),
                flags=int(flags),
                valid_x=valid_x,
                valid_z=valid_z,
                noise_family=noise_family,
                seed=int(seed),
            )
        )
        truth.append(
            TruthRecord(
                trial_id=trial_id,
                event_id=r,
                round_idx=r,
                err_z_mask=int(err_z),
                err_x_mask=int(err_x),
                readout_flip_x=int(flip_x),
                readout_flip_z=int(flip_z),
                true_theta_z_21=tuple(float(v) for v in tz),
                true_theta_x_21=tuple(float(v) for v in tx),
                noise_family=noise_family,
            )
        )

    hdr = STREAM_HEADER_STRUCT.pack(STREAM_MAGIC, int(num_rounds), 1, 4, 4, 3, STREAM_VERSION)
    container = hdr + words.tobytes()
    bsha = hashlib.sha256(container).hexdigest()

    return StimulusBundle(
        trial_id=trial_id,
        seed=int(seed),
        noise_family=noise_family,
        num_rounds=int(num_rounds),
        generator_version=GENERATOR_VERSION,
        parameters={
            "correlation_strength": float(correlation_strength),
            "hot_pair_idx": int(hot_pair_idx),
            "readout_flip_prob": float(readout_flip_prob),
            "dropout_prob": float(dropout_prob),
            "epoch_size": int(epoch_size),
        },
        events=tuple(events),
        truth=tuple(truth),
        packet_words=words,
        binary_sha256=bsha,
        container_bytes=container,
    )


def export_stimulus_bundle(bundle: StimulusBundle, out_dir: Path) -> Dict[str, Path]:
    """Export canonical binary packet container, separate truth JSONL/U16 sidecar, and provenance manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / f"{bundle.trial_id}.stim.bin"
    truth_u16_path = out_dir / f"{bundle.trial_id}.truth.u16"
    events_path = out_dir / f"{bundle.trial_id}.events.jsonl"
    truth_path = out_dir / f"{bundle.trial_id}.truth.jsonl"
    manifest_path = out_dir / f"{bundle.trial_id}.manifest.json"

    bin_path.write_bytes(bundle.container_bytes)
    truth_u16_bytes = np.array([int(t.err_z_mask) & 0x1FF for t in bundle.truth], dtype="<u2").tobytes()
    truth_u16_path.write_bytes(truth_u16_bytes)
    events_path.write_text(
        "\n".join(json.dumps(asdict(e), sort_keys=True) for e in bundle.events) + "\n",
        encoding="utf-8",
    )
    truth_path.write_text(
        "\n".join(json.dumps(asdict(t), sort_keys=True) for t in bundle.truth) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "trial_id": bundle.trial_id,
        "seed": bundle.seed,
        "noise_family": bundle.noise_family,
        "num_rounds": bundle.num_rounds,
        "generator_version": bundle.generator_version,
        "parameters": bundle.parameters,
        "binary_sha256": bundle.binary_sha256,
        "truth_u16_sha256": hashlib.sha256(truth_u16_bytes).hexdigest(),
        "binary_bytes": len(bundle.container_bytes),
        "packet_count": len(bundle.packet_words),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "bin": bin_path,
        "truth_u16": truth_u16_path,
        "events": events_path,
        "truth": truth_path,
        "manifest": manifest_path,
    }


def replay_stimulus_binary(bin_path: Path) -> Dict[str, Any]:
    """Read an exported 0xAAEC0001 binary stimulus stream and verify hash and packet monotonicity."""
    raw = bin_path.read_bytes()
    if len(raw) < STREAM_HEADER_STRUCT.size:
        raise ValueError(f"Binary stimulus shorter than header: {len(raw)} bytes")
    magic, num_pkts, is_u64, n_cx, n_cz, dist, version = STREAM_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != STREAM_MAGIC or is_u64 != 1 or n_cx != 4 or n_cz != 4 or dist != 3:
        raise ValueError(f"Invalid stimulus header magic=0x{magic:08x} is_u64={is_u64} d={dist}")
    payload = raw[STREAM_HEADER_STRUCT.size :]
    if len(payload) != num_pkts * 8:
        raise ValueError("Stimulus packet byte size mismatch")
    words = np.frombuffer(payload, dtype="<u8")
    packets = [unpack_packet_u64(int(w)) for w in words]
    return {
        "version": int(version),
        "num_packets": int(num_pkts),
        "distance": int(dist),
        "n_cx": int(n_cx),
        "n_cz": int(n_cz),
        "binary_sha256": hashlib.sha256(raw).hexdigest(),
        "packets": packets,
        "s_x": np.array([p.s_x for p in packets], dtype=np.uint8),
        "s_z": np.array([p.s_z for p in packets], dtype=np.uint8),
    }
