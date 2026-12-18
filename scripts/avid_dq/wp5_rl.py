"""WP5 Candidate 5 (Dueling Double DQN) & Candidate 6 (R2D2 with Burn-In + Prioritized Sequence Replay)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.models.r2d2_network import ACTION_DEFINITIONS, R2D2Network
from training.rewards.noise_aware_reward import compute_noise_aware_reward


def torch_h(z: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    zd = z.double()
    out = torch.sign(zd) * (torch.sqrt(torch.abs(zd) + 1.0) - 1.0) + eps * zd
    return out.to(z.dtype)


def torch_h_inv(y: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    yd = y.double()
    abs_y = torch.abs(yd)
    inner = (torch.sqrt(1.0 + 4.0 * eps * (abs_y + 1.0 + eps)) - 1.0) / (2.0 * eps)
    out = torch.sign(yd) * (inner * inner - 1.0)
    return out.to(y.dtype)


class DuelingDQNNet(nn.Module):
    """Candidate 5: Feed-forward Dueling Double DQN (zero recurrent state)."""

    def __init__(self, obs_dim: int, num_actions: int = 6, hidden_dim: int = 96) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.val = nn.Sequential(nn.Linear(hidden_dim, 48), nn.GELU(), nn.Linear(48, 1))
        self.adv = nn.Sequential(nn.Linear(hidden_dim, 48), nn.GELU(), nn.Linear(48, num_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        v = self.val(h)
        a = self.adv(h)
        return v + (a - a.mean(dim=-1, keepdim=True))


class R2D2PyTorchNet(nn.Module):
    """Candidate 6: Recurrent Dueling Q-Network trained with sequence burn-in + PER + h(z)."""

    def __init__(self, obs_dim: int, hidden_dim: int = 64, num_actions: int = 6) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Sequential(nn.Linear(obs_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.val = nn.Sequential(nn.Linear(hidden_dim, 48), nn.GELU(), nn.Linear(48, 1))
        self.adv = nn.Sequential(nn.Linear(hidden_dim, 48), nn.GELU(), nn.Linear(48, num_actions))

    def forward_seq(
        self,
        obs_seq: torch.Tensor,
        hc: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        x = self.in_proj(obs_seq)
        out, next_hc = self.lstm(x, hc)
        v = self.val(out)
        a = self.adv(out)
        return v + (a - a.mean(dim=-1, keepdim=True)), next_hc

    def step(
        self,
        obs_t: torch.Tensor,
        hc: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        q_seq, next_hc = self.forward_seq(obs_t.unsqueeze(1), hc)
        return q_seq.squeeze(1), next_hc


@dataclass
class EpisodeSeq:
    obs: np.ndarray      # (T, obs_dim)
    actions: np.ndarray  # (T,)
    rewards: np.ndarray  # (T,)
    next_obs: np.ndarray # (T, obs_dim)
    dones: np.ndarray    # (T,)
    priority: float = 1.0


class PrioritizedSequenceReplay:
    """Sequence-level prioritized replay buffer for R2D2 burn-in training."""

    def __init__(self, capacity: int = 1000, alpha: float = 0.6) -> None:
        self.capacity = capacity
        self.alpha = alpha
        self.episodes: Deque[EpisodeSeq] = deque(maxlen=capacity)

    def add(self, ep: EpisodeSeq) -> None:
        self.episodes.append(ep)

    def __len__(self) -> int:
        return len(self.episodes)

    def sample(
        self, batch_size: int, seq_len: int, beta: float, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        eps = list(self.episodes)
        prios = np.array([max(1e-4, e.priority) ** self.alpha for e in eps], dtype=np.float64)
        probs = prios / np.sum(prios)
        idxs = rng.choice(len(eps), size=batch_size, replace=(len(eps) < batch_size), p=probs)
        weights = (len(eps) * probs[idxs]) ** (-beta)
        weights = (weights / np.max(weights)).astype(np.float32)

        obs_b, act_b, rew_b, nobs_b, done_b = [], [], [], [], []
        for idx in idxs:
            e = eps[int(idx)]
            t_len = len(e.actions)
            if t_len <= seq_len:
                start = 0
                sl = slice(0, seq_len)
            else:
                start = int(rng.integers(0, t_len - seq_len + 1))
                sl = slice(start, start + seq_len)
            obs_b.append(e.obs[sl])
            act_b.append(e.actions[sl])
            rew_b.append(e.rewards[sl])
            nobs_b.append(e.next_obs[sl])
            done_b.append(e.dones[sl])
        return (
            np.stack(obs_b).astype(np.float32),
            np.stack(act_b).astype(np.int64),
            np.stack(rew_b).astype(np.float32),
            np.stack(nobs_b).astype(np.float32),
            np.stack(done_b).astype(np.float32),
            weights,
            idxs,
        )

    def update_priorities(self, idxs: np.ndarray, td_abs: np.ndarray) -> None:
        eps_list = list(self.episodes)
        for idx, td in zip(idxs, td_abs):
            if 0 <= int(idx) < len(eps_list):
                eps_list[int(idx)].priority = float(max(1e-4, td))


class GoogleCalibratedSimEnv:
    """Interactive non-stationary d=3 QEC environment calibrated STRICTLY from train-fold Google statistics."""

    def __init__(self, train_stats: Dict[str, Any], seed: int = 2026) -> None:
        self.train_stats = train_stats
        self.rng = np.random.default_rng(seed)
        self.base_bnd = float(train_stats.get("bnd_p_det", 0.073))
        self.base_bulk = float(train_stats.get("bulk_p_det", 0.144))
        self.base_ler = float(train_stats.get("mean_ler", 0.285))
        self.acf1 = float(train_stats.get("acf1", 0.115))
        self.obs_dim = 18
        self.reset()

    def reset(self, regime: Optional[str] = None) -> np.ndarray:
        if regime is None:
            regime = str(self.rng.choice(["stationary", "correlated", "drift", "burst"]))
        self.regime = regime
        self.t = 0
        self.max_steps = 25
        self.prev_action = 0
        self.tls_bias = 0.0
        self.drift_phase = float(self.rng.uniform(0.0, 2.0 * np.pi))
        self.burst_active = 0
        self.det_hist = np.full(8, self.base_bulk, dtype=np.float32)
        self.acf_est = float(self.acf1)
        self.ler_ema = float(self.base_ler)
        self.recal_timer = 0
        return self._build_obs(0.0)

    def _build_obs(self, rate_jump: float) -> np.ndarray:
        act_oh = np.zeros(6, dtype=np.float32)
        act_oh[self.prev_action] = 1.0
        meta = np.array(
            [
                float(np.mean(self.det_hist)),
                float(np.std(self.det_hist)),
                float(self.acf_est),
                float(rate_jump),
                float(self.ler_ema),
                float(self.t / max(1, self.max_steps)),
                float(self.recal_timer / 10.0),
                float(self.base_bulk),
                float(self.base_bnd),
                float(self.det_hist[0] - self.det_hist[4]),
                float(self.det_hist[1] - self.det_hist[5]),
                float(self.ler_ema - self.base_ler),
            ],
            dtype=np.float32,
        )
        return np.concatenate([meta, act_oh]).astype(np.float32)

    def step(self, action_id: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        self.t += 1
        prev_mean = float(np.mean(self.det_hist))
        # Latent non-stationary environmental process
        if self.regime == "stationary":
            corr_lvl = 0.25
            drift_lvl = 0.02
            in_burst = False
        elif self.regime == "correlated":
            corr_lvl = 0.85
            drift_lvl = 0.05
            in_burst = False
        elif self.regime == "drift":
            self.tls_bias = 0.35 * np.sin(0.28 * self.t + self.drift_phase) + 0.015 * self.t
            corr_lvl = 0.45
            drift_lvl = max(0.0, float(abs(self.tls_bias)))
            in_burst = False
        else:  # burst
            if self.burst_active > 0:
                self.burst_active -= 1
            elif self.rng.random() < 0.16:
                self.burst_active = int(self.rng.integers(2, 5))
            in_burst = self.burst_active > 0
            corr_lvl = 0.95 if in_burst else 0.30
            drift_lvl = 0.50 if in_burst else 0.05

        noise = self.rng.normal(0.0, 0.018, size=8)
        target_det = self.base_bulk * (1.0 + 0.35 * corr_lvl + 0.45 * drift_lvl) + noise
        self.det_hist = np.clip(0.55 * self.det_hist + 0.45 * target_det, 0.02, 0.45).astype(np.float32)
        rate_jump = float(np.mean(self.det_hist) - prev_mean)
        self.acf_est = float(np.clip(0.7 * self.acf_est + 0.3 * (self.acf1 + 0.22 * corr_lvl), 0.0, 0.95))

        # Static decoder baseline failure probability under latent environment
        p_static = float(np.clip(self.base_ler * (0.94 + 0.18 * corr_lvl + 0.25 * drift_lvl), 0.04, 0.49))

        # Effect of discrete adaptive action (matches AVID ACTION_DEFINITIONS semantics)
        act = ACTION_DEFINITIONS[action_id]
        pair_s = float(act["pair_weight_scale"])
        recal = bool(act["recalibrate"])
        fallback = bool(act["fallback"])
        if recal:
            self.recal_timer = 0
        else:
            self.recal_timer += 1

        mismatch = abs(pair_s - (0.35 + 0.95 * corr_lvl))
        staleness_pen = 0.032 * min(1.0, self.recal_timer / 8.0) * drift_lvl
        if fallback:
            p_act = float(np.clip(p_static * (0.98 if in_burst else 1.03), 0.04, 0.49))
        else:
            benefit = 0.048 * (corr_lvl + drift_lvl) - 0.035 * mismatch - staleness_pen + (0.020 if recal and (in_burst or drift_lvl > 0.2) else 0.0)
            p_act = float(np.clip(p_static - benefit, 0.04, 0.49))

        static_err = int(self.rng.random() < p_static)
        act_err = int(self.rng.random() < p_act)
        self.ler_ema = 0.8 * self.ler_ema + 0.2 * float(act_err)

        rew = float(
            compute_noise_aware_reward(
                action_id=action_id,
                qubit_gains=np.zeros(9, dtype=np.float64),
                ler_action=p_act,
                ler_reference=p_static,
                regime=self.regime,
                prev_action_id=self.prev_action,
                in_burst=in_burst,
                post_burst_recovery=(not in_burst and self.recal_timer <= 1),
                is_corrupted=in_burst,
            )["reward/total_reward"]
        )
        self.prev_action = action_id
        done = self.t >= self.max_steps
        return self._build_obs(rate_jump), rew, done, {
            "static_err": static_err,
            "act_err": act_err,
            "p_static": p_static,
            "p_act": p_act,
        }


def train_dqn_on_env(
    env: Any,
    num_episodes: int,
    seed: int = 2026,
    gamma: float = 0.96,
) -> DuelingDQNNet:
    """Train Candidate 5 (Feedforward Dueling Double DQN with uniform transition replay)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    net = DuelingDQNNet(env.obs_dim, num_actions=6)
    target = DuelingDQNNet(env.obs_dim, num_actions=6)
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    replay: Deque[Tuple[np.ndarray, int, float, np.ndarray, float]] = deque(maxlen=6000)

    total_steps = 0
    for ep in range(num_episodes):
        obs = env.reset()
        done = False
        eps = max(0.05, 0.50 * (1.0 - ep / max(1, int(0.8 * num_episodes))))
        while not done:
            if rng.random() < eps:
                act = int(rng.integers(0, 6))
            else:
                with torch.no_grad():
                    q = net(torch.from_numpy(obs).unsqueeze(0))
                    act = int(q.argmax(dim=-1).item())
            nobs, rew, done, _ = env.step(act)
            replay.append((obs, act, rew, nobs, float(done)))
            obs = nobs
            total_steps += 1
            if len(replay) >= 128 and total_steps % 4 == 0:
                batch = py_rng.sample(list(replay), 64)
                ob = torch.from_numpy(np.stack([b[0] for b in batch]))
                ac = torch.tensor([b[1] for b in batch], dtype=torch.long)
                rw = torch.tensor([b[2] for b in batch], dtype=torch.float32)
                nob = torch.from_numpy(np.stack([b[3] for b in batch]))
                dn = torch.tensor([b[4] for b in batch], dtype=torch.float32)

                q_curr = net(ob).gather(1, ac.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    next_a = net(nob).argmax(dim=1, keepdim=True)
                    q_next = target(nob).gather(1, next_a).squeeze(1)
                    y = rw + gamma * (1.0 - dn) * q_next
                loss = F.smooth_l1_loss(q_curr, y)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
            if total_steps % 120 == 0:
                target.load_state_dict(net.state_dict())
    net.eval()
    return net


def train_r2d2_on_env(
    env: Any,
    num_episodes: int,
    burn_in: int = 5,
    seq_len: int = 16,
    seed: int = 2026,
    gamma: float = 0.96,
) -> R2D2PyTorchNet:
    """Train Candidate 6 (R2D2: LSTM Q-net + Burn-in + Prioritized Sequence Replay + h(z) Target)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = R2D2PyTorchNet(env.obs_dim, hidden_dim=64, num_actions=6)
    target = R2D2PyTorchNet(env.obs_dim, hidden_dim=64, num_actions=6)
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    buf = PrioritizedSequenceReplay(capacity=800, alpha=0.6)

    updates = 0
    for ep in range(num_episodes):
        obs = env.reset()
        done = False
        hc = None
        eps = max(0.05, 0.50 * (1.0 - ep / max(1, int(0.8 * num_episodes))))
        ob_l, ac_l, rw_l, nob_l, dn_l = [], [], [], [], []
        while not done:
            with torch.no_grad():
                q, hc = net.step(torch.from_numpy(obs).unsqueeze(0), hc)
            act = int(rng.integers(0, 6)) if rng.random() < eps else int(q.argmax(dim=-1).item())
            nobs, rew, done, _ = env.step(act)
            ob_l.append(obs); ac_l.append(act); rw_l.append(rew); nob_l.append(nobs); dn_l.append(float(done))
            obs = nobs
        buf.add(
            EpisodeSeq(
                obs=np.stack(ob_l).astype(np.float32),
                actions=np.array(ac_l, dtype=np.int64),
                rewards=np.array(rw_l, dtype=np.float32),
                next_obs=np.stack(nob_l).astype(np.float32),
                dones=np.array(dn_l, dtype=np.float32),
                priority=1.0,
            )
        )
        if len(buf) >= 24:
            beta = min(1.0, 0.4 + 0.6 * ep / max(1, num_episodes))
            obs_b, act_b, rew_b, nobs_b, done_b, w_b, idxs = buf.sample(16, seq_len=seq_len, beta=beta, rng=rng)
            ob_t = torch.from_numpy(obs_b)
            nob_t = torch.from_numpy(nobs_b)
            ac_t = torch.from_numpy(act_b)
            rw_t = torch.from_numpy(rew_b)
            dn_t = torch.from_numpy(done_b)
            iw_t = torch.from_numpy(w_b)

            # Burn-in prefix reconstructs recurrent hidden state cleanly without gradients
            with torch.no_grad():
                _, hc_burn = net.forward_seq(ob_t[:, :burn_in, :])
                _, thc_burn = target.forward_seq(nob_t[:, :burn_in, :])
                hc_burn = (hc_burn[0].detach(), hc_burn[1].detach())
                thc_burn = (thc_burn[0].detach(), thc_burn[1].detach())

            q_eval, _ = net.forward_seq(ob_t[:, burn_in:, :], hc_burn)
            q_act = q_eval.gather(2, ac_t[:, burn_in:].unsqueeze(-1)).squeeze(-1)

            with torch.no_grad():
                q_online_next, _ = net.forward_seq(nob_t[:, burn_in:, :], thc_burn)
                next_a = q_online_next.argmax(dim=2, keepdim=True)
                q_targ_next, _ = target.forward_seq(nob_t[:, burn_in:, :], thc_burn)
                q_next = torch_h_inv(q_targ_next.gather(2, next_a).squeeze(-1))
                y = torch_h(rw_t[:, burn_in:] + gamma * (1.0 - dn_t[:, burn_in:]) * q_next)

            td_err = q_act - y
            loss = (iw_t.unsqueeze(1) * F.smooth_l1_loss(q_act, y, reduction="none")).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            updates += 1
            buf.update_priorities(idxs, td_err.detach().abs().mean(dim=1).numpy())
            if updates % 20 == 0:
                target.load_state_dict(net.state_dict())
    net.eval()
    return net
