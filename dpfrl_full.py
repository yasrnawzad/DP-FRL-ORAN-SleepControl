"""
dpfrl_full.py  --  single-file version (simulation + experiments + statistics + figures)
=====================================================================================
Run:
  python dpfrl_full.py --seeds 10 --episodes 100 --rollouts 50 --jobs 2 --out results
  python dpfrl_full.py --seeds 2 --episodes 20 --rollouts 2            (quick check)
  python dpfrl_full.py --methods dpfrl --eps-sweep 0.5 1 2 5 50 --seeds 5
  python dpfrl_full.py --methods dpfrl frl --rings 1 2 3 --seeds 5
  python dpfrl_full.py --methods dpfrl --dp-level client --seeds 5   (old client-level DP)
  python dpfrl_full.py --methods fed_td3 --seeds 20   (Fed-TD3 baseline, adapted from
                                                       Liang et al. 2026)
  python dpfrl_full.py --methods fed_td3 --seeds 10 --episodes 300     (longer training)
  python dpfrl_full.py --traffic milan_traffic.npz --seeds 20   (real traffic; the file is
                                                       built by milan_prepare.py)
DP-FRL default: record-level DP-SGD inside each cell (privacy unit = one
stored 15-min transition); FedAvg over O1 is post-processing of the DP models.
Privacy scope: the O1 guarantee covers ONE stored transition, not a load sample.
Training days are replayed when episodes > train_days, so one load sample can
enter several transitions and several Xn reports (see privacy_report).
v3 changes: Xn flags come from each cell's own load sample (one sample -> at
most one RR report per pass over its day); Central DQN uses per-cell rewards, double-DQN, Huber
loss, grad clipping and soft targets; membership-inference attack (plain and
calibrated) on the models uploaded in the last round -> mia_auc columns.
Requires: numpy, scipy, matplotlib
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Configuration (defaults = Table 2 of the paper unless noted)
# ---------------------------------------------------------------------------
@dataclass
class Config:
    # network
    rings: int = 2                  # 2 rings -> 19 cells (1 -> 7, 3 -> 37)
    isd: float = 500.0              # m
    fc_ghz: float = 3.5
    bandwidth: float = 100e6        # Hz
    ptx_dbm: float = 46.0           # 40 W
    bs_gain_db: float = 15.0        # BS antenna gain
    noise_figure_db: float = 7.0    # UE noise figure
    shadow_db: float = 8.0
    h_bs: float = 25.0
    h_ut: float = 1.5
    min_dist: float = 35.0
    sinr_min_db: float = -6.0       # below this the UE is out of coverage
    se_max: float = 7.4             # bps/Hz cap (256-QAM)
    ue_min: int = 5
    ue_max: int = 60
    # time
    steps_per_day: int = 96         # 15-min epochs
    # power model, eq. (4)
    p_max: float = 40.0
    p_static: tuple = (500.0, 150.0, 30.0)
    alpha: tuple = (4.7, 0.8, 0.0)
    c_sw: tuple = (0.0, 0.2, 1.0)
    rho_light: float = 0.25
    # QoS
    d_max_ms: float = 10.0
    pkt_bytes: float = 50e3         # 50 kB packets
    proc_delay_ms: float = 1.0
    delay_cap_ms: float = 100.0
    fast_fading: bool = False       # Rayleigh averages out over a 15-min epoch
                                    # (ergodic SE); True = one i.i.d. draw per epoch
    rate_tol: float = 0.9           # UE violated if served < rate_tol * demand
    # xApp guardrails
    guardrails: bool = True
    rho_thresh: float = 0.85
    max_wakeups: int = 4
    # reward, eq. (6)
    w: tuple = (1.0, 5.0, 2.5, 1.5, 0.8)
    reward_mode: str = "paper"      # "paper": R_i/P_i ; "global": cluster EE
    dual_ascent: bool = True
    eta_lambda: float = 100.0
    qos_target: float = 0.005
    # Xn neighbour congestion flags
    nbr_mode: str = "rr"            # "rr" (privatized), "exact", "none"
    nbr_flag_thresh: float = 0.70
    # flag source: "demand" = the cell's own measured load record rho_i(t), so
    # every 15-min record enters at most ONE Xn report per pass over its day
    # (a day replayed r times gives r reports, i.e. r * eps_xn_step in total);
    # "util" = post-sleep PRB utilisation (old behaviour; depends on neighbours).
    nbr_flag_src: str = "demand"
    nbr_period_steps: int = 16      # every 4 h
    nbr_window: int = 4
    eps_xn_step: float = 0.12
    # DQN
    hidden: tuple = (64, 64)
    lr: float = 1e-3
    gamma: float = 0.95
    batch: int = 64
    buffer: int = 50_000
    target_every: int = 10
    warmup: int = 500
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay_episodes: int = 40
    episodes: int = 100
    # federation / DP
    agg_every: int = 5              # episodes per round -> R = 20
    clip_c: float = 0.50
    target_eps_o1: Optional[float] = 2.0   # None = no DP (frl)
    delta: float = 1e-5
    noise_multiplier: Optional[float] = None  # if None, calibrated from target eps
    fed_layers: str = "all"         # "all" or "last"
    # DP level: "record" = DP-SGD inside every cell's local agent; the privacy
    # unit is one stored transition. Adjacency: one transition is replaced by an
    # empty record with zero gradient, so the sensitivity is dp_clip. FedAvg of
    # the DP-trained models over O1 is then post-processing (no extra noise).
    # "client" = old client-level Gaussian noise on the FedAvg update (kept for
    # comparison; with N=19 cells it destroys the model at small eps).
    dp_level: str = "record"
    dp_clip: float = 1.0            # per-sample gradient clipping norm
    dp_batch: int = 128             # expected Poisson batch size
    dp_warmup: int = 2000           # records before the first DP-SGD step
    dp_train_every: int = 4         # one DP-SGD step every k env steps
    # central DQN
    central_hidden: tuple = (256, 256, 128)
    central_lr: float = 5e-4
    central_batch: int = 128
    central_stable: bool = True     # Huber loss + global grad-norm clip + soft
                                    # (Polyak) target + double-DQN targets
    central_huber: float = 1.0
    central_grad_clip: float = 10.0
    central_tau: float = 0.01
    central_reward: str = "local"   # "local": head i regresses on cell i's reward
                                    # (value decomposition with per-cell credit);
                                    # "global": every head on the cluster mean
    central_updates: int = 1        # gradient steps per env step
    # Fed-TD3 baseline (adapted from Liang et al. 2026, IEEE TGCN, arXiv:2604.00201)
    td3_modes: int = 3              # 3 = three-state extension; 2 = active / deep sleep
                                    # with the 0.5 threshold of the original
    td3_hidden: tuple = (64, 64)    # matched to the DQN agents (original: 512-256-128)
    td3_lr_actor: float = 1e-3      # original 1e-4; 1e-3 did better on validation days
                                    # (preliminary check, seeds 100-101, not test days)
    td3_lr_critic: float = 1e-3     # original value
    td3_batch: int = 128            # original value
    td3_tau: float = 0.01           # original value
    # not reported in the original -> defaults of Fujimoto et al. 2018, rescaled
    # from the action range [-1, 1] to [0, 1]
    td3_expl_sigma: float = 0.05
    td3_target_sigma: float = 0.10
    td3_noise_clip: float = 0.25
    td3_policy_delay: int = 2
    # traffic
    n_commercial: int = 7
    train_days: int = 45
    val_days: int = 7
    test_days: int = 8
    noniid_sigma: float = 0.15
    day_sigma: float = 0.12
    step_sigma: float = 0.08
    traffic_file: str = ""          # .npz from milan_prepare.py ("" = synthetic traffic)
    # evaluation
    eval_rollouts: int = 50

    @property
    def n_cells(self) -> int:
        return 1 + 3 * self.rings * (self.rings + 1)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def hex_layout(rings: int, isd: float):
    coords = []
    for q in range(-rings, rings + 1):
        for r in range(max(-rings, -q - rings), min(rings, -q + rings) + 1):
            coords.append((q, r))
    coords.sort(key=lambda c: (max(abs(c[0]), abs(c[1]), abs(-c[0] - c[1])), c))
    xy = np.array([[isd * (q + r / 2.0), isd * (r * math.sqrt(3) / 2.0)] for q, r in coords])
    ring = np.array([max(abs(q), abs(r), abs(-q - r)) for q, r in coords])
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    nbrs = [list(np.where((d[i] > 1) & (d[i] < 1.01 * isd))[0]) for i in range(len(xy))]
    return xy, ring, nbrs


def sample_in_hex(rng, n, center, radius):
    out = np.empty((0, 2))
    while len(out) < n:
        p = rng.uniform(-radius, radius, size=(2 * n + 8, 2))
        ok = (np.abs(p[:, 0]) <= radius * math.sqrt(3) / 2) & \
             (np.abs(p[:, 1]) + np.abs(p[:, 0]) / math.sqrt(3) <= radius)
        out = np.vstack([out, p[ok]])
    return out[:n] + center


# ---------------------------------------------------------------------------
# Traffic
# ---------------------------------------------------------------------------
def _circ(h, c):
    d = np.abs(h - c)
    return np.minimum(d, 24 - d)


def base_profiles(steps=96):
    h = np.arange(steps) * 24.0 / steps
    sig = lambda x: 1 / (1 + np.exp(-x))
    bump = lambda c, w: np.exp(-0.5 * (_circ(h, c) / w) ** 2)
    commercial = 0.04 + 0.70 * sig((h - 8.5) / 0.7) * sig((18.5 - h) / 0.7)
    residential = 0.04 + 0.22 * bump(8.0, 1.3) + 0.28 * sig((h - 9.5) / 0.8) * sig((17.0 - h) / 0.8) \
        + 0.42 * bump(20.0, 1.8)
    return np.clip(commercial, 0, 1), np.clip(residential, 0, 1)


class Traffic:
    """Per-cell daily demand matrices rho_dem[day, step, cell] for each split.

    Synthetic by default. With cfg.traffic_file (built by milan_prepare.py from
    the Telecom Italia Milan data) seed s uses cluster s of that file, with the
    days split in time order into training, validation and test days.
    """

    def __init__(self, cfg: Config, n_cells: int, ring: np.ndarray, seed: int):
        self.cfg = cfg
        if cfg.traffic_file:
            with np.load(cfg.traffic_file) as z:
                load, com_c, split = z["load"], z["is_com"], [int(v) for v in z["split"]]
            if seed >= len(load) or load.shape[3] != n_cells or split != [cfg.train_days, cfg.val_days, cfg.test_days]:
                raise ValueError(f"{cfg.traffic_file}: {len(load)} clusters of {load.shape[3]} cells, split {split}; "
                                 f"requested seed {seed}, {n_cells} cells")
            x, (a, b, _) = load[seed].astype(float), split
            self.is_com = com_c[seed].copy()
            self.splits = {"train": x[:a], "val": x[a:a + b], "test": x[a + b:]}
            return
        rng = np.random.default_rng(10_000 + seed)
        com, res = base_profiles(cfg.steps_per_day)
        # commercial core = innermost cells
        self.is_com = np.zeros(n_cells, bool)
        self.is_com[np.argsort(ring, kind="stable")[: min(cfg.n_commercial, n_cells)]] = True
        cell_scale = np.exp(rng.normal(0, cfg.noniid_sigma, n_cells))
        cell_shift = rng.integers(-2, 3, n_cells)  # +-30 min phase non-IID
        base = np.stack([np.roll(com if self.is_com[i] else res, cell_shift[i]) for i in range(n_cells)], 1)
        self.base = base * cell_scale

        def make(ndays, rs):
            r = np.random.default_rng(rs)
            out = np.empty((ndays, cfg.steps_per_day, n_cells))
            for d in range(ndays):
                weekend = (d % 7) in (5, 6)
                day_f = np.exp(r.normal(0, cfg.day_sigma))
                prof = self.base.copy()
                if weekend:
                    prof[:, self.is_com] *= 0.6
                    prof[:, ~self.is_com] *= 1.1
                e = np.zeros(n_cells)
                for t in range(cfg.steps_per_day):  # AR(1) multiplicative noise
                    e = 0.8 * e + r.normal(0, cfg.step_sigma, n_cells)
                    out[d, t] = prof[t] * day_f * np.exp(e)
            return np.clip(out, 0.01, 1.0)

        self.splits = {"train": make(cfg.train_days, rng.integers(1 << 30)),
                       "val": make(cfg.val_days, rng.integers(1 << 30)),
                       "test": make(cfg.test_days, rng.integers(1 << 30))}

    def from_array(self, split: str, arr: np.ndarray):
        self.splits[split] = np.clip(arr, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
class RANEnvironment:
    def __init__(self, cfg: Config, seed: int):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.xy, self.ring, self.nbrs = hex_layout(cfg.rings, cfg.isd)
        self.N = len(self.xy)
        self.radius = cfg.isd / math.sqrt(3)
        self.traffic = Traffic(cfg, self.N, self.ring, seed)
        self.noise_mw = 10 ** ((-174 + 10 * math.log10(cfg.bandwidth) + cfg.noise_figure_db) / 10)
        self.ptx_mw = 10 ** (cfg.ptx_dbm / 10)
        self.ee_ref = cfg.bandwidth * 3.0 / (cfg.p_static[0] + cfg.alpha[0] * cfg.p_max)
        # anchor set for time-of-day schedule: centre + 3 symmetric outer cells
        outer = np.where(self.ring == self.ring.max())[0]
        ang = np.arctan2(self.xy[outer, 1], self.xy[outer, 0])
        picks = [outer[np.argmin(np.abs(np.angle(np.exp(1j * (ang - a)))))] for a in (0, 2 * np.pi / 3, -2 * np.pi / 3)]
        self.anchors = sorted(set([0] + picks))
        self.p_rr = None
        self.set_xn_eps(cfg.eps_xn_step)

    def set_xn_eps(self, eps):
        self.p_rr = 1.0 if eps is None or np.isinf(eps) else math.exp(eps) / (1 + math.exp(eps))

    # ---------------- episode control ----------------
    def reset(self, split: str, day: int):
        self.day = self.traffic.splits[split][day]
        self.t = 0
        self.prev_mode = np.zeros(self.N, int)
        self.prev_off = np.zeros(self.N)
        self.last_util = self.day[0].copy()
        self.last_dem = self.day[0].copy()
        self.last_q = np.zeros(self.N)
        self.flag_hist = [np.zeros(self.N) for _ in range(self.cfg.nbr_window)]
        self._report_flags()
        return self.observe()

    def _flag_source(self):
        return self.last_dem if self.cfg.nbr_flag_src == "demand" else self.last_util

    def _report_flags(self):
        self.n_reports = getattr(self, "n_reports", 0) + 1
        true_flag = (self._flag_source() > self.cfg.nbr_flag_thresh).astype(float)
        if self.cfg.nbr_mode == "rr" and self.p_rr < 1.0:
            keep = self.rng.random(self.N) < self.p_rr
            flag = np.where(keep, true_flag, 1 - true_flag)
        else:
            flag = true_flag
        self.flag_hist = self.flag_hist[1:] + [flag]

    def nbr_estimate(self):
        if self.cfg.nbr_mode == "none":
            return np.zeros(self.N)
        if self.cfg.nbr_mode == "exact":
            f = (self._flag_source() > self.cfg.nbr_flag_thresh).astype(float)
            return np.array([f[n].mean() for n in self.nbrs])
        H = np.array(self.flag_hist)  # (window, N)
        p = self.p_rr
        est = np.empty(self.N)
        for i, n in enumerate(self.nbrs):
            m = H[:, n].mean()
            est[i] = (m - (1 - p)) / (2 * p - 1) if p > 0.5 else 0.0
        return np.clip(est, 0, 1)

    def observe(self):
        t = self.t % self.cfg.steps_per_day
        ph = 2 * np.pi * t / self.cfg.steps_per_day
        s = np.stack([self.day[t], self.last_q, self.nbr_estimate(),
                      np.full(self.N, math.sin(ph)), np.full(self.N, math.cos(ph)),
                      self.prev_mode / 2.0], 1)
        return s.astype(np.float32)

    # ---------------- radio ----------------
    def _draw_ues(self, rho_dem):
        cfg = self.cfg
        M = np.round(cfg.ue_min + (cfg.ue_max - cfg.ue_min) * rho_dem).astype(int)
        home = np.repeat(np.arange(self.N), M)
        pos = np.vstack([sample_in_hex(self.rng, M[i], self.xy[i], self.radius) for i in range(self.N)])
        d2 = np.linalg.norm(pos[:, None] - self.xy[None], axis=-1)
        d2 = np.maximum(d2, cfg.min_dist)
        d3 = np.sqrt(d2 ** 2 + (cfg.h_bs - cfg.h_ut) ** 2)
        pl = 13.54 + 39.08 * np.log10(d3) + 20 * math.log10(cfg.fc_ghz) - 0.6 * (cfg.h_ut - 1.5)
        sh = self.rng.normal(0, cfg.shadow_db, pl.shape)
        g = 10 ** ((cfg.bs_gain_db - pl - sh) / 10)
        if cfg.fast_fading:
            g = g * self.rng.exponential(1.0, pl.shape)
        g = g * self.ptx_mw
        drop = home                     # cell where the UE was dropped (its demand)
        home = np.argmax(g, 1)          # best-server association (RSRP)
        return M, drop, home, g

    def _se(self, rx, serv, act):
        """Spectral efficiency of each UE at its serving cell given activity."""
        U = rx.shape[0]
        sig = rx[np.arange(U), serv]
        interf = rx @ act - sig * act[serv]
        sinr = sig / (self.noise_mw + interf)
        se = np.minimum(np.log2(1 + sinr), self.cfg.se_max)
        covered = sinr >= 10 ** (self.cfg.sinr_min_db / 10)
        return np.where(covered, se, 0.0), covered

    def _associate(self, modes, rx, home, demand, rho_dem):
        cfg, N, U = self.cfg, self.N, len(home)
        B = cfg.bandwidth
        act = np.where(modes == 0, np.minimum(1.0, rho_dem + 0.2), np.where(modes == 1, cfg.rho_light, 0.0))
        serv = home.copy()
        for _ in range(2):  # fixed-point on interference
            se_home, _ = self._se(rx, home, act)
            serv = home.copy()
            offl = np.zeros(U, bool)
            for i in np.where(modes == 2)[0]:
                offl[home == i] = True
            for i in np.where(modes == 1)[0]:  # keep cheapest UEs up to rho_light
                idx = np.where(home == i)[0]
                need = np.where(se_home[idx] > 0, demand[idx] / (B * np.maximum(se_home[idx], 1e-9)), np.inf)
                order = idx[np.argsort(need)]
                cum = np.cumsum(np.sort(need))
                offl[order[cum > cfg.rho_light]] = True
            active = np.where(modes == 0)[0]
            if len(active) and offl.any():
                cand = rx[np.ix_(offl, active)]
                serv[offl] = active[np.argmax(cand, 1)]
            elif offl.any():
                serv[offl] = -1
            ok = serv >= 0
            se = np.zeros(U); cov = np.zeros(U, bool)
            se[ok], cov[ok] = self._se(rx[ok], serv[ok], act)
            need = np.where(se > 0, demand / (B * np.maximum(se, 1e-9)), 0.0)
            load = np.bincount(serv[ok], weights=need[ok], minlength=N)
            cap = np.where(modes == 0, 1.0, np.where(modes == 1, cfg.rho_light, 0.0))
            act = np.where(modes == 2, 0.0, np.minimum(load, cap))
        return dict(serv=serv, se=se, cov=cov & ok, need=need, load=load, cap=cap, offl=offl, act=act)

    def step(self, actions):
        cfg, N = self.cfg, self.N
        t = self.t % cfg.steps_per_day
        rho_dem = self.day[t]
        modes = np.asarray(actions, int).copy()
        M, drop, home, rx = self._draw_ues(rho_dem)
        U = len(home)
        M = np.maximum(np.bincount(home, minlength=N), 1)
        # demand = PRB share the UE would need under the always-active network
        se_ref, _ = self._se(rx, home, np.minimum(1.0, rho_dem))
        demand = (rho_dem / np.bincount(drop, minlength=N))[drop] * cfg.bandwidth * np.maximum(se_ref, 0.0)
        wakeups = 0
        if cfg.guardrails and not (modes == 0).any():
            modes[np.argmax(rho_dem)] = 0; wakeups += 1
        a = self._associate(modes, rx, home, demand, rho_dem)
        while cfg.guardrails and wakeups < cfg.max_wakeups:
            over = np.where((modes == 0) & (a["load"] > cfg.rho_thresh))[0]
            uncovered = (~a["cov"]).sum() > 0.02 * U
            if not len(over) and not uncovered:
                break
            if len(over):  # wake the sleeper that pushed most load onto the hot cell
                c = over[np.argmax(a["load"][over])]
                m = a["offl"] & (a["serv"] == c)
                if not m.any():
                    break
                contrib = np.bincount(home[m], weights=a["need"][m], minlength=N)
                contrib[modes == 0] = 0
                if contrib.max() <= 0:
                    break
                modes[np.argmax(contrib)] = 0
            else:
                lost = np.bincount(home[~a["cov"]], minlength=N).astype(float)
                lost[modes == 0] = 0
                if lost.max() <= 0:
                    break
                modes[np.argmax(lost)] = 0
            wakeups += 1
            a = self._associate(modes, rx, home, demand, rho_dem)

        serv, se, cov, need, load, cap = a["serv"], a["se"], a["cov"], a["need"], a["load"], a["cap"]
        scale = np.where(load > cap, cap / np.maximum(load, 1e-12), 1.0)
        served = np.where(cov, demand * scale[np.maximum(serv, 0)], 0.0)
        util = np.minimum(load, cap)
        # delay: M/G/1-PS per cell, normalised to the cell's capacity
        rel = np.where(cap > 0, load / np.maximum(cap, 1e-12), 0.0)
        cell_se = np.bincount(serv[cov], weights=se[cov], minlength=N) / np.maximum(np.bincount(serv[cov], minlength=N), 1)
        c_rate = np.maximum(cap, 1e-3) * cfg.bandwidth * np.maximum(cell_se, 0.1)
        svc = cfg.pkt_bytes * 8 / c_rate * 1e3
        cell_delay = np.where(rel < 0.999, svc / np.maximum(1 - rel, 1e-3), cfg.delay_cap_ms)
        cell_delay = np.minimum(cell_delay + cfg.proc_delay_ms, cfg.delay_cap_ms)
        ue_delay = np.where(cov, cell_delay[np.maximum(serv, 0)], cfg.delay_cap_ms)
        viol = (~cov) | (served < cfg.rate_tol * demand) | (ue_delay > cfg.d_max_ms)
        # power, eq. (4)
        ps = np.array(cfg.p_static)[modes]; al = np.array(cfg.alpha)[modes]
        power = ps + al * util * cfg.p_max
        thr = np.bincount(serv[cov], weights=served[cov], minlength=N)
        # per-cell signals
        q = np.clip(np.where(rel < 0.999, rel / np.maximum(1 - rel, 1e-3), 10.0) / 10.0, 0, 1)
        n_off = np.bincount(home[a["offl"]], minlength=N).astype(float)
        ho = np.abs(n_off - self.prev_off)
        short = np.bincount(home, weights=np.maximum(0, demand - served) / np.maximum(demand, 1e-9), minlength=N) / np.maximum(M, 1)
        switch = (modes != self.prev_mode).astype(float)
        csw = np.array(cfg.c_sw)[modes]
        w1, w2, w3, w4, w5 = self.w if hasattr(self, "w") else cfg.w
        if cfg.reward_mode == "global":
            ee = (thr.sum() / power.sum()) / self.ee_ref * np.ones(N)
        else:
            ee = (thr / power) / self.ee_ref
        reward = w1 * ee - w2 * short - w3 * q - w4 * ho / cfg.ue_max - w5 * csw * switch

        info = dict(power=power.sum(), cell_power=power, viol=viol.sum(), n_ue=U,
                    delay_sum=ue_delay.sum(), ratio=np.minimum(served / np.maximum(demand, 1e-9), 1.0),
                    modes=modes.copy(), wakeups=wakeups, util=util)
        # advance
        self.prev_mode, self.prev_off = modes, n_off
        self.last_util, self.last_q = util, q
        self.last_dem = rho_dem.copy()
        self.t += 1
        done = self.t >= cfg.steps_per_day
        if self.t % cfg.nbr_period_steps == 0 and not done:   # no wasted report at day end
            self._report_flags()
        obs = None if done else self.observe()
        return obs, reward.astype(np.float32), done, info


# ---------------------------------------------------------------------------
# Batched MLP + Adam (NumPy)
# ---------------------------------------------------------------------------
class BatchedMLP:
    """A independent MLPs evaluated in one batched pass. x: (A, B, in)."""

    def __init__(self, A, sizes, rng):
        self.sizes = sizes
        self.params = []
        for i in range(len(sizes) - 1):
            W = rng.normal(0, math.sqrt(2.0 / sizes[i]), (A, sizes[i], sizes[i + 1])).astype(np.float32)
            b = np.zeros((A, sizes[i + 1]), np.float32)
            self.params += [W, b]

    @property
    def n_params(self):
        return sum(p[0].size for p in self.params)

    def forward(self, x, cache=False):
        hs = [x]
        L = len(self.params) // 2
        for l in range(L):
            W, b = self.params[2 * l], self.params[2 * l + 1]
            x = np.einsum("abi,aij->abj", x, W) + b[:, None, :]
            if l < L - 1:
                x = np.maximum(x, 0)
            hs.append(x)
        if cache:
            self._hs = hs
        return x

    def backward(self, gout):
        hs, L = self._hs, len(self.params) // 2
        grads = [None] * len(self.params)
        g = gout
        for l in reversed(range(L)):
            W = self.params[2 * l]
            grads[2 * l] = np.einsum("abi,abj->aij", hs[l], g)
            grads[2 * l + 1] = g.sum(1)
            if l > 0:
                g = np.einsum("abj,aij->abi", g, W) * (hs[l] > 0)
        return grads

    def input_grad(self, gout):
        """Gradient w.r.t. the network input (needed by the TD3 actor update)."""
        g = gout
        for l in reversed(range(len(self.params) // 2)):
            g = np.einsum("abj,aij->abi", g, self.params[2 * l])
            if l > 0:
                g = g * (self._hs[l] > 0)
        return g

    def backward_dp(self, gout, clip):
        """Per-sample clipped gradient sum (DP-SGD). Uses the identity
        ||h g^T||_F = ||h|| ||g|| so per-sample grads are never materialised.
        Returns (summed clipped grads, fraction of samples clipped)."""
        hs, L = self._hs, len(self.params) // 2
        gs = [None] * L
        g = gout
        for l in reversed(range(L)):
            gs[l] = g
            if l > 0:
                g = np.einsum("abj,aij->abi", g, self.params[2 * l]) * (hs[l] > 0)
        sq = sum(((hs[l] ** 2).sum(-1) + 1.0) * (gs[l] ** 2).sum(-1) for l in range(L))
        norm = np.sqrt(sq)
        c = np.minimum(1.0, clip / np.maximum(norm, 1e-12)).astype(np.float32)
        grads = [None] * len(self.params)
        for l in range(L):
            gc = gs[l] * c[..., None]
            grads[2 * l] = np.einsum("abi,abj->aij", hs[l], gc)
            grads[2 * l + 1] = gc.sum(1)
        return grads, norm, c

    def flat(self, layers="all"):
        ps = self.params if layers == "all" else self.params[-2:]
        return np.concatenate([p.reshape(p.shape[0], -1) for p in ps], 1)

    def set_flat(self, v, layers="all"):
        ps = self.params if layers == "all" else self.params[-2:]
        k = 0
        for p in ps:
            n = p[0].size
            p[...] = v[:, k:k + n].reshape(p.shape)
            k += n

    def copy_from(self, other):
        for p, q in zip(self.params, other.params):
            p[...] = q


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


# ---------------------------------------------------------------------------
# Privacy accounting
# ---------------------------------------------------------------------------
ALPHAS = np.concatenate([np.linspace(1.01, 10, 200), np.linspace(10.5, 256, 500)])


def gaussian_rdp_eps(z, rounds, delta):
    """(eps, best_alpha) for `rounds` compositions of the Gaussian mechanism with
    noise multiplier z (sigma = z * Delta2), standard RDP->DP conversion."""
    rdp = rounds * ALPHAS / (2 * z * z)
    eps = rdp + math.log(1 / delta) / (ALPHAS - 1)
    i = int(np.argmin(eps))
    return float(eps[i]), float(ALPHAS[i])


def calibrate_z(target_eps, rounds, delta):
    lo, hi = 0.05, 1e4
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if gaussian_rdp_eps(mid, rounds, delta)[0] > target_eps:
            lo = mid
        else:
            hi = mid
    return hi


def _sgm_rdp(q, z):
    """RDP of the Poisson-subsampled Gaussian mechanism at integer orders
    (Mironov, Talwar & Zhang 2019, eq. for integer alpha). q: array of rates."""
    from scipy.special import gammaln, logsumexp
    q = np.asarray(q, float)[:, None]
    out = np.empty((q.shape[0], len(INT_ALPHAS)))
    for j, a in enumerate(INT_ALPHAS):
        k = np.arange(a + 1)
        lb = gammaln(a + 1) - gammaln(k + 1) - gammaln(a - k + 1)
        t = lb[None] + (a - k)[None] * np.log1p(-np.minimum(q, 1 - 1e-12)) + k[None] * np.log(q) \
            + ((k * k - k) / (2 * z * z))[None]
        out[:, j] = logsumexp(t, axis=1) / (a - 1)
    return out


INT_ALPHAS = np.arange(2, 257)


def dp_sgd_schedule(cfg: "Config"):
    """Exact list of sampling rates used by train(): one DP-SGD step at every
    env step t with t % dp_train_every == 0 once the buffer holds >= warm
    records. Returned in chunks with the chunk's LARGEST q (conservative)."""
    total = cfg.episodes * cfg.steps_per_day
    warm = dp_warmup_eff(cfg)
    sizes = np.array([min(t + 1, cfg.buffer) for t in range(total)
                      if t % cfg.dp_train_every == 0 and t + 1 >= warm])
    if len(sizes) == 0:
        return np.array([1e-9]), np.array([0])
    qs, cs = [], []
    for i in range(0, len(sizes), 24):
        sz = sizes[i:i + 24]
        qs.append(min(1.0, cfg.dp_batch / sz.min())); cs.append(len(sz))
    return np.array(qs), np.array(cs)


def dp_warmup_eff(cfg: "Config"):
    total = cfg.episodes * cfg.steps_per_day
    return max(cfg.dp_batch, min(cfg.dp_warmup, int(0.2 * total)))


def dp_sgd_eps(z, cfg: "Config"):
    qs, cs = dp_sgd_schedule(cfg)
    r = (_sgm_rdp(qs, z) * cs[:, None]).sum(0)
    e = r + math.log(1 / cfg.delta) / (INT_ALPHAS - 1)
    i = int(np.argmin(e))
    return float(e[i]), float(INT_ALPHAS[i]), int(cs.sum())


def calibrate_z_sgd(target_eps, cfg: "Config"):
    lo, hi = 0.3, 200.0
    for _ in range(45):
        mid = math.sqrt(lo * hi)
        if dp_sgd_eps(mid, cfg)[0] > target_eps:
            lo = mid
        else:
            hi = mid
    return hi


def rr_composition(eps_step, k, delta):
    """Total privacy loss of k binary Randomized-Response reports."""
    basic = k * eps_step
    adv = math.sqrt(2 * k * math.log(1 / delta)) * eps_step + k * eps_step * (math.exp(eps_step) - 1)
    p = math.exp(eps_step) / (1 + math.exp(eps_step))
    a = ALPHAS
    rdp1 = np.log(p ** a * (1 - p) ** (1 - a) + (1 - p) ** a * p ** (1 - a)) / (a - 1)
    rdp_eps = float(np.min(k * rdp1 + math.log(1 / delta) / (a - 1)))
    return dict(basic=basic, advanced=adv, rdp=rdp_eps, best=min(basic, adv, rdp_eps), p_truth=p)


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------
class MultiDQN:
    """N independent DQN agents (6-64-64-3), trained in one batched pass."""

    def __init__(self, cfg: Config, N: int, rng):
        self.cfg, self.N, self.rng = cfg, N, rng
        sizes = [6, *cfg.hidden, 3]
        init = BatchedMLP(1, sizes, rng)          # common initialisation (FL)
        self.q = BatchedMLP(N, sizes, rng)
        for p, p0 in zip(self.q.params, init.params):
            p[...] = p0
        self.tgt = BatchedMLP(N, sizes, rng); self.tgt.copy_from(self.q)
        self.opt = Adam(self.q.params, cfg.lr)
        cap = cfg.buffer
        self.S = np.zeros((N, cap, 6), np.float32); self.S2 = np.zeros_like(self.S)
        self.A = np.zeros((N, cap), np.int64); self.R = np.zeros((N, cap), np.float32)
        self.D = np.zeros((N, cap), np.float32)
        self.ptr, self.size, self.updates = 0, 0, 0

    def act(self, s, eps):
        qv = self.q.forward(s[:, None, :])[:, 0]
        a = qv.argmax(1)
        rnd = self.rng.random(self.N) < eps
        a[rnd] = self.rng.integers(0, 3, rnd.sum())
        return a

    def store(self, s, a, r, s2, done):
        i = self.ptr
        self.S[:, i] = s; self.A[:, i] = a; self.R[:, i] = r
        self.S2[:, i] = s if s2 is None else s2; self.D[:, i] = float(done)
        self.ptr = (i + 1) % self.cfg.buffer; self.size = min(self.size + 1, self.cfg.buffer)

    def train_step(self):
        cfg = self.cfg
        if self.size < max(cfg.warmup, cfg.batch):
            return None
        idx = self.rng.integers(0, self.size, (self.N, cfg.batch))
        ar = np.arange(self.N)[:, None]
        s, a, r, s2, d = self.S[ar, idx], self.A[ar, idx], self.R[ar, idx], self.S2[ar, idx], self.D[ar, idx]
        y = r + cfg.gamma * (1 - d) * self.tgt.forward(s2).max(2)
        qv = self.q.forward(s, cache=True)
        qa = np.take_along_axis(qv, a[..., None], 2)[..., 0]
        err = qa - y
        g = np.zeros_like(qv)
        np.put_along_axis(g, a[..., None], (2 * err / cfg.batch)[..., None], 2)
        self.opt.step(self.q.backward(g))
        self.updates += 1
        if self.updates % cfg.target_every == 0:
            self.tgt.copy_from(self.q)
        return float((err ** 2).mean())

    def train_step_dp(self, z):
        """One DP-SGD step per agent: Poisson sampling (rate q = B/n) from the
        agent's own buffer, per-sample clipping to dp_clip, Gaussian noise
        N(0, (z*clip)^2) on the summed gradient, divided by the expected batch."""
        cfg = self.cfg
        n = self.size
        if n < dp_warmup_eff(cfg):
            return None
        q = min(1.0, cfg.dp_batch / n)
        mask = self.rng.random((self.N, n)) < q
        cnt = mask.sum(1)
        Bm = max(int(cnt.max()), 1)
        idx = np.zeros((self.N, Bm), np.int64)
        wmask = np.zeros((self.N, Bm), np.float32)
        for i in range(self.N):
            nz = np.flatnonzero(mask[i])
            idx[i, :len(nz)] = nz; wmask[i, :len(nz)] = 1.0
        ar = np.arange(self.N)[:, None]
        s, a, r, s2, d = self.S[ar, idx], self.A[ar, idx], self.R[ar, idx], self.S2[ar, idx], self.D[ar, idx]
        y = r + cfg.gamma * (1 - d) * self.tgt.forward(s2).max(2)
        qv = self.q.forward(s, cache=True)
        qa = np.take_along_axis(qv, a[..., None], 2)[..., 0]
        err = (qa - y) * wmask
        g = np.zeros_like(qv)
        np.put_along_axis(g, a[..., None], (2 * err)[..., None], 2)
        grads, norm, c = self.q.backward_dp(g, cfg.dp_clip)
        denom = q * n
        for k in range(len(grads)):
            grads[k] = (grads[k] + self.rng.normal(0, z * cfg.dp_clip, grads[k].shape)).astype(np.float32) / denom
        self.opt.step(grads)
        self.updates += 1
        if self.updates % cfg.target_every == 0:
            self.tgt.copy_from(self.q)
        valid = wmask > 0
        self.dp_clip_frac = float((c[valid] < 1).mean()) if valid.any() else 0.0
        return float((err ** 2).sum() / max(valid.sum(), 1))


class CentralDQN:
    """Branch-factored centralised DQN at the Non-RT RIC (19 x 3 heads)."""

    def __init__(self, cfg: Config, N: int, rng):
        self.cfg, self.N, self.rng = cfg, N, rng
        sizes = [6 * N, *cfg.central_hidden, 3 * N]
        self.q = BatchedMLP(1, sizes, rng); self.tgt = BatchedMLP(1, sizes, rng); self.tgt.copy_from(self.q)
        self.opt = Adam(self.q.params, cfg.central_lr)
        cap = cfg.buffer
        self.S = np.zeros((cap, 6 * N), np.float32); self.S2 = np.zeros_like(self.S)
        self.A = np.zeros((cap, N), np.int64); self.R = np.zeros((cap, N), np.float32); self.D = np.zeros(cap, np.float32)
        self.ptr, self.size, self.updates = 0, 0, 0

    def act(self, s, eps):
        qv = self.q.forward(s.reshape(1, 1, -1))[0, 0].reshape(self.N, 3)
        a = qv.argmax(1)
        rnd = self.rng.random(self.N) < eps
        a[rnd] = self.rng.integers(0, 3, rnd.sum())
        return a

    def store(self, s, a, r, s2, done):
        i = self.ptr
        self.S[i] = s.ravel(); self.A[i] = a
        self.R[i] = r if self.cfg.central_reward == "local" else float(np.mean(r))
        self.S2[i] = (s if s2 is None else s2).ravel(); self.D[i] = float(done)
        self.ptr = (i + 1) % self.cfg.buffer; self.size = min(self.size + 1, self.cfg.buffer)

    def train_step(self):
        cfg, N = self.cfg, self.N
        if self.size < max(cfg.warmup, cfg.central_batch):
            return None
        idx = self.rng.integers(0, self.size, cfg.central_batch)
        s, a, r, s2, d = self.S[idx], self.A[idx], self.R[idx], self.S2[idx], self.D[idx]
        qt2 = self.tgt.forward(s2[None])[0].reshape(-1, N, 3)
        if cfg.central_stable:      # double DQN: online net picks, target net scores
            a2 = self.q.forward(s2[None])[0].reshape(-1, N, 3).argmax(2)
            q2 = np.take_along_axis(qt2, a2[..., None], 2)[..., 0]
        else:
            q2 = qt2.max(2)
        y = r + cfg.gamma * (1 - d[:, None]) * q2
        qv = self.q.forward(s[None], cache=True)[0].reshape(-1, N, 3)
        qa = np.take_along_axis(qv, a[..., None], 2)[..., 0]
        err = qa - y
        gerr = np.clip(err, -cfg.central_huber, cfg.central_huber) if cfg.central_stable else err
        g = np.zeros_like(qv)
        np.put_along_axis(g, a[..., None], (2 * gerr / (cfg.central_batch * N))[..., None], 2)
        grads = self.q.backward(g.reshape(1, cfg.central_batch, 3 * N))
        if cfg.central_stable:
            gn = math.sqrt(sum(float((x.astype(np.float64) ** 2).sum()) for x in grads))
            if gn > cfg.central_grad_clip:
                grads = [x * (cfg.central_grad_clip / gn) for x in grads]
        self.opt.step(grads)
        self.updates += 1
        if cfg.central_stable:
            for pt, pq in zip(self.tgt.params, self.q.params):
                pt += cfg.central_tau * (pq - pt)
        elif self.updates % cfg.target_every == 0:
            self.tgt.copy_from(self.q)
        return float((err ** 2).mean())


class FedTD3:
    """Federated TD3 baseline, adapted from Liang et al. (IEEE TGCN 2026).

    Kept from the original: sigmoid actor thresholded into on/off decisions,
    twin critics, target-policy smoothing, delayed actor updates, soft targets,
    critic learning rate, batch size, and FedAvg over the actor AND both critics with
    the targets reset to the new global model.
    Adapted to this testbed: one agent per cell (original: one per region with
    M radio units), same state, reward, discount, exploration schedule and
    aggregation period as the other methods, three-state threshold (1/3, 2/3),
    DQN-sized networks, no batch normalisation. No differential privacy."""

    def __init__(self, cfg: Config, N: int, rng):
        self.cfg, self.N, self.rng = cfg, N, rng
        def net(sizes, out_scale=1.0):
            init = BatchedMLP(1, sizes, rng); init.params[-2] *= out_scale
            q, t = BatchedMLP(N, sizes, rng), BatchedMLP(N, sizes, rng)
            for p, p0 in zip(q.params, init.params): p[...] = p0
            t.copy_from(q)
            return q, t
        self.pi, self.pi_t = net([6, *cfg.td3_hidden, 1], 0.1)
        self.c1, self.c1_t = net([7, *cfg.td3_hidden, 1])
        self.c2, self.c2_t = net([7, *cfg.td3_hidden, 1])
        self.o_pi = Adam(self.pi.params, cfg.td3_lr_actor)
        self.o_c1 = Adam(self.c1.params, cfg.td3_lr_critic)
        self.o_c2 = Adam(self.c2.params, cfg.td3_lr_critic)
        cap = min(cfg.buffer, cfg.episodes * cfg.steps_per_day)
        self.S = np.zeros((N, cap, 6), np.float32); self.S2 = np.zeros_like(self.S)
        self.A = np.zeros((N, cap), np.float32); self.R = np.zeros((N, cap), np.float32)
        self.D = np.zeros((N, cap), np.float32)
        self.cap, self.ptr, self.size, self.updates = cap, 0, 0, 0
        self.last_u = np.full(N, 0.5, np.float32)

    @staticmethod
    def _sig(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    def to_mode(self, u):
        if self.cfg.td3_modes == 2:
            return np.where(u > 0.5, 0, 2)
        return np.where(u > 2 / 3, 0, np.where(u > 1 / 3, 1, 2))

    def act(self, s, eps):
        u = self._sig(self.pi.forward(s[:, None, :])[:, 0, 0])
        if eps > 0:     # same epsilon schedule as the DQN agents + TD3 Gaussian noise
            u = np.clip(u + self.rng.normal(0, self.cfg.td3_expl_sigma, self.N), 0, 1)
            rnd = self.rng.random(self.N) < eps
            u[rnd] = self.rng.random(rnd.sum())
        self.last_u = u.astype(np.float32)
        return self.to_mode(u)

    def store(self, s, modes, r, s2, done):
        """If a guardrail overrode the action, store the centre of the executed bin."""
        centre = np.array([0.75, 0.5, 0.25] if self.cfg.td3_modes == 2 else [5 / 6, 0.5, 1 / 6], np.float32)
        u = np.where(self.to_mode(self.last_u) == modes, self.last_u, centre[modes])
        i = self.ptr
        self.S[:, i] = s; self.A[:, i] = u; self.R[:, i] = r
        self.S2[:, i] = s if s2 is None else s2; self.D[:, i] = float(done)
        self.ptr = (i + 1) % self.cap; self.size = min(self.size + 1, self.cap)

    def train_step(self):
        cfg = self.cfg
        B = cfg.td3_batch
        if self.size < max(cfg.warmup, B):
            return None
        idx = self.rng.integers(0, self.size, (self.N, B))
        ar = np.arange(self.N)[:, None]
        s, a, r, s2, d = self.S[ar, idx], self.A[ar, idx], self.R[ar, idx], self.S2[ar, idx], self.D[ar, idx]
        nz = np.clip(self.rng.normal(0, cfg.td3_target_sigma, a.shape), -cfg.td3_noise_clip, cfg.td3_noise_clip)
        a2 = np.clip(self._sig(self.pi_t.forward(s2)[..., 0]) + nz, 0, 1).astype(np.float32)
        x2 = np.concatenate([s2, a2[..., None]], 2)
        y = r + cfg.gamma * (1 - d) * np.minimum(self.c1_t.forward(x2), self.c2_t.forward(x2))[..., 0]
        x = np.concatenate([s, a[..., None]], 2)
        loss = 0.0
        for c, o in ((self.c1, self.o_c1), (self.c2, self.o_c2)):
            err = c.forward(x, cache=True)[..., 0] - y
            o.step(c.backward((2 * err / B)[..., None].astype(np.float32)))
            loss += float((err ** 2).mean()) / 2
        self.updates += 1
        if self.updates % cfg.td3_policy_delay == 0:
            u = self._sig(self.pi.forward(s, cache=True))
            self.c1.forward(np.concatenate([s, u], 2).astype(np.float32), cache=True)
            dq = self.c1.input_grad(np.full((self.N, B, 1), -1.0 / B, np.float32))[..., 6:7]
            self.o_pi.step(self.pi.backward((dq * u * (1 - u)).astype(np.float32)))
            for t, q in ((self.pi_t, self.pi), (self.c1_t, self.c1), (self.c2_t, self.c2)):
                for pt, pq in zip(t.params, q.params):
                    pt += cfg.td3_tau * (pq - pt)
        return loss

    def fed_average(self):
        for t, q in ((self.pi_t, self.pi), (self.c1_t, self.c1), (self.c2_t, self.c2)):
            for p in q.params:
                p[...] = p.mean(0, keepdims=True)
            t.copy_from(q)

    @property
    def n_params(self):
        return self.pi.n_params + self.c1.n_params + self.c2.n_params


# ---------------------------------------------------------------------------
# Rule-based policies
# ---------------------------------------------------------------------------
def heuristic_policy(env: RANEnvironment):
    rho = env.day[env.t % env.cfg.steps_per_day]
    return np.where(rho < 0.10, 2, np.where(rho < 0.25, 1, 0))


def time_of_day_policy(env: RANEnvironment):
    h = (env.t % env.cfg.steps_per_day) * 24 / env.cfg.steps_per_day
    a = np.zeros(env.N, int)
    if h < 5 or h >= 22:
        a[:] = 2; a[env.anchors] = 0
    elif h < 10 or h >= 18:
        a[~env.traffic.is_com] = 1
    return a


# ---------------------------------------------------------------------------
# Federated aggregation with (correct) Gaussian DP
# ---------------------------------------------------------------------------
def fed_round(agent: MultiDQN, global_flat, cfg: Config, z: Optional[float], rng):
    layers = cfg.fed_layers
    theta = agent.q.flat(layers).astype(np.float64)
    delta = theta - global_flat[None]
    norms = np.linalg.norm(delta, axis=1)
    if z is not None:
        delta = delta / np.maximum(1.0, norms / cfg.clip_c)[:, None]
        sigma = z * 2 * cfg.clip_c                 # per-coordinate std (sensitivity 2C)
        delta = delta + rng.normal(0, sigma, delta.shape)
    new_global = global_flat + delta.mean(0)
    agent.q.set_flat(np.repeat(new_global[None], agent.N, 0).astype(np.float32), layers)
    agent.tgt.copy_from(agent.q)
    return new_global, dict(update_norm_mean=float(norms.mean()),
                            clipped_frac=float((norms > cfg.clip_c).mean()) if z is not None else 0.0)


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------
LEARNED = ("iql", "frl", "frl_sched", "dpfrl", "central_dqn", "fed_td3")
FED = ("frl", "frl_sched", "dpfrl")   # methods that run FedAvg over O1
# frl_sched: control arm = DP-FRL's exact training schedule (Poisson batch 128,
# per-sample clipping C, one step per dp_train_every env steps, same warm-up)
# but WITHOUT noise (z = 0). DP-FRL vs frl_sched isolates the cost of the noise;
# frl_sched vs frl isolates the effect of the schedule itself.
RULES = ("always_active", "heuristic", "time_of_day")


def train(method: str, cfg: Config, seed: int, log=print):
    rng = np.random.default_rng(seed)
    env = RANEnvironment(cfg, seed)
    env.w = list(cfg.w)
    N = env.N
    cls = {"central_dqn": CentralDQN, "fed_td3": FedTD3}.get(method, MultiDQN)
    agent = cls(cfg, N, rng)
    has_mia = method not in ("central_dqn", "fed_td3")   # the audit targets the DQN uploads
    z = None          # client-level noise on FedAvg (dp_level == "client")
    z_sgd = None      # DP-SGD noise multiplier (dp_level == "record")
    rounds = cfg.episodes // cfg.agg_every
    if method == "dpfrl":
        if cfg.dp_level == "client":
            z = cfg.noise_multiplier or calibrate_z(cfg.target_eps_o1, rounds, cfg.delta)
        else:
            z_sgd = cfg.noise_multiplier or calibrate_z_sgd(cfg.target_eps_o1, cfg)
    if method == "frl_sched":
        z_sgd = 0.0
    gstep = 0
    global_flat = agent.q.flat(cfg.fed_layers)[0].astype(np.float64) if method in FED else None
    hist = dict(ep_return=[], ep_power=[], ep_viol=[], round_info=[], w2=[])
    viol_acc, ue_acc = 0, 0
    t0 = time.time()
    for ep in range(cfg.episodes):
        if ep == cfg.episodes - cfg.agg_every and has_mia:
            # reference model at the start of the last block (= last global model
            # the Non-RT RIC itself broadcast); used by the calibrated attack
            hist["mia_ref"] = ([p.copy() for p in agent.q.params], [p.copy() for p in agent.tgt.params])
        eps = max(cfg.eps_end, cfg.eps_start - (cfg.eps_start - cfg.eps_end) * ep / cfg.eps_decay_episodes)
        s = env.reset("train", ep % cfg.train_days)
        ret = pw = vi = nu = 0.0
        done = False
        while not done:
            a = agent.act(s, eps)
            s2, r, done, info = env.step(a)
            agent.store(s, info["modes"] if method != "central_dqn" else info["modes"], r, s2, done)
            if z_sgd is not None:
                if gstep % cfg.dp_train_every == 0:
                    agent.train_step_dp(z_sgd)
            else:
                for _ in range(cfg.central_updates if method == "central_dqn" else 1):
                    agent.train_step()
            gstep += 1
            s = s2
            ret += r.mean(); pw += info["power"]; vi += info["viol"]; nu += info["n_ue"]
        viol_acc += vi; ue_acc += nu
        hist["ep_return"].append(ret); hist["ep_power"].append(pw / cfg.steps_per_day)
        hist["ep_viol"].append(vi / nu)
        if ep == cfg.episodes - 1 and has_mia:
            # what the Non-RT RIC receives in the last round: each cell's local
            # model BEFORE averaging (used by the membership-inference attack)
            hist["mia_snapshot"] = ([p.copy() for p in agent.q.params],
                                    [p.copy() for p in agent.tgt.params], list(env.w))
        if (ep + 1) % cfg.agg_every == 0:
            if method in FED:
                global_flat, ri = fed_round(agent, global_flat, cfg, z, rng)
                hist["round_info"].append(ri)
            elif method == "fed_td3":
                agent.fed_average()
            if cfg.dual_ascent:
                v = viol_acc / max(ue_acc, 1)
                env.w[1] = max(0.0, env.w[1] + cfg.eta_lambda * (v - cfg.qos_target))
                hist["w2"].append(env.w[1])
            viol_acc = ue_acc = 0
    hist["train_time_s"] = time.time() - t0
    hist["z"] = z if z is not None else z_sgd
    if z is not None:
        hist["eps_o1"], hist["alpha_star"] = gaussian_rdp_eps(z, rounds, cfg.delta)
    if z_sgd:
        hist["eps_o1"], hist["alpha_star"], hist["dp_steps"] = dp_sgd_eps(z_sgd, cfg)
    return env, agent, hist


def evaluate(policy, env: RANEnvironment, cfg: Config, rollouts: int, seed: int, split: str = "test"):
    """Greedy evaluation on the held-out test days. Returns per-step arrays.
    split="val" is used only for hyper-parameter selection."""
    env.rng = np.random.default_rng(777_000 + seed)
    days = env.traffic.splits[split].shape[0]
    P, V, U, Dsum, ratios, modes_hist = [], [], [], [], [], []
    for _ in range(rollouts):
        for d in range(days):
            s = env.reset(split, d)
            done = False
            while not done:
                a = policy(env, s)
                s, _, done, info = env.step(a)
                P.append(info["power"]); V.append(info["viol"]); U.append(info["n_ue"])
                Dsum.append(info["delay_sum"]); ratios.append(info["ratio"]); modes_hist.append(info["modes"])
    P, V, U, Dsum = map(np.array, (P, V, U, Dsum))
    T = cfg.steps_per_day
    hour = (np.arange(len(P)) % T) * 24 / T
    night = (hour < 5) | (hour >= 22)
    allr = np.concatenate(ratios)
    jain = allr.sum() ** 2 / (len(allr) * (allr ** 2).sum())
    return dict(power=P.mean(), power_night=P[night].mean(), viol=V.sum() / U.sum(),
                delay=Dsum.sum() / U.sum(), jain=float(jain),
                power_profile=P.reshape(-1, T).mean(0), modes=np.array(modes_hist).reshape(-1, T, env.N).mean(0))


def _auc(pos, neg):
    """P(score_member > score_nonmember) (Mann-Whitney AUC, ties = 0.5)."""
    from scipy.stats import rankdata
    x = np.concatenate([pos, neg]); r = rankdata(x)
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def membership_inference(agent: MultiDQN, env: RANEnvironment, cfg: Config, snapshot, seed, days=None, ref=None):
    """Loss-threshold membership inference (Yeom et al. 2018) by an honest-but-
    curious Non-RT RIC that sees each cell's uploaded local model.
    Members    : the cell's own transitions from the last aggregation block
                 (collected with the final epsilon-greedy policy, eps = eps_end).
    Non-members: transitions of the same cell on held-out validation days,
                 collected with the same snapshot policy and reward weights.
    Score = -TD loss under the uploaded (online, target) networks.
    Calibrated variant (Watson et al. 2022): score = loss under the reference
    model the RIC broadcast at the start of the block minus loss under the
    uploaded model (how much the cell's local training lowered the loss).
    Returns per-cell AUCs (plain, calibrated); 0.5 = no better than guessing."""
    days = days or cfg.agg_every
    qp, tp, w_last = snapshot
    def build(params):
        net = BatchedMLP(agent.N, [6, *cfg.hidden, 3], np.random.default_rng(0))
        for a_, b_ in zip(net.params, params): a_[...] = b_
        return net
    q, tg = build(qp), build(tp)
    qr, tr = (build(ref[0]), build(ref[1])) if ref is not None else (None, None)

    def td_loss(S, A, R, S2, D, q=q, tg=tg):
        y = R + cfg.gamma * (1 - D) * tg.forward(S2).max(2)
        qa = np.take_along_axis(q.forward(S), A[..., None], 2)[..., 0]
        return (qa - y) ** 2                                   # (N, n)

    n_mem = days * cfg.steps_per_day
    end = agent.size if agent.size < cfg.buffer else agent.ptr
    idx = (np.arange(end - n_mem, end)) % cfg.buffer
    M5 = (agent.S[:, idx], agent.A[:, idx], agent.R[:, idx], agent.S2[:, idx], agent.D[:, idx])
    mem = td_loss(*M5)
    # non-members: held-out validation days
    rng_save, w_save = env.rng, getattr(env, "w", list(cfg.w))
    env.rng = np.random.default_rng(555_000 + seed); env.w = list(w_last)
    prng = np.random.default_rng(556_000 + seed)
    S, A, R, S2, D = [], [], [], [], []
    for d in range(min(days, env.traffic.splits["val"].shape[0])):
        s = env.reset("val", d); done = False
        while not done:
            a = q.forward(s[:, None, :])[:, 0].argmax(1)
            rnd = prng.random(env.N) < cfg.eps_end
            a[rnd] = prng.integers(0, 3, rnd.sum())
            s2, r, done, info = env.step(a)
            S.append(s); A.append(info["modes"]); R.append(r); S2.append(s if s2 is None else s2); D.append(float(done))
            s = s2
    env.rng, env.w = rng_save, w_save
    S, S2 = np.stack(S, 1), np.stack(S2, 1)
    A, R = np.stack(A, 1).astype(np.int64), np.stack(R, 1)
    D = np.repeat(np.array(D, np.float32)[None], env.N, 0)
    non = td_loss(S, A, R, S2, D)
    plain = np.array([_auc(-mem[i], -non[i]) for i in range(env.N)])
    if qr is None:
        return plain, None
    mem_c = td_loss(*M5, q=qr, tg=tr) - mem
    non_c = td_loss(S, A, R, S2, D, q=qr, tg=tr) - non
    return plain, np.array([_auc(mem_c[i], non_c[i]) for i in range(env.N)])


def make_policy(method, agent=None):
    if method == "always_active":
        return lambda env, s: np.zeros(env.N, int)
    if method == "heuristic":
        return lambda env, s: heuristic_policy(env)
    if method == "time_of_day":
        return lambda env, s: time_of_day_policy(env)
    return lambda env, s: agent.act(s, 0.0)


def o1_bytes_per_day(method, cfg: Config, N: int, n_params: int):
    if method in FED or method == "fed_td3":
        return 2 * N * n_params * 4 / cfg.agg_every
    if method == "central_dqn":
        return (6 * N * 4 + 744) * cfg.steps_per_day   # state + O1/VES framing
    return 0.0


def run_one(method: str, cfg: Config, seed: int, log=print):
    if method in RULES:
        env = RANEnvironment(cfg, seed); env.w = list(cfg.w)
        agent, hist = None, {}
    else:
        env, agent, hist = train(method, cfg, seed, log)
    res = evaluate(make_policy(method, agent), env, cfg, cfg.eval_rollouts, seed)
    if "mia_snapshot" in hist:
        aucs, cal = membership_inference(agent, env, cfg, hist.pop("mia_snapshot"), seed, ref=hist.pop("mia_ref", None))
        res["mia_auc"] = float(aucs.mean()); res["mia_auc_max"] = float(aucs.max())
        if cal is not None:
            res["mia_auc_cal"] = float(cal.mean()); res["mia_auc_cal_max"] = float(cal.max())
    n_o1 = agent.q.flat(cfg.fed_layers).shape[1] if method in FED else \
        (agent.n_params if method == "fed_td3" else 0)
    res["o1_mb_per_day"] = o1_bytes_per_day(method, cfg, env.N,
                                           n_o1) / 1e6
    res["hist"] = hist
    return res


# ===================== EXPERIMENT RUNNER =====================

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from scipy import stats


ALL_METHODS = ["always_active", "heuristic", "time_of_day", "central_dqn", "iql", "frl", "dpfrl"]
LABEL = dict(always_active="Always-Active", heuristic="Heuristic", time_of_day="Time-of-Day",
             central_dqn="Factored Cent. DQN", iql="IQL", frl="Standard FRL (eps=inf)", dpfrl="DP-FRL",
             frl_sched="FRL, DP schedule, no noise", fed_td3="Fed-TD3 (adapted)")


def _job(args):
    method, cfg, seed, tag = args
    r = run_one(method, cfg, seed)
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items() if k != "hist"}
    h = r["hist"]
    out["ep_return"] = h.get("ep_return", [])
    out["round_info"] = h.get("round_info", [])
    out["w2"] = h.get("w2", [])
    out["z"] = h.get("z"); out["eps_o1"] = h.get("eps_o1")
    return tag, method, seed, out


def ci95(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n))


def welch(a, b):
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return float(t), float(p)


def tost(a, b, margin, lower_is_better=False):
    """Two one-sided tests on mean(a)-mean(b) with Welch SE. Returns p_TOST,
    p_noninferiority and the 90% CI of the difference.
    Non-inferiority: H1: diff > -margin (higher is better, e.g. saving)
                     H1: diff < +margin (lower is better, e.g. viol)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d = a.mean() - b.mean()
    p_low = 1 - stats.t.cdf((d + margin) / se, df)
    p_up = stats.t.cdf((d - margin) / se, df)
    half = stats.t.ppf(0.95, df) * se
    p_ni = p_up if lower_is_better else p_low
    return dict(diff=d, p_tost=max(p_low, p_up), p_noninf=p_ni, ci90=(d - half, d + half), df=df)



def summarise(results, methods, out_dir, tag):
    seeds = sorted({s for (m, s) in results})
    base = {s: results[("always_active", s)]["power"] for s in seeds if ("always_active", s) in results}
    base_n = {s: results[("always_active", s)]["power_night"] for s in seeds if ("always_active", s) in results}
    rows, per_seed = [], {}
    for m in methods:
        rs = [(s, results[(m, s)]) for s in seeds if (m, s) in results]
        if not rs:
            continue
        sav = [100 * (1 - r["power"] / base[s]) for s, r in rs] if base else []
        savn = [100 * (1 - r["power_night"] / base_n[s]) for s, r in rs] if base_n else []
        per_seed[m] = dict(saving=sav, viol=[100 * r["viol"] for _, r in rs],
                           mia=[r["mia_auc"] for _, r in rs if "mia_auc" in r],
                           mia_cal=[r["mia_auc_cal"] for _, r in rs if "mia_auc_cal" in r])
        f = lambda xs: "%.2f ± %.2f" % ci95(xs)
        rows.append(dict(method=LABEL.get(m, m), n=len(rs),
                         power_W=f([r["power"] for _, r in rs]), saving_pct=f(sav) if sav else "",
                         night_saving_pct=f(savn) if savn else "", qos_viol_pct=f(per_seed[m]["viol"]),
                         delay_ms=f([r["delay"] for _, r in rs]), jain=f([r["jain"] for _, r in rs]),
                         o1_mb_day="%.3f" % rs[0][1]["o1_mb_per_day"],
                         mia_auc=("%.3f ± %.3f" % ci95(per_seed[m]["mia"])) if len(per_seed[m]["mia"]) > 1 else "-",
                         mia_auc_cal=("%.3f ± %.3f" % ci95(per_seed[m]["mia_cal"])) if len(per_seed[m]["mia_cal"]) > 1 else "-"))
    keys = list(rows[0].keys())
    with open(os.path.join(out_dir, f"summary{tag}.csv"), "w", encoding="utf-8-sig") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join('"%s"' % r[k] for k in keys) + "\n")
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    lines.append("\nValues: mean ± 95% CI over independent seeds (t, df = n-1).\n")
    # statistics
    st = []
    learned = [m for m in methods if m in per_seed and m not in ("always_active",) and len(per_seed[m]["saving"]) > 1]
    if len(learned) >= 3:
        F, p = stats.f_oneway(*[per_seed[m]["saving"] for m in learned])
        st.append(f"One-way ANOVA on energy saving across {learned}: F = {F:.2f}, p = {p:.3g}")
        try:
            tk = stats.tukey_hsd(*[per_seed[m]["saving"] for m in learned])
            for i in range(len(learned)):
                for j in range(i + 1, len(learned)):
                    st.append(f"  Tukey HSD {learned[i]} vs {learned[j]}: p = {tk.pvalue[i, j]:.3g}")
        except Exception as e:  # pragma: no cover
            st.append(f"  Tukey failed: {e}")
    if "dpfrl" in per_seed:
        for other in ("frl", "frl_sched", "fed_td3", "iql", "central_dqn", "heuristic"):
            if other in per_seed and len(per_seed[other]["saving"]) > 1:
                t, p = welch(per_seed["dpfrl"]["saving"], per_seed[other]["saving"])
                tt = tost(per_seed["dpfrl"]["saving"], per_seed[other]["saving"], 2.0)
                st.append(f"DP-FRL vs {other}: Welch t = {t:.2f}, p = {p:.3g}; diff = {tt['diff']:.2f} pp, "
                          f"90% CI [{tt['ci90'][0]:.2f}, {tt['ci90'][1]:.2f}], p_TOST(±2) = {tt['p_tost']:.3g}, "
                          f"p_non-inferiority(-2) = {tt['p_noninf']:.3g}")
        for other in ("frl", "frl_sched", "fed_td3", "iql", "central_dqn", "heuristic"):
            if other in per_seed and len(per_seed[other]["viol"]) > 1:
                a, b = per_seed["dpfrl"]["viol"], per_seed[other]["viol"]
                t, p = welch(a, b)
                tt = tost(a, b, 2.0, lower_is_better=True)
                st.append(f"[QoS viol] DP-FRL vs {other}: Welch t = {t:.2f}, p = {p:.3g}; diff = {tt['diff']:.2f} pp, "
                          f"90% CI [{tt['ci90'][0]:.2f}, {tt['ci90'][1]:.2f}], p_TOST(±2) = {tt['p_tost']:.3g}, "
                          f"p_non-inferiority(+2) = {tt['p_noninf']:.3g}")
    if "frl_sched" in per_seed and "frl" in per_seed and len(per_seed["frl"]["saving"]) > 1:
        for key, nm in (("saving", "saving"), ("viol", "QoS viol")):
            t, p = welch(per_seed["frl_sched"][key], per_seed["frl"][key])
            d = np.mean(per_seed["frl_sched"][key]) - np.mean(per_seed["frl"][key])
            st.append(f"[schedule effect, {nm}] FRL-DP-schedule vs FRL: diff = {d:.2f} pp, Welch t = {t:.2f}, p = {p:.3g}")
    for key, nm in (("mia", "MIA AUC"), ("mia_cal", "MIA AUC calibrated")):
      for m in ("iql", "frl", "frl_sched", "dpfrl"):
        if m in per_seed and len(per_seed[m][key]) > 1:
            x = np.asarray(per_seed[m][key])
            t, p = stats.ttest_1samp(x, 0.5)
            se = x.std(ddof=1) / math.sqrt(len(x)); df = len(x) - 1
            p_eq = max(1 - stats.t.cdf((x.mean() - 0.45) / se, df), stats.t.cdf((x.mean() - 0.55) / se, df))
            st.append(f"[{nm}] {LABEL[m]}: mean = {x.mean():.3f}, t vs 0.5 = {t:.2f}, p = {p:.3g}, "
                      f"p_TOST(0.5 ± 0.05) = {p_eq:.3g}")
      if "dpfrl" in per_seed and "frl" in per_seed and len(per_seed["dpfrl"][key]) > 1 and len(per_seed["frl"][key]) > 1:
        t, p = welch(per_seed["dpfrl"][key], per_seed["frl"][key])
        st.append(f"[{nm}] DP-FRL vs FRL: Welch t = {t:.2f}, p = {p:.3g}")
    lines += ["### Statistics", *st]
    with open(os.path.join(out_dir, f"summary{tag}.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return per_seed


def privacy_report(cfg: Config, out_dir):
    R = cfg.episodes // cfg.agg_every
    passes = math.ceil(cfg.episodes / cfg.train_days)   # max. replays of one training day
    lines = [f"Rounds R = {R}, delta = {cfg.delta}"]
    if cfg.target_eps_o1 and cfg.dp_level == "record":
        z = calibrate_z_sgd(cfg.target_eps_o1, cfg)
        eps, a, steps = dp_sgd_eps(z, cfg)
        qs, _ = dp_sgd_schedule(cfg)
        lines.append(f"Record-level DP-SGD (per cell): target eps = {cfg.target_eps_o1} -> z = {z:.3f}, "
                     f"eps = {eps:.3f}, alpha* = {a:.0f}")
        lines.append(f"  DP-SGD steps per agent = {steps}, q from {qs.max():.4f} to {qs.min():.4f}, "
                     f"clip = {cfg.dp_clip}, E[batch] = {cfg.dp_batch}, warm-up = {dp_warmup_eff(cfg)} records")
        lines.append("  privacy unit = one stored transition (s, a, r, s') in a cell's replay buffer; "
                     "adjacency = that transition replaced by an empty record (sensitivity C).")
        lines.append(f"  a load sample rho_i(t) is the load entry of up to 2 transitions per pass over its day; "
                     f"{cfg.train_days} training days over {cfg.episodes} episodes -> up to {passes} pass(es), "
                     f"{2 * passes} transitions.")
        lines.append("  NO O1 guarantee is claimed per load sample (it also acts through queue state and reward), "
                     "nor for longer traces.")
        lines.append("  not covered: coupling to neighbours' transitions via UE offloading, and the cluster-wide "
                     "violation rate that drives dual ascent (w2).")
        lines.append(f"  FedAvg over O1 = post-processing of DP-trained models (no extra noise).")
    elif cfg.target_eps_o1:
        z = calibrate_z(cfg.target_eps_o1, R, cfg.delta)
        eps, a = gaussian_rdp_eps(z, R, cfg.delta)
        lines.append(f"O1 Gaussian: target eps = {cfg.target_eps_o1} -> z = {z:.3f}, eps = {eps:.3f}, alpha* = {a:.2f}")
        lines.append(f"  per-coordinate noise std = z*2C = {z * 2 * cfg.clip_c:.3f} (clip C = {cfg.clip_c})")
        lines.append(f"  std of noise on the FedAvg mean per coordinate = {z * 2 * cfg.clip_c / math.sqrt(cfg.n_cells):.3f} (N={cfg.n_cells})")
    per_day = 1 + (cfg.steps_per_day - 1) // cfg.nbr_period_steps   # reset + in-day reports
    k = cfg.episodes * per_day
    rr = rr_composition(cfg.eps_xn_step, k, cfg.delta)
    lines.append(f"Xn RR: eps_step = {cfg.eps_xn_step}, p_truth = {rr['p_truth']:.4f}, "
                 f"reports per cell = {per_day}/day, {k} over training, source = {cfg.nbr_flag_src}")
    if cfg.nbr_flag_src == "demand":
        lines.append(f"  per report: eps_Xn = {cfg.eps_xn_step} (pure local DP)")
        lines.append(f"  per 15-min load sample: at most {passes} report(s) over training -> "
                     f"eps_Xn <= {passes * cfg.eps_xn_step:.2f} (basic composition)")
    lines.append(f"  whole-trajectory (all {k} reports of one cell): basic = {rr['basic']:.2f}, "
                 f"advanced = {rr['advanced']:.2f}, RDP = {rr['rdp']:.2f} (delta = {cfg.delta})")
    txt = "\n".join(lines)
    with open(os.path.join(out_dir, "privacy.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    print(txt)


def figures(results, methods, out_dir, sweep=None, dp_level="record"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    seeds = sorted({s for (m, s) in results})
    # convergence
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for m in methods:
        curves = [results[(m, s)]["ep_return"] for s in seeds if (m, s) in results and results[(m, s)]["ep_return"]]
        if not curves:
            continue
        c = np.array(curves)
        mu, sd = c.mean(0), c.std(0)
        x = np.arange(1, len(mu) + 1)
        ax.plot(x, mu, label=LABEL[m]); ax.fill_between(x, mu - sd, mu + sd, alpha=0.2)
    ax.set_xlabel("Training episode"); ax.set_ylabel("Mean per-agent episode return")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig_convergence.png"), dpi=300); plt.close(fig)
    # power profile
    fig, ax = plt.subplots(figsize=(7, 3.8))
    h = np.arange(96) / 4
    for m in methods:
        prof = [results[(m, s)]["power_profile"] for s in seeds if (m, s) in results]
        if prof:
            ax.plot(h, np.mean(prof, 0), label=LABEL[m])
    ax.set_xlabel("Time of day (h)"); ax.set_ylabel("Cluster power (W)"); ax.set_xlim(0, 24)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig_power_profile.png"), dpi=300); plt.close(fig)
    # privacy-utility
    if sweep:
        privacy_utility_figure(sweep, results, seeds, out_dir, dp_level)


def privacy_utility_figure(sweep, results, seeds, out_dir, dp_level="record"):
    """Two panels sharing the eps axis (no dual y-axis): (a) energy saving,
    (b) QoS violation. Reference arms drawn as labelled horizontal bands."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
    DP = "#2a6fdb"
    refs = [("frl", "Standard FRL (ε = ∞)", "--"), ("frl_sched", "FRL, DP schedule, no noise", ":"),
            ("always_active", "Always-Active", "-.")]
    e_lab = [("%g" % e) for e, _ in sweep]
    x = np.arange(len(sweep))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharex=True)
    for ax, key, ylab in ((axes[0], "saving", "24 h energy saving (%)"),
                          (axes[1], "viol", "QoS violation (%)")):
        mu = [ci95(ps[key])[0] for _, ps in sweep]; ci = [ci95(ps[key])[1] for _, ps in sweep]
        ax.errorbar(x, mu, yerr=ci, color=DP, marker="o", ms=6, lw=2, capsize=3, label="DP-FRL")
        aa = {s: results[("always_active", s)]["power"] for s in seeds if ("always_active", s) in results}
        for m, lab, ls in refs:
            if key == "saving" and m == "always_active":
                continue
            if key == "viol":
                vals = [100 * results[(m, s)]["viol"] for s in seeds if (m, s) in results]
            else:
                vals = [100 * (1 - results[(m, s)]["power"] / aa[s]) for s in seeds if (m, s) in results and s in aa]
            if not vals:
                continue
            mv, cv = ci95(vals)
            ax.axhspan(mv - cv, mv + cv, color=GRID, alpha=0.6, lw=0)
            ax.axhline(mv, color=MUTED, ls=ls, lw=1.2, label=lab)
        ax.set_xticks(x); ax.set_xticklabels(e_lab)
        ax.set_xlabel("ε (transition-level, δ = 1e-5)" if dp_level == "record" else "ε (client-level, δ = 1e-5)")
        ax.set_ylabel(ylab, color=INK)
        ax.grid(axis="y", color=GRID); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("(a) Energy saving", fontsize=10, loc="left")
    axes[1].set_title("(b) QoS violation", fontsize=10, loc="left")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(out_dir, "fig_privacy_utility.png"), dpi=300); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--rollouts", type=int, default=50)
    ap.add_argument("--eps", type=float, default=2.0, help="target eps for dpfrl")
    ap.add_argument("--dp-level", default="record", choices=["record", "client"],
                    help="record = DP-SGD per cell (default); client = noise on FedAvg update")
    ap.add_argument("--eps-sweep", type=float, nargs="*", default=None)
    ap.add_argument("--rings", type=int, nargs="*", default=[2])
    ap.add_argument("--reward", default="paper", choices=["paper", "global"])
    ap.add_argument("--fed-layers", default="all", choices=["all", "last"])
    ap.add_argument("--nbr", default="rr", choices=["rr", "exact", "none"])
    ap.add_argument("--no-guardrails", action="store_true")
    ap.add_argument("--no-dual", action="store_true")
    ap.add_argument("--td3-modes", type=int, default=3, choices=[2, 3],
                    help="fed_td3: 3 = three-state, 2 = active / deep sleep as in the original")
    ap.add_argument("--td3-lr-actor", type=float, default=Config.td3_lr_actor)
    ap.add_argument("--train-days", type=int, default=Config.train_days,
                    help="distinct training days; set >= episodes so no day is replayed")
    ap.add_argument("--traffic", default="", help="real traffic file from milan_prepare.py")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    methods = list(a.methods)
    if "always_active" not in methods:
        methods = ["always_active"] + methods
    base = Config(episodes=a.episodes, eval_rollouts=a.rollouts, target_eps_o1=a.eps,
                  reward_mode=a.reward, fed_layers=a.fed_layers, nbr_mode=a.nbr,
                  guardrails=not a.no_guardrails, dual_ascent=not a.no_dual,
                  eps_decay_episodes=max(1, int(0.4 * a.episodes)), dp_level=a.dp_level,
                  td3_modes=a.td3_modes, td3_lr_actor=a.td3_lr_actor, train_days=a.train_days)
    if a.traffic:
        with np.load(a.traffic) as z:
            tr, va, te = (int(v) for v in z["split"]); k = len(z["load"])
        if a.seeds > k:
            ap.error(f"--traffic holds {k} clusters, so --seeds can be at most {k}")
        base = replace(base, traffic_file=a.traffic, train_days=tr, val_days=va, test_days=te)
        print(f"Real traffic: {a.traffic}, {tr} training / {va} validation / {te} test days, one cluster per seed")
    privacy_report(base, a.out)

    jobs = []
    for rings in a.rings:
        cfg_r = replace(base, rings=rings)
        tag_r = f"_N{cfg_r.n_cells}" if len(a.rings) > 1 else ""
        for s in range(a.seeds):
            for m in methods:
                if m == "dpfrl" and a.eps_sweep:
                    for e in a.eps_sweep:
                        jobs.append((m, replace(cfg_r, target_eps_o1=e), s, f"{tag_r}_eps{e}"))
                else:
                    jobs.append((m, cfg_r, s, tag_r))

    raw = {}
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            for tag, m, s, out in ex.map(_job, jobs):
                raw.setdefault(tag, {})[(m, s)] = out
                print(f"done {tag} {m} seed {s}: power {out['power']:.1f} W, viol {100 * out['viol']:.2f}%", flush=True)
    else:
        for j in jobs:
            tag, m, s, out = _job(j)
            raw.setdefault(tag, {})[(m, s)] = out
            print(f"done {tag} {m} seed {s}: power {out['power']:.1f} W, viol {100 * out['viol']:.2f}%", flush=True)

    json.dump({t: {f"{m}|{s}": v for (m, s), v in d.items()} for t, d in raw.items()},
              open(os.path.join(a.out, "results.json"), "w", encoding="utf-8"), default=float)

    sweep = []
    for tag, d in raw.items():
        if "_eps" in tag:
            # merge the always-active runs of the same ring tag for the baseline
            ring_tag = tag.split("_eps")[0]
            merged = dict(raw.get(ring_tag, {})); merged.update(d)
            ps = summarise(merged, ["always_active", "dpfrl"], a.out, tag)
            sweep.append((float(tag.split("_eps")[1]), ps["dpfrl"]))
        else:
            summarise(d, methods, a.out, tag)
            figures(d, methods, a.out)
    if sweep:
        sweep.sort()
        tag0 = [t for t in raw if "_eps" not in t][0]
        figures(raw[tag0], methods, a.out, sweep=sweep, dp_level=a.dp_level)


if __name__ == "__main__":
    main()
