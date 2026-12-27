# DP-FRL-ORAN-SleepControl

Simulation code for the paper:

**Energy-Efficient Base-Station Sleep Control in 5G O-RAN Networks Using Differentially Private Federated Reinforcement Learning**
Yasser Nozad MohammedTawfiq and Hiwa Taha Sediq (Erbil Polytechnic University) and Hanah H. Hasan (Paytaxt Technical Institute), Erbil, Kurdistan Region, Iraq.

The whole study is in one file, `dpfrl_full.py`. It contains the multi-cell O-RAN simulator (three-state gNB sleep control, interference, user re-association and xApp guardrails), the DQN agents, federated averaging over O1, record-level DP-SGD with Rényi accounting, randomized response for the Xn congestion flags, all baselines (including a federated TD3 baseline adapted from Liang et al., IEEE TGCN 2026), the membership-inference audit, the statistical tests and the figures.

## Requirements

- Python 3.9 or newer
- numpy, scipy (1.8 or newer), matplotlib

```
pip install numpy scipy matplotlib
```

## Quick check

```
python dpfrl_full.py --seeds 2 --episodes 20 --rollouts 2 --out results_quick
```

## Reproducing the results in the paper

Each command writes `summary.md`, `summary.csv`, `results.json` (per-seed results), `privacy.txt` and the figures to the folder given by `--out`. Add `--jobs 2` (or more) to run seeds in parallel.

| Experiment (paper section) | Command |
|---|---|
| Main comparison of all schemes, 20 seeds (Section 6.4) | `python dpfrl_full.py --seeds 20 --episodes 100 --rollouts 50 --out results_main` |
| Noise-free control with the DP-SGD schedule (Section 6.3) | `python dpfrl_full.py --methods frl frl_sched dpfrl --seeds 20 --out results_sched` |
| Privacy-utility sweep over ε (Section 6.3) | `python dpfrl_full.py --methods dpfrl frl --eps-sweep 0.5 1 2 5 8 --seeds 10 --out results_eps` |
| Cell-level (client-level) DP at ε = 2 (Section 6.3) | `python dpfrl_full.py --methods dpfrl --dp-level client --seeds 10 --out results_client` |
| Scalability, N = 7, 19 and 37 cells (Section 6.5, Table 5) | `python dpfrl_full.py --methods dpfrl frl --rings 1 2 3 --seeds 10 --out results_rings` |
| Ablation: Xn flags removed (Section 6.6, Table 6) | `python dpfrl_full.py --methods dpfrl --seeds 10 --nbr none --out results_abl_nbr_none` |
| Ablation: exact Xn flags, no randomized response | `python dpfrl_full.py --methods dpfrl --seeds 10 --nbr exact --out results_abl_nbr_exact` |
| Ablation: no dual ascent | `python dpfrl_full.py --methods dpfrl --seeds 10 --no-dual --out results_abl_nodual` |
| Ablation: no xApp guardrails | `python dpfrl_full.py --methods dpfrl --seeds 10 --no-guardrails --out results_abl_noguard` |
| Ablation: federate only the output layer | `python dpfrl_full.py --methods dpfrl --seeds 10 --fed-layers last --out results_abl_fedlast` |
| Fed-TD3 baseline, 100 episodes, 20 seeds (Section 6.7, Table 7) | `python dpfrl_full.py --methods fed_td3 --seeds 20 --out results_td3` |
| Fed-TD3 baseline, 300 episodes, 10 seeds (Section 6.7, Table 7) | `python dpfrl_full.py --methods fed_td3 --seeds 10 --episodes 300 --out results_td3_long` |

Defaults: 100 training episodes, 50 evaluation rollouts over the 8 held-out test days, ε = 2 and δ = 10⁻⁵ for DP-FRL (record-level DP-SGD), ε_Xn = 0.12 per report for the Xn flags. Seeds are numbered from 0, so runs with the same number of seeds use the same seeds and can be compared seed by seed.

## Scope of the privacy guarantee

- **O1 (uploaded models):** (ε = 2, δ = 10⁻⁵) for one stored transition (s, a, r, s′) in a cell's replay buffer. Neighbouring buffers differ in one transition that is replaced by an empty record. No O1 guarantee is claimed for a load sample or for longer traces.
- **Xn (congestion flags):** ε_Xn = 0.12 per report. The 45 training days are cycled over 100 episodes, so a load sample can enter up to three reports, which gives at most ε = 0.36 per load sample over training.
- **Not covered:** the coupling between neighbouring cells through user offloading, and the cluster-wide violation rate that drives dual ascent.

Each run writes these figures for its own settings to `privacy.txt`.

## Main options

| Option | Meaning |
|---|---|
| `--methods` | any of `always_active heuristic time_of_day central_dqn iql frl frl_sched dpfrl fed_td3` |
| `--seeds` | number of independent training seeds |
| `--episodes` | training episodes (default 100) |
| `--rollouts` | evaluation rollouts over the test days (default 50) |
| `--train-days` | number of distinct training days (default 45); days are replayed when `--episodes` is larger |
| `--eps` | target ε of DP-FRL (default 2.0) |
| `--eps-sweep` | list of ε values for the privacy-utility sweep |
| `--dp-level` | `record` (DP-SGD per cell, default) or `client` (noise on the federated update) |
| `--rings` | cluster size: 1 → 7 cells, 2 → 19 cells (default), 3 → 37 cells |
| `--nbr` | Xn flags: `rr` (randomized response, default), `exact` or `none` |
| `--no-dual`, `--no-guardrails` | disable dual ascent or the xApp guardrails |
| `--fed-layers` | `all` (default) or `last` |
| `--td3-modes` | Fed-TD3 only: `3` (active / light / deep, default) or `2` (active / deep) |
| `--td3-lr-actor` | Fed-TD3 only: actor learning rate (default 0.001) |
| `--jobs` | number of parallel worker processes |
| `--out` | output folder |

## Traffic data

The traffic is synthetic (commercial and residential diurnal profiles with non-IID scaling, day-to-day variation and AR(1) noise). A real dataset with shape (days, 96, N) and values in [0, 1] can be plugged in through `Traffic.from_array`.

## Citation

If you use this code, please cite the paper above (full reference to be added after publication).
