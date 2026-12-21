<div align="center">

# 🤖 NomosWAM

### *Decoupled Causal Verification for World-Action Manipulation Policies*

<p>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.7+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-006B58?style=flat-square" alt="License: MIT"></a>
  <a href="docs/results.md"><img src="https://img.shields.io/badge/LIBERO-96.15%25-195D94?style=flat-square" alt="LIBERO 96.15%"></a>
  <a href="docs/robotwin.md"><img src="https://img.shields.io/badge/RoboTwin%202.0-92.38%25-64479B?style=flat-square" alt="RoboTwin 2.0 92.38%"></a>
  <a href="docs/c2_study.md"><img src="https://img.shields.io/badge/Deployment%20Overhead-0%20ms-006B58?style=flat-square" alt="Deployment Overhead 0 ms"></a>
  <a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/Code%20Style-Ruff-D7FF64?style=flat-square&logo=ruff&logoColor=black" alt="Code Style: Ruff"></a>
</p>

<p>
  <strong>English</strong> · <a href="README_zh.md">简体中文</a> · <a href="docs/README.md">📚 Documentation</a> · <a href="docs/results.md">📊 Benchmarks</a> · <a href="docs/code_plan.md">🛠️ Reproduction</a>
</p>

</div>

---

## 🎯 Overview

Accurately forecasting the consequences of robot actions is widely assumed to be sufficient for supervising visuomotor policies. Across both **single-arm LIBERO** and **6.02B-parameter bimanual RoboTwin 2.0**, we uncover a striking paradox: even when a language-aligned differentiable world-action baseline achieves **>92% closed-loop reliability** under full supervision (`96.15%` LIBERO / `92.38%` RoboTwin 2.0), differentiating through the world model adds **no consistent gain** over pure imitation ($\Delta = -0.02\text{ pp}$ across 18,000 paired trials) and **catastrophically collapses** (`59.75% → 8.75%`) when action labels are scarce.

Systematic causal probes trace this collapse to **three coupled failure mechanisms**:
1. **⚡ Action Confounding (State Shortcuts)**: Deterministic expert state–action coupling lets unconstrained world models predict future visual states from observations alone—assigning `+0.904` cosine similarity to stationary *hold* actions and `+0.807` even to *reversed* (`-u`) pose commands.
2. **🧭 Shared-Motion Instruction Confounding**: Positive-only progress predictors absorb common workspace kinematics (e.g., lifting the arm), scoring wrong-task clips almost identically to target clips (`0.560` cosine AUROC).
3. **💥 Off-Support Error Exploitation**: Differentiating directly through a continuous world model pushes 70D–336D action chunks outside the feasible expert manifold, triggering wrist saturation and closed-loop collapse.

**NomosWAM** resolves all three failures with a unified **Propose → Verify → Distill** paradigm: constrain candidate actions to a learned feasible support, use a **read-only dual causal verifier** combining a **Control-Affine World Model ($E_\phi$)** (exact zero-bias hold invariance `0.000` and pose antisymmetry `−0.818`) and a **Contrastive PMI Direction ($D_\psi^{\mathrm{contr}}$)** (`0.998–1.000` wrong-task AUROC, `195×` bimanual suppression), and distill verified transitions via **unnormalized weighted flow matching**—discarding all auxiliary modules at deployment for **0 ms test-time overhead**.

<div align="center">
  <img src="docs/figures/nomoswam-c2-pathologies.png" alt="Three coupled pathologies of differentiable WAMs and NomosWAM causal fixes" width="96%">
  <p><sub><b>Figure 1.</b> Diagnostic probes of the three coupled WAM pathologies and NomosWAM's fixes: (A) Control-affine world model eliminates hold/reverse state shortcuts; (B) Cross-task contrastive direction eliminates shared-motion confounding; (C) On-support proposals + read-only verification prevent off-support gradient hacking (8.8% → 70.2%).</sub></p>
</div>

---

## ✨ Key Highlights

- 🔬 **Exact Structural Invariants (`ControlAffineVisualWorld`)**: Contact-gated low-rank state-conditioned Jacobians guarantee $E_\phi(\bar{z}, A_{\mathrm{hold}}) \equiv 0$ and $E_\phi(\bar{z}, -u) = -E_\phi(\bar{z}, +u)$ algebraically across both 7-DoF single-arm (65D features) and 14-DoF bimanual (156D features) embodiments.
- 🎯 **Contrastive PMI Progress Direction (`ContrastiveDirection`)**: Cross-task InfoNCE isolates instruction-specific visual progress without failure labels, lifting wrong-task cosine AUROC from `0.560` to `0.998` on LIBERO and achieving `195×` wrong-task suppression across 50 RoboTwin tasks.
- 🛡️ **Read-Only Dual-Gate Unnormalized Distillation**: Combines visual relevance ($w_{\mathrm{obs}}$) and counterfactual action-effect consistency ($w_{\mathrm{act}}$) via geometric mean $w = \sqrt{w_{\mathrm{obs}} w_{\mathrm{act}}}$ without batch renormalization—safely learning from action-free videos, 50%–75% contaminated corpora, corrupted action proposals, and reward-free autonomous rollouts.
- 🤖 **Cross-Embodiment Scalability**: Scales seamlessly from a **16.68M-parameter** dual-view flow policy (LIBERO) to a **6.02B-parameter** three-camera bimanual Fast-WAM backbone with rank-16 LoRA (RoboTwin 2.0).
- ⚡ **Zero Deployment Overhead**: All world models, contrastive verifiers, and inverse dynamics proposers are training-only; closed-loop execution runs the base flow-matching policy unchanged (**0 ms** extra latency).

---

## 📊 Main Benchmark Results

### 1. Scarce-Label & Uncurated Video Learning on LIBERO-10% (3 Seeds, 18,000 Official Episodes)

Each task provides only **2–4 labeled demonstrations (10%)** alongside 90% action-free videos (zero actions, zero future proprioception, zero rewards/quality labels). Every condition is evaluated on the exact same 1,000 official initial states per seed (`seeds 42 / 73 / 137`).

| Method | Unlabeled Pool | Success / 3,000 | Mean ± SD | Paired Gain | 95% Task×Seed CI |
|---|---|---:|---:|---:|---:|
| Pure 10% BC (`bc_10pct`) | None | 1,763 | 58.77 ± 1.80% | — | — |
| Gen-IDM + VPA (`clean_gen_idm`) | Clean 90% | 2,023 | 67.43 ± 1.95% | +8.67 pp vs BC | [+4.20, +13.30] |
| **NomosWAM (`clean_c2`)** | Clean 90% | **2,043** | **68.10 ± 0.66%** | **+9.33 pp** vs BC (`+4.80 pp` Long vs IDM) | **[+4.83, +13.80]** |
| Naive Gen-IDM (`uncur_gen_idm`) | 50% Uncurated* | 1,430 | 47.67 ± 3.59% | −11.10 pp vs BC | [−17.20, −4.50] |
| Contr. $D_\psi$ Only (`uncur_dir_only`) | 50% Uncurated* | 1,857 | 61.90 ± 4.21% | +14.23 pp vs IDM | [+9.20, +19.23] |
| **NomosWAM (`uncur_c2`)** | 50% Uncurated* | **1,866** | **62.20 ± 3.20%** | **+14.53 pp** vs IDM (`+3.43 pp` vs BC) | **[+9.80, +19.17]** |

<sub>*50% Uncurated = 50% clean + 25% real failed rollouts + 25% same-suite wrong-task clips. Under an extreme 75% dirty pool, NomosWAM retains <b>58.25%</b> vs <b>41.25%</b> for Naive Gen-IDM (+17.00 pp). In the controlled <b>action-corruption ablation</b> (clean videos, 50% corrupted proposals, 3 seeds), Control-Affine $E_\phi$ independently adds <b>+3.30 pp</b> over vision-only filtering (<b>84.23%</b> vs <b>80.93%</b>).</sub>

<div align="center">
  <img src="docs/figures/nomoswam-c2-results.png" alt="LIBERO-10% 3-seed paired success rates and confidence intervals" width="96%">
  <p><sub><b>Figure 2.</b> 18,000-episode 3-seed paired evaluation on LIBERO-10% across clean and 50% uncurated video pools, with task-level and crossed task×seed 95% bootstrap confidence intervals.</sub></p>
</div>

### 2. Cross-Embodiment 6.02B Bimanual RoboTwin 2.0 (12 Hard Tasks, 2,400 Episodes)

Adapting a frozen **6.02B three-camera Fast-WAM** backbone via rank-16 LoRA on a **50% contaminated autonomous interaction pool** across 12 challenging bimanual tasks (100 Clean + 100 Randomized episodes per task):

| Method | Clean (1,200 eps) | Randomized (1,200 eps) | Overall (2,400 eps) | Gain vs Naive LoRA |
|---|---:|---:|---:|---:|
| Pretrained Base (Fast-WAM 6.02B) | 85.83% | 77.08% | 81.46% | — |
| Naive LoRA (Unfiltered Pool) | 61.67% | 55.00% | 58.33% | — |
| Vision-Only Filter (Contr. $D_\psi$ Only) | 50.83% | 50.00% | 50.42% | −7.92 pp |
| **NomosWAM (Std)** | 82.50% | 73.33% | **77.92%** | **+19.58 pp** |
| **NomosWAM (Strict)** | **83.33%** | **77.08%** | **80.21%** | **+21.88 pp** (`+29.79 pp` vs Vision-Only) |

### 3. Full-Supervision Baselines & Reward-Free Self-Improvement

| Benchmark / Setting | Protocol | Result | Notes |
|---|---|---|---|
| **LIBERO (4 Suites, Full Supervision)** | 40 tasks × 50 official starts (`2,000 eps`, seed 42) | **96.15%** (`1,923 / 2,000`) | 16.68M dual-view 4-step flow policy (`9.52 ms` P50) |
| **RoboTwin 2.0 (50 Tasks, Full Supervision)** | 50 tasks × 200 unseen starts (`10,000 eps`, seed 42) | **92.38%** (`9,238 / 10,000`) | Clean `93.10%` · Randomized `91.66%` (Fast-WAM `91.83%`, LingBot-VA `92.24%`) |
| **LIBERO-100% Reward-Free Self-Improvement** | Autonomous rollouts, zero rewards (`2,000 eps`) | **95.70%** | Beats offline baselines (`94.20%` / `94.00%`) and pure BC (`95.25%`) |

---

## 🚀 Quick Start

### 1. Installation

```bash
git clone https://github.com/<your-org>/NomosWAM.git
cd NomosWAM

# Optional: configure cluster/project storage paths if applicable
source scripts/storage_env.sh

python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,plots]"
```

> **Optional Dependencies**: Install DeepSpeed extras with `pip install -e ".[zero]"`. Simulator setup helpers are provided in `scripts/setup_sim.sh`, `scripts/libero.requirements.txt`, and `scripts/robotwin.requirements.txt`.

### 2. Instant Offline Verification (CPU, <10 seconds)

Recompute every locked benchmark table, paired difference, and bootstrap confidence interval directly from the tracked CSV/JSON manifests in `docs/data/`:

```bash
python scripts/reproduce_tables.py
```

Run the unit tests verifying exact control-affine physical invariants (`hold = 0.000`, pose antisymmetry), zero future-proprioception leakage, and evaluation protocols:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_c2.py tests/test_effect.py tests/test_rt_wam.py
```

### 3. Running Core Experiments

| Experiment | Command | Documentation |
|---|---|---|
| **LIBERO-10% NomosWAM** (Clean & 50% Uncurated, 3 seeds) | `python -u scripts/run_c2_study.py --steps 12000 --eval-trials 25` | [c2_study.md](docs/c2_study.md) |
| **LIBERO-10% Action-Corruption Ablation** | `python -u scripts/run_libero_action_ablation.py` | [c2_study.md](docs/c2_study.md) |
| **LIBERO-100% Reward-Free Self-Improvement** | `python -u scripts/run_libero_100pct_nomoswam.py` | [c2_study.md](docs/c2_study.md) |
| **RoboTwin 2.0 6.02B Causal Verification** (12 hard tasks) | `python -u scripts/run_robotwin_nomoswam.py` | [robotwin.md](docs/robotwin.md) |
| **RoboTwin 2.0 Fast Parallel Evaluation** | `python -u scripts/eval_robotwin_fast.py --help` | [robotwin.md](docs/robotwin.md) |
| **LIBERO Full-Supervision Training & 3-Seed Ablation** | `bash scripts/train_semantic.sh` · `bash scripts/run_libero_ablation.sh` | [code_plan.md](docs/code_plan.md) · [ablation.md](docs/ablation.md) |
| **RoboTwin 2.0 Full-Supervision Adaptation** | `bash scripts/train_robotwin_wam.sh full` · `python scripts/eval_robotwin_wam.py` | [robotwin.md](docs/robotwin.md) |
| **Interactive Local Evaluation Portal** (FastAPI + Web UI) | `bash scripts/serve_portal.sh` (listens on `127.0.0.1:8772`) | [code_plan.md](docs/code_plan.md) |

---

## 📁 Repository Structure

```text
NomosWAM/
├── configs/                 # YAML configs for LIBERO, RoboTwin 2.0, ablations & eval protocols
│   ├── data/
│   ├── evaluation/
│   ├── experiment/          # effect.yaml, libero_ablation.yaml, robotwin_wam.yaml, ...
│   └── model/
├── docs/                    # Motivation, theory, benchmarks, tracked manifests & figures
│   ├── data/                # Verified CSV/JSON result manifests (used by reproduce_tables.py)
│   ├── figures/             # Publication-ready PNG/SVG/PDF charts & diagrams
│   └── *.md                 # Detailed guides (see Documentation Hub below)
├── scripts/                 # Training, evaluation, diagnostic probes & reporting entrypoints
│   ├── run_c2_study.py              # LIBERO-10% 3-seed clean & uncurated video study
│   ├── run_libero_action_ablation.py # Action-corruption decoupled ablation
│   ├── run_libero_100pct_nomoswam.py # LIBERO-100% reward-free self-improvement
│   ├── run_robotwin_nomoswam.py     # RoboTwin 2.0 6.02B bimanual causal verification
│   ├── eval_robotwin_fast.py        # Fast multi-GPU parallel RoboTwin evaluator
│   └── reproduce_tables.py          # Zero-GPU manifest table & CI verifier
├── src/nomoswam/            # Core Python package
│   ├── semantic/            # c2.py (single-arm), rt_c2.py (bimanual 6.02B), effect.py, rt_wam*.py
│   ├── evaluation/          # fast_libero.py, fast_robotwin.py, simulator.py, worker.py
│   ├── models/              # Flow-matching policy, dynamics & bridge modules
│   ├── orchestration/       # SQLite job queue, dispatcher & report generation
│   └── server/              # FastAPI backend for live rollout inspection portal
├── tests/                   # 166 unit & integration tests (invariants, protocols, training)
├── web/                     # Optional React/Vite frontend for live rollout inspection
├── CONTRIBUTING.md          # Developer & contribution guide
├── LICENSE                  # MIT License
└── pyproject.toml           # Package metadata & dependencies
```

---

## 📚 Documentation Hub

| Guide | Description |
|---|---|
| 🏠 [Documentation Index](docs/README.md) | Recommended reading paths for researchers, reviewers, and practitioners |
| 💡 [Motivation](docs/motivation.md) | Intuitive problem story and diagnostic discovery of the three WAM failure modes |
| 📐 [Method & Theory](docs/method.md) | Full equations, proofs of exact control-affine invariants & contrastive PMI optimality |
| 🔬 [Diagnostic & Verification Study](docs/c2_study.md) | Causal probes, 18,000-episode LIBERO-10% study, action corruption, 6.02B RoboTwin & self-improvement |
| 📊 [Benchmark Results](docs/results.md) | Consolidated numbers, confidence intervals, and honest evidence boundaries |
| 🧪 [Full-Supervision Ablation](docs/ablation.md) | 3-seed paired LIBERO-100% ablation isolating the differentiable semantic loss |
| 🤖 [RoboTwin 2.0 Guide](docs/robotwin.md) | 6.02B 3-camera Fast-WAM LoRA training, fast parallel evaluation & bimanual verification |
| 🛠️ [Training & Reproduction](docs/code_plan.md) | Step-by-step training, verification, and checkpoint audit commands |
| 💾 [Storage & Recovery](docs/storage.md) | Storage isolation, environment variables, and fault-tolerant recovery |

---

## 📝 Citation

If you find **NomosWAM** useful in your research, please consider citing our work:

```bibtex
@article{nomoswam2026,
  title   = {NomosWAM: Decoupled Causal Verification for World-Action Manipulation Policies},
  author  = {NomosWAM Authors},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## 🙏 Acknowledgements

This project builds upon and evaluates against outstanding open-source robotics benchmarks and models including [LIBERO](https://libero-project.github.io/), [RoboTwin 2.0](https://robotwin-platform.github.io/), and [Fast-WAM](https://arxiv.org/abs/2603.16666).

## 📄 License

Released under the [MIT License](LICENSE).
