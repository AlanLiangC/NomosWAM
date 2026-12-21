# 📚 NomosWAM Documentation Hub

Welcome to the documentation for **NomosWAM** — a unified **Propose–Verify–Distill** framework for training visuomotor manipulation policies with causal world-action verifiers from scarce demonstrations, uncurated action-free videos, and reward-free autonomous rollouts.

## Reading Guide

| Document | Audience | Summary |
|---|---|---|
| 💡 [Motivation](motivation.md) | Everyone | Intuitive walkthrough of why forward world-model prediction fails as a direct policy optimizer, the three coupled failure mechanisms, and why decoupled causal verification solves them. |
| 📐 [Method & Theory](method.md) | Researchers | Full mathematical formulation: language-aligned differentiable WAM baseline, Control-Affine World Model ($E_\phi$), Contrastive PMI Direction ($D_\psi^{\mathrm{contr}}$), Dual-Gate Verification, and Unnormalized Distillation. |
| 🔬 [Diagnostic & Verification Study](c2_study.md) | Researchers | Complete causal probes, 18,000-episode 3-seed LIBERO-10% paired study (clean & 50% uncurated), action-corruption ablation, 6.02B bimanual RoboTwin 2.0 transfer, and LIBERO-100% reward-free self-improvement. |
| 📊 [Benchmark Results](results.md) | Reviewers & Users | Consolidated official numbers, statistical confidence intervals, cross-embodiment summaries, and evidence scope across LIBERO and RoboTwin 2.0. |
| 🧪 [LIBERO Full-Supervision Ablation](ablation.md) | Researchers | Controlled 3-seed paired evaluation (18,000 official episodes) isolating the differentiable semantic loss under saturated 100% supervision. |
| 🤖 [RoboTwin 2.0 Bimanual Guide](robotwin.md) | Practitioners | 6.02B 3-camera Fast-WAM LoRA adaptation, fast parallel evaluator, and 12-task bimanual NomosWAM verification protocol. |
| 🛠️ [Training & Reproduction Guide](code_plan.md) | Practitioners | End-to-end commands for environment setup, table reproduction, single-arm & bimanual training, and closed-loop evaluation. |
| 💾 [Storage & Recovery](storage.md) | Cluster Users | Storage isolation, cache variables (`TMPDIR`, `NOMOS_RUNTIME`, `NOMOS_RUNS`), checkpoint layout, and job recovery. |

## Tracked Data & Figures

- **Verification Tables (`docs/data/`)**: Small, self-contained CSV & JSON manifests verified by `python scripts/reproduce_tables.py` (`benchmarks.json`, `benchmark_tasks.csv`, `libero_ablation.json`, `libero_ablation_tasks.csv`, `libero_branches.json`, `libero_branches.csv`, `libero_c2_study.json`, `libero_c2_tasks.csv`).
- **Publication Figures (`docs/figures/`)**: Vector (SVG/PDF) and raster (PNG) figures illustrating the semantic alignment baseline, three diagnostic pathologies, 3-seed LIBERO-10% gains, and full-supervision paired ablations.
