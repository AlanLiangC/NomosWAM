<div align="center">

# 🤖 NomosWAM

### *面向世界-动作操作策略的解耦因果验证框架*

<p>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.7+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-006B58?style=flat-square" alt="License: MIT"></a>
  <a href="docs/results.md"><img src="https://img.shields.io/badge/LIBERO-96.15%25-195D94?style=flat-square" alt="LIBERO 96.15%"></a>
  <a href="docs/robotwin.md"><img src="https://img.shields.io/badge/RoboTwin%202.0-92.38%25-64479B?style=flat-square" alt="RoboTwin 2.0 92.38%"></a>
  <a href="docs/c2_study.md"><img src="https://img.shields.io/badge/部署开销-0%20ms-006B58?style=flat-square" alt="部署开销 0 ms"></a>
  <a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/Code%20Style-Ruff-D7FF64?style=flat-square&logo=ruff&logoColor=black" alt="Code Style: Ruff"></a>
</p>

<p>
  <a href="README.md">English</a> · <strong>简体中文</strong> · <a href="docs/README.md">📚 文档总览</a> · <a href="docs/results.md">📊 评测结果</a> · <a href="docs/code_plan.md">🛠️ 复现指南</a>
</p>

</div>

---

## 🎯 项目简介

准确预测动作后果通常被视为世界-动作模型（WAMs）指导机器人策略学习的充分基础。然而，我们在**单臂 LIBERO** 与 **60.2 亿参数双臂 RoboTwin 2.0** 上发现了一个鲜明反差：即便基于语言对齐的可微 WAM 基线在全监督下已取得超过 **92%** 的闭环成功率（LIBERO **96.15%** / RoboTwin 2.0 **92.38%**），直接通过世界模型反向传播优化动作在 18,000 局配对消融中并未带来稳定增益（$\Delta = -0.02\text{ pp}$），在动作监督稀缺时更会导致严重的策略崩溃（**59.75% → 8.75%**）。

系统因果诊断揭示了导致直接优化失效的**三重耦合机制**：
1. **⚡ 动作混淆（状态捷径）**：专家示范中状态与动作高度确定性耦合，普通前向世界模型仅凭当前画面就能猜出未来——给原地不动（`hold`）打出 `+0.904` 视觉余弦，甚至给完全反向（`-u`）动作打出 `+0.807`。
2. **🧭 共享运动导致的指令混淆**：仅在正样本上训练的方向网络吸收了跨任务共通的抬臂/伸手动作，给错误任务片段打出与正确任务几乎一样的高分（余弦 AUROC 仅 `0.560`）。
3. **💥 离流形误差利用**：直接沿世界模型对 70–336 维连续动作块求导，会将策略推离可行专家动作流形，引发腕部饱和与闭环崩溃。

为此，我们提出 **NomosWAM**——一种统一的 **「动作提议 → 因果验证 → 置信度蒸馏」** 框架：利用动作先验将候选约束在可行支撑流形内，将世界模型限定为**只读因果裁判**，融合具有精确结构不变量的**控制仿射世界模型 ($E_\phi$)**（原地不动精确 `0.000`、位姿精确反对称 `−0.818`）与**跨任务对比语义方向 ($D_\psi^{\mathrm{contr}}$)**（错任务 AUROC `0.998–1.000`，双臂错任务压制 `195×`），通过**非归一化加权流匹配蒸馏**稳健利用无动作视频、脏数据池与无奖励自主交互，并在部署时移除所有辅助模块（**0 ms 额外推理开销**）。

<div align="center">
  <img src="docs/figures/nomoswam-c2-pathologies.png" alt="可微 WAM 三重失效机制与 NomosWAM 因果修复" width="96%">
  <p><sub><b>图 1.</b> 世界-动作模型指导策略的三重病症及 NomosWAM 解法：（A）控制仿射结构消除原地/反向捷径；（B）跨任务对比方向消除共享运动混淆；（C）流形内提议 + 只读因果验证彻底杜绝离流形梯度劫持（8.8% → 70.2%）。</sub></p>
</div>

---

## ✨ 核心特性

- 🔬 **精确物理不变量（`ControlAffineVisualWorld`）**：基于接触门控的低秩状态条件雅可比算子，在代数上保证 $E_\phi(\bar{z}, A_{\mathrm{hold}}) \equiv 0$ 与 $E_\phi(\bar{z}, -u) = -E_\phi(\bar{z}, +u)$，统一覆盖单臂 65D 与双臂 156D 动作特征。
- 🎯 **对比 PMI 进展方向（`ContrastiveDirection`）**：无需任何失败标注，仅通过跨任务 InfoNCE 自动抵消共通运动，将 LIBERO 错任务余弦 AUROC 从 `0.560` 提升至 `0.998`，并在 50 项 RoboTwin 任务上实现 `195×` 错任务压制。
- 🛡️ **只读双门控非归一化蒸馏**：将视觉任务相关性 $w_{\mathrm{obs}}$ 与动作因果一致性 $w_{\mathrm{act}}$ 经几何平均 $w = \sqrt{w_{\mathrm{obs}} w_{\mathrm{act}}}$ 融合且不做批内重归一化，安全应对无动作视频、50%–75% 污染视频、损坏动作提案及无奖励自主交互。
- 🤖 **跨具身与跨尺度扩展**：从 **16.68M 参数**双视角单臂流匹配策略（LIBERO）无缝扩展至冻结 **60.2 亿参数**三相机双臂 Fast-WAM + rank-16 LoRA（RoboTwin 2.0）。
- ⚡ **零部署推理开销**：所有世界模型、对比验证器与逆动力学提议器仅用于训练阶段；闭环部署仅运行原始流匹配策略（**0 ms** 额外延迟）。

---

## 📊 核心实验结果

### 1. LIBERO-10% 无动作视频与未清洗视频学习（3 种子，18,000 官方局）

每项任务仅提供 **2–4 条动作标注示范（10%）**，其余 90% 为无动作、无未来本体且无质量标签的视频。所有条件在完全相同的 1,000 个官方初态 / 种子（`seed 42 / 73 / 137`）上配对评测：

| 方法 | 无标注视频池 | 成功 / 3,000 | 均值 ± 标准差 | 配对增益 | 95% 任务×种子置信区间 |
|---|---|---:|---:|---:|---:|
| 纯 10% BC（`bc_10pct`） | 无 | 1,763 | 58.77 ± 1.80% | — | — |
| Gen-IDM + VPA（`clean_gen_idm`） | 干净 90% | 2,023 | 67.43 ± 1.95% | 相对 BC +8.67 pp | [+4.20, +13.30] |
| **NomosWAM（`clean_c2`）** | 干净 90% | **2,043** | **68.10 ± 0.66%** | **相对 BC +9.33 pp**（Long 较 IDM `+4.80 pp`） | **[+4.83, +13.80]** |
| 朴素 Gen-IDM（`uncur_gen_idm`） | 50% 未清洗* | 1,430 | 47.67 ± 3.59% | 相对 BC −11.10 pp | [−17.20, −4.50] |
| 仅对比方向（`uncur_dir_only`） | 50% 未清洗* | 1,857 | 61.90 ± 4.21% | 相对 IDM +14.23 pp | [+9.20, +19.23] |
| **NomosWAM（`uncur_c2`）** | 50% 未清洗* | **1,866** | **62.20 ± 3.20%** | **相对 IDM +14.53 pp**（相对 BC `+3.43 pp`） | **[+9.80, +19.17]** |

<sub>*50% 未清洗池 = 50% 干净 + 25% 真实失败自主 rollout + 25% 同套件错任务片段。在极端 75% 脏视频池下，NomosWAM 稳守 <b>58.25%</b>（朴素 Gen-IDM 崩至 <b>41.25%</b>，+17.00 pp）。在 <b>3 种子动作损坏消融</b>（视频干净、50% 候选动作损坏）中，控制仿射世界模型 $E_\phi$ 相对纯视觉过滤独立提升 <b>+3.30 pp</b>（<b>84.23%</b> vs <b>80.93%</b>）。</sub>

<div align="center">
  <img src="docs/figures/nomoswam-c2-results.png" alt="LIBERO-10% 3 种子 18,000 局配对结果" width="96%">
  <p><sub><b>图 2.</b> LIBERO-10% 3 种子 18,000 局配对评测结果与任务级 / 任务×种子双重 95% 置信区间。</sub></p>
</div>

### 2. 60.2 亿参数双臂 RoboTwin 2.0 跨具身验证（12 难任务，2,400 局）

在冻结的 **60.2 亿参数三相机 Fast-WAM** 主干上通过 rank-16 LoRA 适配 **50% 污染的自主交互池**（12 个高难双臂任务 × 100 Clean + 100 Randomized = 2,400 局）：

| 方法 | Clean (1,200 局) | Randomized (1,200 局) | 总体 (2,400 局) | 相对朴素 LoRA |
|---|---:|---:|---:|---:|
| 预训练基座（Fast-WAM 6.02B） | 85.83% | 77.08% | 81.46% | — |
| Naive LoRA（未过滤污染池） | 61.67% | 55.00% | 58.33% | — |
| 仅视觉过滤（Contr. $D_\psi$ Only） | 50.83% | 50.00% | 50.42% | −7.92 pp |
| **NomosWAM (Std)** | 82.50% | 73.33% | **77.92%** | **+19.58 pp** |
| **NomosWAM (Strict)** | **83.33%** | **77.08%** | **80.21%** | **+21.88 pp**（相对纯视觉 `+29.79 pp`） |

### 3. 全监督基线可靠性与无奖励自主改进

| 基准 / 场景 | 评测协议 | 成功率 | 说明 |
|---|---|---|---|
| **LIBERO 全套（全监督）** | 40 任务 × 50 官方初态（`2,000 局`，seed 42） | **96.15%** (`1,923 / 2,000`) | 16.68M 双视角 4 步流匹配策略（P50 `9.52 ms`） |
| **RoboTwin 2.0 全套（全监督）** | 50 任务 × 200 unseen 初态（`10,000 局`，seed 42） | **92.38%** (`9,238 / 10,000`) | Clean `93.10%` · Randomized `91.66%` |
| **LIBERO-100% 无奖励自主改进** | 自主交互零奖励蒸馏（`2,000 局`） | **95.70%** | 优于全离线基线（`94.20%` / `94.00%`）与纯 BC（`95.25%`） |

---

## 🚀 快速开始

### 1. 环境安装

```bash
git clone https://github.com/<your-org>/NomosWAM.git
cd NomosWAM

# 可选：若在共享集群或项目卷工作区，先加载存储环境变量
source scripts/storage_env.sh

python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,plots]"
```

### 2. 秒级离线复算与单元测试（仅需 CPU）

基于仓库内跟踪的 [docs/data/](docs/data/) 清单，无需 GPU 即可独立复算全部正式成绩、配对差值与 95% 置信区间：

```bash
python scripts/reproduce_tables.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_c2.py tests/test_effect.py tests/test_rt_wam.py
```

### 3. 核心实验与评测入口

| 实验任务 | 运行命令 | 详细文档 |
|---|---|---|
| **LIBERO-10% 无动作与未清洗视频研究（3 种子）** | `python -u scripts/run_c2_study.py --steps 12000 --eval-trials 25` | [c2_study.md](docs/c2_study.md) |
| **LIBERO-10% 动作损坏解耦消融** | `python -u scripts/run_libero_action_ablation.py` | [c2_study.md](docs/c2_study.md) |
| **LIBERO-100% 无奖励自主改进** | `python -u scripts/run_libero_100pct_nomoswam.py` | [c2_study.md](docs/c2_study.md) |
| **RoboTwin 2.0 6.02B 双臂因果验证（12 难任务）** | `python -u scripts/run_robotwin_nomoswam.py` | [robotwin.md](docs/robotwin.md) |
| **RoboTwin 2.0 高速多卡并行评测** | `python -u scripts/eval_robotwin_fast.py --help` | [robotwin.md](docs/robotwin.md) |
| **LIBERO 全监督训练与 3 种子消融** | `bash scripts/train_semantic.sh` · `bash scripts/run_libero_ablation.sh` | [code_plan.md](docs/code_plan.md) · [ablation.md](docs/ablation.md) |
| **RoboTwin 2.0 全监督微调与万局评测** | `bash scripts/train_robotwin_wam.sh full` · `python scripts/eval_robotwin_wam.py` | [robotwin.md](docs/robotwin.md) |
| **可选本地评测看板（FastAPI + Web）** | `bash scripts/serve_portal.sh`（监听 `127.0.0.1:8772`） | [code_plan.md](docs/code_plan.md) |

---

## 📚 文档导航

| 文档 | 内容说明 |
|---|---|
| 🏠 [文档总览](docs/README.md) | 按读者角色推荐的阅读顺序与数据清单说明 |
| 💡 [研究动机](docs/motivation.md) | 从放碗实例出发，完整讲述三重失效机制与 NomosWAM 破局思路 |
| 📐 [方法与数学推导](docs/method.md) | 可微 WAM 基线、控制仿射定理 1、对比 PMI 定理 2 与双门控蒸馏实现对照 |
| 🔬 [诊断与多场景验证](docs/c2_study.md) | 因果探针、18,000 局 LIBERO-10%、动作损坏消融、6.02B 双臂 RoboTwin 与自主改进 |
| 📊 [正式结果汇总](docs/results.md) | 两套正式评测、置信区间与全部配对对照的权威口径 |
| 🧪 [LIBERO 全监督消融](docs/ablation.md) | 3 种子 18,000 局配对消融，严格检验饱和监督下语义损失的独立贡献 |
| 🤖 [RoboTwin 2.0 双臂指南](docs/robotwin.md) | 60.2 亿参数三相机 Fast-WAM 适配、高速并行评测与双臂因果验证 |
| 🛠️ [训练与复现步骤](docs/code_plan.md) | 端到端训练、恢复、审计与回归测试命令 |
| 💾 [存储与恢复约定](docs/storage.md) | 共享集群与容器环境下的缓存隔离与断点恢复约定 |

---

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源。欢迎通过 [CONTRIBUTING.md](CONTRIBUTING.md) 提交 Issue 与 Pull Request。
