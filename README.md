# NomosWAM

同一个目标可以有很多种做法，抓起碗的同一段动作也可以通向不同的目的地。我们想让机器人从一句话和眼前场景生成目标，预演自己的动作，再判断接下来还有多大机会把事情做成。

主实验使用 100% 动作标注，比较达到相同仿真成功率所需的总 GPU 小时。10% 和 20% 标注另测数据效率。现有代码可运行 B2 监督基线和第一版 M 系列。E1–E3 是下一版研究计划，尚无加速结论。

- [研究动机 · 放碗的两种目标和 338 次回放](docs/motivation.md)
- [代码计划 · E1 共享动作策略、E2 语言生成目标、E3 预演与反馈](docs/code_plan.md)
- [第一版实现参考 · 现有训练命令、公式和 Web 接口](docs/reference_v1.md)
- [八卡训练首日记录](docs/training_2026-12-14.md)和[第 28 轮训练分析](docs/analysis_2026-12-15.md)
- [上游 FastWAM](third_party/FastWAM) 保持独立，固定版本 `7faa71108368fbb3b6885649f112af607427a2d4`。

## 当前工作区的研究材料

本机的 `runs/reports` 指向项目存储 `../../../Artifacts/NomosWAM/reports`。离线 HTML 可以直接打开，配套 ZIP 含复核数据。它们不随 Git 分发。新导出按日期写入该目录。原始数据和权重沿用下方的持久路径。

| 想看什么 | 从仓库根目录打开 |
|---|---|
| 同一开头能否完成两个目标 | `runs/reports/2026-12-15/NomosWAM-intent-prefix.html` |
| 一个训练窗口到底学了什么 | `runs/reports/2026-12-15/NomosWAM-training-explained.html` |
| B2 前 28 轮曲线、逐任务结果与放碗录像 | `runs/reports/2026-12-15/NomosWAM-20261215.html` |
| 首日录像和数据包 | `runs/reports/2026-12-14/` |

训练日志、正式恢复点和可部署策略仍在 `runs/experiments`。仿真和队列仍在 `runs/evaluations` 与 `runs/queue.db`。视频潜变量缓存的校验与恢复说明在 `../../../Artifacts/NomosWAM/README.md`。

## 在当前工作区打开网页

```bash
source .venv/bin/activate
nomos doctor
nomos serve --port 8772
```

浏览器打开 [127.0.0.1:8772](http://127.0.0.1:8772)。服务已运行时直接访问即可。远程可用平台端口转发或 `ssh -N -L 8772:127.0.0.1:8772 user@host`。仅本机监听，无多用户鉴权。前端是本地静态文件，推理与环境在单独的进程中。

选择「新建评测」，选择 LIBERO / RoboTwin、断点、套件、任务、回合数和种子。双模型模式让两臂按相同初态顺序执行，一个场景只占用一张卡。运行中显示实时画面和进度，结束后同步拖动视频，进入「轨迹浏览」查看逐帧动作、本体状态或下载 JSON。带 smoke 的断点用于接线检查，没有可用策略性能的保证。

「研究验证」提供预训练效率曲线、世界模型预测与仿真的同步录像，以及同一后果在不同指令下的得分。[查看真实诊断页面](docs/research.png)。

![本机 LIBERO Goal 配对仿真回放，两个早期断点均未成功](docs/online-eval.png)

## 从干净环境安装

需要 Linux、能运行 BF16 的 CUDA GPU、与 PyTorch 匹配的 CUDA 工具链、EGL / Vulkan、Python 3.11 或 3.12、uv、Node.js 22.12+、npm、git 和 curl。真实测试使用一台 8 卡主机。先确认 `third_party/FastWAM/src/fastwam` 在本地，若上游目录未检出则执行 `git submodule update --init --recursive`。

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e '.[zero,dev]'
npm --prefix web ci
npm --prefix web run build
scripts/setup_sim.sh all
nomos prepare --benchmark all
nomos doctor
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

`scripts/setup_sim.sh libero` 与 `scripts/setup_sim.sh robotwin` 可独立运行。它们使用独立的 Python 3.11 环境。RoboTwin 的 cuRobo 默认按本机算力 8.9 编译，其他 GPU 需相应设置 `TORCH_CUDA_ARCH_LIST`。官方纹理压缩包默认只下载评测所需的 unseen 部分。准备仿真依赖需要互联网。模型与原始数据使用现有本地目录，原始权重缺失时不自动下载。

| 可覆盖的环境变量 | 默认位置 |
|---|---|
| `DATA_ROOT` | `/inspire/dataset/fastwam-robotwin-libero/version-20260810` |
| `MODEL_ROOT` | 项目相对路径 `../../pure_checkpoints`，其下包含 `Wan-AI/Wan2.2-TI2V-5B` |
| `NOMOS_RUNTIME` | `.runtime`，存放仿真环境、派生权重、文本和可选潜变量缓存 |
| `NOMOS_RUNS` | `runs`，存放清单、训练状态、模型、队列与评测结果 |
| `LIBERO_ROOT` / `LIBERO_PYTHON` | `.runtime/sim/LIBERO` / `.runtime/envs/lib311/bin/python` |
| `ROBOTWIN_ROOT` / `ROBOTWIN_PYTHON` | `.runtime/sim/RoboTwin` / `.runtime/envs/rt311/bin/python` |

## 新环境的最短运行路径

下列命令假设运行目录中没有同名的旧版训练记录。当前工作区可直接使用 `nomos doctor` 列出的断点。

```bash
# 可先只验证数据划分
nomos prepare --benchmark all --data-only
# 每个基准各抽一个真实回合做重置、单步与配对检查
python scripts/check_sim.py libero
python scripts/check_sim.py robotwin
# 新环境需先完成上面的权重准备。每次冒烟仅更新一步
nomos train --experiment libero_10pct --variant M1 --batch 8 --workers 0 --smoke
nomos train --experiment robotwin_10pct --variant M1 --batch 8 --workers 0 --smoke
nomos eval --checkpoint libero_10pct-M1-seed42-smoke-s1-0000001 --suite libero_spatial --task libero_spatial/0
nomos eval --checkpoint robotwin_10pct-M1-seed42-smoke-s1-0000001 --suite demo_clean --task adjust_bottle
```

## 复现第一版实验

当前 CLI 的 100% 实验默认 M6 和提前介入协议。M6 的冻结指令打分没有通过诊断，下面的冒烟检查只验证反向路径。本机已有双卡冒烟断点，可直接执行第二行。

```bash
nomos train --experiment libero_100pct --variant M6 --gpus 2 --batch 2 --workers 0 --smoke
nomos probe --checkpoint libero_100pct-M6-seed42-smoke-s1-0000001 --mode gradient --suite libero_goal --task libero_goal/3
```

旧版监督对照默认使用八张 GPU。下方示例只用于新运行目录。已有作业要用创建时相同的配置恢复，见[首轮实测命令](docs/training_2026-12-14.md)。本机 B2 已完成第一阶段，第二阶段因通信超时中断，详见[当前实验状态](docs/code_plan.md)。若只跑前 100 步并保存可恢复断点，加 `--until-step 100`。

```bash
nomos train --experiment libero_100pct --variant B2 --seed 42
```

将 `libero_100pct` 换为 `robotwin_100pct` 即可使用双臂基准。完成的配对实验可用 `nomos compare` 复算，具体命令见[第一版实现参考](docs/reference_v1.md)。
