# NomosWAM

一条示范只记录了一种做法。能不能让机器人先在世界模型里试试自己的动作，再用视频基模判断后果是否符合指令，从而更快学会操作？

主实验用同一批完整示范，比较达到相同仿真成功率所需的 GPU 小时。10% 和 20% 标注另测数据效率。当前实现支持训练和检验这些假设，尚未证明加速。

- [为什么从放碗说起](docs/motivation.md)
- [代码计划、实验矩阵、验收标准和实测记录](docs/code_plan.md)
- [上游 FastWAM](third_party/FastWAM) 保持独立，固定版本 `7faa71108368fbb3b6885649f112af607427a2d4`。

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

## 测量预训练效率

100% 实验默认 M6 和提前介入协议。先用一次更新验证环境，再检查同一场景改变动作时，建议方向有没有带来更好的结果。下方以本机已保存的双卡配置为例。已有该断点时可直接执行第二行。

```bash
nomos train --experiment libero_100pct --variant M6 --gpus 2 --batch 2 --workers 0 --smoke
nomos probe --checkpoint libero_100pct-M6-seed42-smoke-s1-0000001 --mode gradient --suite libero_goal --task libero_goal/3
```

正式实验默认使用八张 GPU，可能耗时很长。以下命令会自动完成离线验证、开发集仿真、阶段切换、选点及完整评测。用相同命令恢复。门槛不通过时查看 `gate_failed` 和配对诊断，保留失败记录。

```bash
nomos train --experiment libero_100pct --variant B2 --seed 42
nomos train --experiment libero_100pct --variant M6 --seed 42
nomos compare --experiment libero_100pct --baseline B2 --candidate M6 --metric efficiency --seeds 42
```

将 `libero_100pct` 换为 `robotwin_100pct` 即可使用双臂基准。三个训练种子、低标注对照、公式与上线检查见[执行计划](docs/code_plan.md)。
