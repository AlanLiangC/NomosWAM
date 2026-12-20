# NomosWAM 的存储与恢复

在这台机器上，`/tmp`、`/mnt` 和容器主目录都占用容器文件系统。把模型复制过去再删除，也不能保证已保存的镜像层会变小。**权重和数据直接读原件，新增文件写项目盘。**

## 启动前

在仓库根目录执行。第一行不依赖虚拟环境，安装依赖前就可以用。

```bash
source scripts/storage_env.sh
source .venv/bin/activate
nomos doctor
df -h "$TMPDIR" "$XDG_CACHE_HOME" .runtime runs
```

`nomos`、`scripts/setup_sim.sh` 和本机的 `.runtime/fast-env.sh` 会加载同一套设置。单独运行 Python、pytest、uv、pip、npm 或编译脚本前，先在当前终端加载第一行。设置只作用于当前进程及子进程，其他项目和系统启动文件保持原样。工作区以外的检出沿用当地环境。

## 文件放在哪里

下表的 `$P` 是 `/inspire/qb-ilm2/project/spatiotemporal-intelligence-research/ky26298`。仓库位于 `$P/Projects/WAM-VLA/NomosWAM`。

| 内容 | 路径与用法 |
|---|---|
| 原始数据 | `/inspire/dataset/fastwam-robotwin-libero/version-20260810`，只读 |
| 预训练权重 | `$P/Projects/pure_checkpoints/Wan-AI`，FastWAM 和文本预计算共用，直接读取原件 |
| FastWAM RoboTwin 发布权重 | `$P/Projects/pure_checkpoints/yuanty/fastwam/8eaceeb24c3cc92ff2a9c9a9d266a4941b836705/`，当前三相机微调直接读取 384 高度的模型和配套统计，导出时只保存策略适配器 |
| 三相机视觉特征 | `.runtime/robotwin-wam/<哈希>/` 按数据清单、VAE 和采样间隔隔离，约 33 GiB。可选预读把 RGB 放在 Linux 匿名内存，`ram.json` 只记录进程和索引，首轮读完后自动释放。预读不可用时直接读取原视频 |
| 三相机微调与诊断 | `runs/experiments/robotwin-wam-visual-v2-seed42/` 保存断点和指标，`runs/reports/robotwin-v3/` 保存推理校验与配对汇总，`.runtime/logs/rt3/` 保存本次日志 |
| 仿真环境、派生权重、文本和训练特征 | 仓库的 `.runtime/`，按数据和模型版本隔离 |
| 训练断点、队列、仿真录像 | 仓库的 `runs/experiments/`、`runs/queue.db`、`runs/evaluations/` |
| 报告与可复核材料 | `$P/Artifacts/NomosWAM/`，仓库的 `runs/reports` 指向其中的 `reports/` |
| 安装、下载与编译缓存 | `$P/Artifacts/NomosWAM/cache/tools/`，覆盖 uv、pip、npm、Hugging Face Hub、PyTorch、Triton、CUDA 和 Numba 的常用缓存 |
| 临时文件 | `$P/.nwt/`，由 `TMPDIR`、`TMP`、`TEMP` 指向。短路径给 Python 多进程的 Unix 套接字留出空间 |

新建大缓存前先检查 `realpath`、`df -h` 与已有副本。需要跨节点复用的结果移入对应的持久目录。临时工作用 `mktemp -d "$TMPDIR/nomos.XXXXXXXX"` 或 Python 的 `TemporaryDirectory()`，任务结束只清理本次创建的目录。共享目录中的套接字、锁、其他任务的文件不能批量删除。

保持 `NOMOS_RESUME_CACHE` 未设置，训练直接使用项目盘上的恢复状态。不要通过覆盖 `NOMOS_RUNTIME`、`NOMOS_RUNS`、`MODEL_ROOT`、`DATA_ROOT` 或 `ROBOTWIN_ASSET_CACHE` 把文件引回容器。某些依赖会忽略 `TMPDIR`。例如 robosuite 1.4 固定写入 `/tmp/robosuite.log`，本机 LIBERO 环境已关闭这一路文件日志，仍保留控制台告警。重建环境时安装脚本会保留已有的私有配置。


## 当前结果与复核材料

| 记录 | 位置 |
|---|---|
| LIBERO，训练种子 42 | `runs/experiments/libero-semantic-v4-effect-seed42/`、`runs/evaluations/0214565cb6634e1c/` |
| RoboTwin，训练种子 42 | `runs/experiments/robotwin-wam-visual-v2-seed42/`、`runs/evaluations/8f97cdb39fe54589/` |
| RoboTwin 选型与启动核验 | `runs/experiments/robotwin-wam-visual-v2-seed42-pilot/` 与 `runs/reports/robotwin-v3/development/`，后者的 `reference/` 仅供复现开发开局 |
| 双臂复核与审计 | `runs/reports/robotwin-v3/` 中的 `round-42-0/`、`final-pairs.json`、`effect-audit.json`、`arm-audit.json` 和 `arm-policy.json` |
| LIBERO 三组消融 | 原始模型复用种子 42 的正式结果。新增 `runs/experiments/libero-effect-*-seed*/` 与对应 `full.json` 记录的评测目录，日志在 `.runtime/logs/libero-ablation/`，复核在 `runs/reports/libero-ablation/` |
| NomosWAM-C2 三种子验证与探索筛选 | `runs/reports/libero-c2-study/` 保存 3 种子独立生成式 IDM、18 组模型权重、18,000 局官方初态评测记录；`runs/reports/icml-explore/` 保存 5 轮 8 卡机制探针与压力测试记录；导出表格位于 `docs/data/libero_c2_study.json` 与 `docs/data/libero_c2_tasks.csv` |
| LIBERO 审计 | `runs/reports/libero-semantic-v4-effect-seed42/` 保留梯度、分叉、恢复记录。`runs/reports/semantic-branches-v1/` 保留 240 对固定干预和 SHA-256 清单 |
| 便于分享的表格 | [docs/data](data/) 只包含小型汇总、逐项计数与校验摘要。原始视频、数据、日志、断点、预训练参数及网页数据库留在项目盘 |
| 网页与后台 | `runs/queue.db` 存储任务与逐局元数据，训练和评测由 `runs/gpus.lock` 串行调度。网页日志 `.runtime/logs/portal/8772.log`，启动 `bash scripts/serve_portal.sh` |

每条正式结果要一起保留实验目录中的配置、`resume.pt`、最终 EMA 导出、选择文件、数据清单和任务映射。每个评测回合包括数据库记录、`trace.json` 和 `video.mp4`。复核使用[这两个入口](code_plan.md#5-一次完整复核)。训练中断时重新运行同名启动器。网页断线或关闭浏览器不改变队列。

## 已清理的材料

2026-12-17 仅处理已停止使用的 NomosWAM 文件。五个旧实验、三个中断评测、两轮旧开发筛选的权重和旧双臂 160 像素每五步一帧的派生缓存等共 46,216 个文件已移除，按删除前分配块统计约 186.19 GiB。原始数据、三相机 Fast-WAM 特征、文本、仿真依赖、当前模型和 12,000 个正式回合保留。清理前后正式回合的 SHA-256 一致，SQLite 完整性检查通过。

- 本次清单在 `$P/Artifacts/NomosWAM/archive/benchmarks-20261217/manifest.json`。其中 `moves` 记录保留材料的去向，`targets` 记录已删除的文件组。仅保留了小型选型凭证和旧索引供追溯，删除的旧权重与录像无法从清单恢复。旧双臂派生输入可由原数据和 `rt_frames.py` 重建。
- 早期清理见 `$P/Artifacts/NomosWAM/archive/semantic-cleanup-20261216/manifest.json`。本项目的早期临时文件归档在 `$P/Artifacts/NomosWAM/archive/2026-12-15/tmp/`。其他项目的迁移清单和恢复工具在 `$P/Artifacts/Archive/2026-12-15/tmp/RESTORE.tsv` 和同目录 `restore.sh`，与本项目分开管理。
