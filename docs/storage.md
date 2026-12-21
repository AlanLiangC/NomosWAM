# NomosWAM 存储与恢复指南

在共享集群或容器环境中，直接向 `/tmp` 或容器主目录写入大型数据集、权重缓存和仿真录像容易占满容器根分区。NomosWAM 通过统一的环境脚本与路径约定，将原始数据、缓存、断点与评测产物全部隔离到持久存储卷。

## 1. 环境初始化

在仓库根目录启动每个新终端时执行：

```bash
source scripts/storage_env.sh
source .venv/bin/activate
nomos doctor
```

`scripts/storage_env.sh` 调用 `src/nomoswam/storage.py`，仅在检测到特定集群工作区时导出项目卷缓存变量；在常规本地机器或外部克隆目录中不会篡改现有系统环境变量。

## 2. 目录与缓存约定

| 内容 | 默认位置 / 环境变量 | 说明 |
|---|---|---|
| 原始数据集 | `DATA_ROOT` | 只读访问原始 LIBERO / RoboTwin 轨迹数据，不创建多余副本 |
| 预训练权重 | `MODEL_ROOT` | 直接读取预训练视觉/语言主干与 Fast-WAM 发布权重 |
| 运行时派生缓存 | `.runtime/`（`NOMOS_RUNTIME`） | 仿真环境、文本嵌入、预编码视觉特征及运行日志，按版本隔离 |
| 训练断点与评测队列 | `runs/`（`NOMOS_RUNS`） | `runs/experiments/`、`runs/evaluations/`、`runs/reports/`、`runs/queue.db` |
| 临时文件与工具缓存 | `TMPDIR`、`XDG_CACHE_HOME` | 覆盖 `uv`、`pip`、`npm`、Hugging Face、PyTorch、Triton 与 CUDA 编译缓存 |
| 开源跟踪表格 | [docs/data/](data/) | 轻量 JSON/CSV 核验清单，可直接由 `scripts/reproduce_tables.py` 离线复算 |

> **提示**：保持 `TMPDIR` 为短路径，以避免 Python `multiprocessing` 创建 Unix 域套接字时触发路径长度上限。切勿将大型断点或 `runs/` 提交到 Git 仓库（已在 `.gitignore` 中排除）。

## 3. 断点恢复与本地评测看板

- **训练中断恢复**：使用同一启动命令重跑即可自动从对应实验目录下的 `resume.pt` 恢复模型、优化器、EMA 与步数；若配置或数据清单哈希不一致，程序将自动中止以防污染结果。
- **评测队列恢复**：队列元数据保存在 `runs/queue.db`，多任务通过 `runs/gpus.lock` 串行占用 GPU。执行 `bash scripts/serve_portal.sh` 可启动可选本地评测看板（默认监听 `127.0.0.1:8772`，远程可通过 SSH 端口转发访问）。
- **核心正式产物**：LIBERO 正式任务号 `0214565cb6634e1c` 与 RoboTwin 2.0 正式任务号 `8f97cdb39fe54589` 的逐任务计数与核验摘要已持久化于 [docs/data/benchmark_tasks.csv](data/benchmark_tasks.csv) 与 [docs/data/benchmarks.json](data/benchmarks.json)。
