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
| RoboTwin 三路视频预处理 | `.runtime/robotwin-rgb-160-s5-v1/<清单哈希>/`，全部约 177 GiB，含训练和验证的图像、动作、合并后的文本特征。可选预读用 Linux 匿名共享内存，显卡载入后释放 |
| RoboTwin 快速验证及日志 | `runs/reports/robotwin-effect-screen/` 保存八组结果，`.runtime/logs/robotwin/` 存放运行日志，`.runtime/robotwin-deploy-test/` 是独立的部署自测 |
| RoboTwin 续训 | `runs/reports/robotwin-v2/` 保存开发集配对和逐步误差，`.runtime/logs/rt2/` 保存运行日志。正式评测复用原回合时以硬链接保留视频和轨迹，原文件与新文件都应视为只读 |
| 训练断点、队列、仿真录像 | 仓库的 `runs/experiments/`、`runs/queue.db`、`runs/evaluations/` |
| 报告与可复核材料 | `$P/Artifacts/NomosWAM/`，仓库的 `runs/reports` 指向其中的 `reports/` |
| 安装、下载与编译缓存 | `$P/Artifacts/NomosWAM/cache/tools/`，覆盖 uv、pip、npm、Hugging Face Hub、PyTorch、Triton、CUDA 和 Numba 的常用缓存 |
| 临时文件 | `$P/.nwt/`，由 `TMPDIR`、`TMP`、`TEMP` 指向。短路径给 Python 多进程的 Unix 套接字留出空间 |

新建大缓存前先检查 `realpath`、`df -h` 与已有副本。需要跨节点复用的结果移入对应的持久目录。临时工作用 `mktemp -d "$TMPDIR/nomos.XXXXXXXX"` 或 Python 的 `TemporaryDirectory()`，任务结束只清理本次创建的目录。共享目录中的套接字、锁、其他任务的文件不能批量删除。

保持 `NOMOS_RESUME_CACHE` 未设置，训练直接使用项目盘上的恢复状态。不要通过覆盖 `NOMOS_RUNTIME`、`NOMOS_RUNS`、`MODEL_ROOT`、`DATA_ROOT` 或 `ROBOTWIN_ASSET_CACHE` 把文件引回容器。某些依赖会忽略 `TMPDIR`。例如 robosuite 1.4 固定写入 `/tmp/robosuite.log`，本机 LIBERO 环境已关闭这一路文件日志，仍保留控制台告警。重建环境时安装脚本会保留已有的私有配置。

## 2026-12-15 清理记录与恢复

- 本项目的旧下载脚本、仿真日志和测试材料在 `$P/Artifacts/NomosWAM/archive/2026-12-15/tmp/`。`manifest.json` 记录原路径和文件名，`SHA256SUMS` 用于校验，`cleanup.json` 记录已清除的通用临时项。旧脚本以文本保存，里面的历史路径已停用。原先的 Wan 软链接已移除，原始权重保留。
- 之前整理的旧版 VAE 缓存及恢复命令见 `$P/Artifacts/NomosWAM/README.md`。它来自 100% 标注运行，不能用作低标注数据或新版目标特征。
- 其他项目的大文件按组放在 `$P/Artifacts/Archive/2026-12-15/tmp/`。目录末尾的 `tmp` 表示来源。每个包都经过 SHA-256 回读和 GNU tar 与原文件逐项比对。`RESTORE.tsv` 列出原路径、大小、包名、校验值和逐项恢复命令。`moved.tsv` 记录移出时间。已归档的旧路径没有回链，依赖这些路径的任务需改用恢复后的目录。

从仓库根目录查找原路径。下面最后一行演示只恢复 SimWAM 的一个目录。恢复脚本会先校验所选包，再解到项目盘的 `restored/` 下的新目录。省略第二个参数可恢复整组，先确认空间足够。

```bash
archive="$(realpath ../../../Artifacts/Archive/2026-12-15/tmp)"
grep -F 'simwam_qualitative_cpu' "$archive/RESTORE.tsv"
bash "$archive/restore.sh" SimWAM simwam_qualitative_cpu_ldg4jfev
```

## 当前 Semantic Alignment 运行

主配置为 [effect.yaml](../configs/experiment/effect.yaml)。下表中的 `$run` 指 `libero-semantic-v4-effect-seed42`。当前[成绩和统计分母](results.md)可以在清理后的工作区直接复核。

| 位置 | 内容与用途 |
|---|---|
| `runs/data/libero_100pct.json` | 训练与留出示范清单、归一化参数和切分哈希 |
| `.runtime/libero-rgb-224-v1/<清单哈希>/` | 双视角 RGB 缓存，1,672 条训练示范共约 76.03 GiB，继续训练和梯度审计可复用 |
| 数据集的 `text_embeds_cache/libero/` 与仓库的 `.runtime/text/libero/` | 优先使用数据集随附的指令特征，缺失时读项目缓存 |
| `$TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth` | 视觉主干初始化权重 |
| `runs/experiments/$run/` | `resume.pt` 保存最后训练状态，`checkpoints/` 有 12 个策略导出，`s1-0049700` 是正式策略。中间断点用于在同一评分器下比较训练进程 |
| `runs/queue.db`、`runs/evaluations/0214565cb6634e1c/` | 正式任务、2,000 条回合记录、视频与逐步状态、额外 48 局放碗检查 |
| `runs/reports/$run/` | `results.json`、`tasks.csv`、训练统计、梯度、动作分叉和留出集复核。`attempt-1/` 记录中断恢复证据 |
| `runs/reports/semantic-branches-v1/` | 固定的 240 对分叉输入与结局，保留采集策略标识。可以独立复算分数，旧采集策略权重已移除 |
| `runs/reports/effect-r1/`、`runs/reports/effect-r2/` | 当前架构的两组开发对照，含训练设置、逐局配对、参数和选择记录 |
| `.runtime/logs/semantic/v4.log` | 本次完整训练日志。已运行的网页服务继续写入 `.runtime/logs/eval512/web-server.log` |

固定分叉集的 `SHA256SUMS` 包含 240 个数据文件和 240 个配套说明文件。清单自身的 SHA-256 为 `955aee47c44372fdef1b6667bc538886d948034294420ba6fcf6fe86b572992a`。从仓库根目录执行 `(cd runs/reports/semantic-branches-v1 && sha256sum --check --quiet SHA256SUMS)` 即可逐个检查。

## 2026-12-16 旧实验清理

已删除本项目先前 13 个训练目录、59 个旧评测任务及关联的恢复点、回放和诊断材料。包括早先在项目盘归档的 10 个训练和 53 个已完成评测，以及工作区里的 3 个训练和 6 个评测。另清理了单独用于渲染排查的 8 局小测试及其独立数据库。按删除前文件系统分配块计约 **450.86 GiB**。清理前核对归属、旧迁移清单和进程占用，持有设备锁并在事务内精确删除旧任务。当前 2,000 条回合记录的整体哈希在清理前后相同，SQLite 完整性检查通过。

清单位于 `$P/Artifacts/NomosWAM/archive/semantic-cleanup-20261216/manifest.json`。`action=delete` 的条目已删除，清单只保留元数据，无法从中恢复旧断点或旧回放。之前的 `archive/2026-12-16/manifest.json` 记载当时的迁移动作，其中的旧 `runs/` 后来已删除。`action=archive` 的旧文档、专用脚本和按日期导出的离线报告已核验后移入新清单旁的 `history/`。原始数据、基模、共享缓存、仿真环境和其他项目归档均保留。

以下只读命令核对当前队列和清理时的回合记录。

```bash
source scripts/storage_env.sh
source .venv/bin/activate
python - <<'VERIFY'
from nomoswam.config import RUNS, digest, read
from nomoswam.orchestration import store
path = RUNS / 'reports' / '..' / 'archive' / 'semantic-cleanup-20261216' / 'manifest.json'
record = read(path)
rows = store.episodes(record['retained_job'])
assert record['status'] == 'complete' and digest(rows) == record['retained_hash']
print(record['retained_job'], len(rows), sum(r['success'] for r in rows))
VERIFY
```
