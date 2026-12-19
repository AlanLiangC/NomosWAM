# NomosWAM 工作区存储约定

- 在仓库根目录先执行 `source scripts/storage_env.sh`，再安装、下载、编译、测试或运行独立脚本。每个新 shell 都要加载。调用 `nomos` 会自动设置当前进程和子进程的缓存路径。
- 本机的项目盘是 `/inspire/qb-ilm2/project/spatiotemporal-intelligence-research/ky26298`。禁止把项目数据、权重副本、断点、下载临时文件、编译缓存、视频或日志放在 `/tmp`、`/mnt` 或容器主目录。临时文件用 `$TMPDIR`，持久产物按 [存储与恢复](docs/storage.md) 放置。
- 直接读取已有数据与预训练权重。新增大文件前核实实际挂载点、可用空间和重复副本。勿把 `NOMOS_RESUME_CACHE` 指向容器。清理时只处理已确认归属且无进程占用的路径，迁移需核验并保留清单。

## 当前研究

主线为 [Semantic Alignment](docs/motivation.md)。从同一个状态和指令出发，根据动作预计造成的局部变化决定是否需要语义纠正。允许多种做法都合格，路径差异只作描述。

- 训练使用 [effect.yaml](configs/experiment/effect.yaml) 和 `bash scripts/train_semantic.sh`，完整流程见[训练与验证](docs/code_plan.md)。
- [当前结果](docs/results.md)分开记录正式仿真、同场景换指令、动作分叉和梯度审计。正式成功率反映整套策略表现，语义项的独立贡献看配对对照。

## 正式结果和消融

- 论文数字从 [逐任务表](docs/data/benchmark_tasks.csv) 和 [核验报告](docs/data/benchmarks.json) 读取。LIBERO 正式任务 `0214565cb6634e1c`，RoboTwin 正式任务 `8f97cdb39fe54589`。保留它们的队列记录、轨迹、视频、选定 EMA 和数据清单。网页入口 `bash scripts/serve_portal.sh`。
- [LIBERO 消融](docs/ablation.md)用 `bash scripts/run_libero_ablation.sh`，报告用 `python scripts/report_libero_ablation.py`。固定评测种子 42，独立改变训练种子。三组均在相同官方开局上测全套，额外换指令和动作分叉单列。
- 当前 [RoboTwin](docs/robotwin.md) 使用 `robotwin_wam.yaml`，训练入口 `bash scripts/train_robotwin_wam.sh full`，命令行复核使用 `python scripts/eval_robotwin_wam.py`。
