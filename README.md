# NomosWAM · Semantic Alignment

**机器人可以和示范做得不一样。怎样判断哪些差别值得纠正？** 我们让世界模型预测不同动作从同一起点会带来怎样的局部变化，再沿指令要求的方向给变化打分。只有候选得分低于示范且超过容差时，策略才收到额外的语义纠正。动作监督始终保留。部署只运行策略。

[从放碗的例子理解动机](docs/motivation.md) · [流程图与数学推导](docs/method.md) · [NomosWAM-C2（ICML 主线：未清洗无动作视频验证）](docs/c2_study.md) · [正式结果](docs/results.md) · [LIBERO 消融](docs/ablation.md) · [训练和复核](docs/code_plan.md) · [存储与恢复](docs/storage.md)

## 两套正式评测

| 基准 | 选定策略 | 成功 / 总局数 | 成功率 | 按任务重采样的 95% 区间 |
|---|---|---:|---:|---:|
| [LIBERO 四套](http://127.0.0.1:8772/?job=0214565cb6634e1c&view=report) | 双视角策略，49,700 步 EMA | 1,923 / 2,000 | **96.15%** | 94.65%–97.55% |
| [RoboTwin 2.0](http://127.0.0.1:8772/?job=8f97cdb39fe54589&view=report) | 三相机 Fast-WAM 适配，26,680 步 EMA | 9,238 / 10,000 | **92.38%** | 89.40%–94.87% |

两行均为训练种子 42 的完整策略成绩。RoboTwin 的干净场景为 93.10%，随机化场景为 91.66%。LIBERO 使用约 16.68M 参数的部署策略，RoboTwin 基于已在该环境训练过的 Fast-WAM 发布权重。两者共享按后果判断的训练原则，视觉主干、动作表示和训练预算各自独立。

[原始计数和校验摘要](docs/data/benchmarks.json) · [逐任务 CSV](docs/data/benchmark_tasks.csv) · [LIBERO 回放](http://127.0.0.1:8772/?job=0214565cb6634e1c&view=traces) · [RoboTwin 回放](http://127.0.0.1:8772/?job=8f97cdb39fe54589&view=traces)

## 语义纠正的独立贡献与 NomosWAM-C2 升级

- **100% 全标注消融（饱和基线与病症诊断）**：[LIBERO 消融](docs/ablation.md)单独比较三个训练条件（3 种子 × 2,000 官方开局）。完整方法为 **95.62%**，关闭语义损失为 **95.63%**（差 **−0.02 pp**），零容差反降至 **94.80%**。因果探针据此定位出世界模型指导策略的三重病症：**动作混淆**（原地不动视觉余弦 `+0.904`）、**共享运动混淆**（错任务余弦 AUROC `0.560`）与**离流形动作劫持**（直接求导跌至 `8.75%`）。
- **NomosWAM-C2（双重去混淆 + 面向未清洗无动作视频的因果验证）**：[专题研究](docs/c2_study.md)提出控制仿射雅可比世界模型（精确静止不变 `0.000`、位姿反对称 `−0.818`）与任务对比语义方向（错任务后验 AUROC `1.000`、真实失败 `0.876`），以“生成式 IDM 流形内提议 + 双重因果验证”取代对世界模型直接求导。在 LIBERO-10%（每任务仅 2–4 条标注 + 90% 无动作视频）的 **18,000 局（3 种子 × 6 条件 × 1,000 官方初态）** 配对验证中：
  - **干净无动作视频池**：**68.10 ± 0.66%**，相对纯 10% BC（58.77%）提升 **+9.33 pp**（任务×种子双重 95% 区间 `[+4.83, +13.80]`），较生成式 IDM 在 LIBERO-Long 上 3/3 种子全胜（**+4.80 pp**）且跨种子方差缩小 3 倍；
  - **50% 未清洗视频池**（含真实失败 rollout 与错任务片段，零质量标签）：朴素生成式 IDM 被毒害跌至 **47.67%**（较 BC −11.10 pp），NomosWAM-C2 达到 **62.20 ± 3.20%**，较朴素 IDM 暴涨 **+14.53 pp**（双重区间 `[+9.80, +19.17]`），3/3 种子全部高于纯 10% BC（**+3.43 pp**）。[C2 数据 JSON](docs/data/libero_c2_study.json) · [逐任务 CSV](docs/data/libero_c2_tasks.csv)

## 在本机复核

每个新终端都在仓库根目录加载项目盘环境。[轻量复算](scripts/reproduce_tables.py)只需要 Python、NumPy 和仓库内的表格。它独立重建两项正式成绩、分叉判定和消融配对统计。网页与全量轨迹核验还需要本机训练和仿真记录。

```bash
source scripts/storage_env.sh
source .venv/bin/activate
python scripts/reproduce_tables.py
bash scripts/serve_portal.sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python scripts/report_benchmarks.py
```

[在线评测器](http://127.0.0.1:8772/)监听本机 8772，远程可用 SSH 或平台转发。可以选择断点和任务，启动单模型或双模型配对仿真，观看直播、查分场景指标、筛选失败并检查逐步控制轨迹。训练占用设备时，网页提交的作业排队等待。

| 任务 | 入口 |
|---|---|
| LIBERO 正式训练、恢复及仿真 | [训练说明](docs/code_plan.md) · `bash scripts/train_semantic.sh` |
| LIBERO 三组配对消融（100% 全标注） | [实验协议](docs/ablation.md) · [消融看板](http://127.0.0.1:8772/?view=research&study=libero) · `bash scripts/run_libero_ablation.sh` |
| NomosWAM-C2 三种子验证（10% + 未清洗无动作视频） | [专题报告与定理](docs/c2_study.md) · `python -u scripts/run_c2_study.py`，再运行 `python scripts/report_c2_study.py` |
| RoboTwin 训练与评测 | [数据、权重与命令](docs/robotwin.md) · `bash scripts/train_robotwin_wam.sh full`，再运行 `python scripts/eval_robotwin_wam.py` |
| 复核结果及训练选择 | [结果与证据范围](docs/results.md) · [产物位置](docs/storage.md) |
