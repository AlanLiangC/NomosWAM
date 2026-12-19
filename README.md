# NomosWAM · Semantic Alignment

**机器人可以和示范做得不一样。怎样判断哪些差别值得纠正？** 我们让世界模型预测不同动作从同一起点会带来怎样的局部变化，再沿指令要求的方向给变化打分。只有候选得分低于示范且超过容差时，策略才收到额外的语义纠正。动作监督始终保留。部署只运行策略。

[从放碗的例子理解动机](docs/motivation.md) · [流程图与数学推导](docs/method.md) · [正式结果](docs/results.md) · [LIBERO 消融](docs/ablation.md) · [训练和复核](docs/code_plan.md) · [存储与恢复](docs/storage.md)

## 两套正式评测

| 基准 | 选定策略 | 成功 / 总局数 | 成功率 | 按任务重采样的 95% 区间 |
|---|---|---:|---:|---:|
| [LIBERO 四套](http://127.0.0.1:8772/?job=0214565cb6634e1c&view=report) | 双视角策略，49,700 步 EMA | 1,923 / 2,000 | **96.15%** | 94.65%–97.55% |
| [RoboTwin 2.0](http://127.0.0.1:8772/?job=8f97cdb39fe54589&view=report) | 三相机 Fast-WAM 适配，26,680 步 EMA | 9,238 / 10,000 | **92.38%** | 89.40%–94.87% |

两行均为训练种子 42 的完整策略成绩。RoboTwin 的干净场景为 93.10%，随机化场景为 91.66%。LIBERO 使用约 16.68M 参数的部署策略，RoboTwin 基于已在该环境训练过的 Fast-WAM 发布权重。两者共享按后果判断的训练原则，视觉主干、动作表示和训练预算各自独立。

[原始计数和校验摘要](docs/data/benchmarks.json) · [逐任务 CSV](docs/data/benchmark_tasks.csv) · [LIBERO 回放](http://127.0.0.1:8772/?job=0214565cb6634e1c&view=traces) · [RoboTwin 回放](http://127.0.0.1:8772/?job=8f97cdb39fe54589&view=traces)

## 语义纠正的独立贡献

[LIBERO 消融](docs/ablation.md)单独比较三个训练条件，每个条件用 3 个训练种子，在相同的 2,000 个开局评测。完整方法为 **95.62%**，关闭语义损失为 **95.63%**，分别完成 5,737 和 5,738 局。按未取整的成功率计算，差值为 **−0.02 个百分点**。当前结果未显示语义项带来稳定的成功率增益。[固定动作分叉](docs/results.md#动作分叉)另看世界模型如何判别同一起点的不同动作。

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
| LIBERO 三组配对消融 | [实验协议](docs/ablation.md) · [消融看板](http://127.0.0.1:8772/?view=research&study=libero) · `bash scripts/run_libero_ablation.sh` |
| RoboTwin 训练与评测 | [数据、权重与命令](docs/robotwin.md) · `bash scripts/train_robotwin_wam.sh full`，再运行 `python scripts/eval_robotwin_wam.py` |
| 复核结果及训练选择 | [结果与证据范围](docs/results.md) · [产物位置](docs/storage.md) |
