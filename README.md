# NomosWAM · Semantic Alignment

**同一条指令可以有很多种做法。机器人偏离了示范，哪些差别值得纠正？**

NomosWAM 让策略提出动作，让世界模型预测执行这段动作会发生什么，再结合指令判断这一步是否仍在推进任务。只要预计效果达到示范附近，语义损失就归零。动作模仿仍负责教会机器人怎样控制手臂和夹爪。

[用放碗的例子理解动机](docs/motivation.md) · [方法与核心流程图](docs/method.md) · [训练与验证](docs/code_plan.md) · [RoboTwin 双臂迁移](docs/robotwin.md) · [实验结果与证据](docs/results.md) · [存储与清理](docs/storage.md)

## 当前结果

| 检查 | 结果 | 怎么读 |
|---|---:|---|
| LIBERO 四套 40 项任务 | **1,923 / 2,000 · 96.15%** | 每项 50 局，独立仿真统计整套策略的成功率 |
| 同一场景换三条放碗指令 | **15 / 16 组** | 固定开局与噪声，三条指令逐一执行且都成功 |
| 固定动作分叉，两边最终都成功 | **98 / 170 对** | 替代动作也通过了局部语义门槛。分干预方式的结果见[动作分叉](docs/results.md#动作分叉) |

三组检查各有自己的分母，均来自 LIBERO。正式训练用全部带标注的训练示范，一次端到端更新策略、世界模型和指令方向网络。LIBERO 训练约 23.42M 个参数，部署只用 16.68M 参数的策略和预计算的指令特征。

**RoboTwin 全量微调已完成。** [三相机方案](docs/robotwin.md#当前方案)在约 6B 的冻结主干上，用 27,250 条训练示范联合训练动作适配器和视觉语义评分器。全量模型在开发集和另一组复核开局分别成功 94/100，发布版分别成功 92/100 和 93/100。[两组短测](docs/results.md#robotwin-的配对评测)单独统计。最终 EMA 的 [10,000 局正式评测](http://127.0.0.1:8772/?job=8f97cdb39fe54589&view=report)已启动，全部完成后才报告正式成绩。

## 直接看结果

- RoboTwin `8f97cdb39fe54589` · [8 路直播](http://127.0.0.1:8772/?job=8f97cdb39fe54589&view=live) · [完整轮次与分任务成绩](http://127.0.0.1:8772/?job=8f97cdb39fe54589&view=report) · [录像和控制轨迹](http://127.0.0.1:8772/?job=8f97cdb39fe54589&view=traces)
- LIBERO `0214565cb6634e1c` · [四套正式成绩](http://127.0.0.1:8772/?job=0214565cb6634e1c&view=report) · [录像和控制轨迹](http://127.0.0.1:8772/?job=0214565cb6634e1c&view=traces)

[本机评测器](http://127.0.0.1:8772)只监听本机，远程访问可转发 8772 端口。「研究验证」页可查看语义纠正比例，并拖动示例分数观察容差怎样影响损失。选择「新建评测」可以运行真实仿真，或选择两个断点在相同开局上比较。

每个新终端先在仓库根目录加载项目盘环境。以下两条复核命令使用已有数据和 CPU。

```bash
source scripts/storage_env.sh
source .venv/bin/activate
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
python scripts/report_effect.py
python scripts/score_branches.py
```

逐项结果在 `runs/reports/libero-semantic-v4-effect-seed42/tasks.csv`，正式复核与动作分叉分别写入同目录的 `results.json` 和 `branch-scores.json`。标识中的版本号沿用原始断点名，便于追溯。

## 训练与评测

- 默认配置为 [effect.yaml](configs/experiment/effect.yaml)，训练入口为 `bash scripts/train_semantic.sh`。同名实验中断后可恢复，已完成时直接返回现有断点和任务号。独立重训需在配置中另取 `name`。
- RoboTwin 使用 [robotwin_wam.yaml](configs/experiment/robotwin_wam.yaml) 和 `bash scripts/train_robotwin_wam.sh all`。已有验证结果时用 `bash scripts/train_robotwin_wam.sh full` 启动或恢复全量训练。训练后完成留出验证，正式仿真单独提交。
- 训练优先使用 8 张卡，网页任务排队等待。服务未启动时，在仓库根目录运行 `bash scripts/serve_portal.sh`。它会在后台启动网页并检查连接，已有服务时直接复用。见 [RoboTwin 评测与恢复](docs/robotwin.md#正式评测与网页恢复)。
- [实现与复核步骤](docs/code_plan.md)给出了数据路径、损失函数、梯度流向、训练监控和检查命令。运行产物写入项目盘。
