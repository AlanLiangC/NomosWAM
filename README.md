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

三组检查各有自己的分母。正式训练用全部带标注的训练示范，一次端到端更新策略、世界模型和指令方向网络。LIBERO 训练约 23.42M 个参数，部署只用 16.68M 参数的策略和预计算的指令特征。上述成绩只覆盖 LIBERO。RoboTwin 复用同一架构，单独训练和评测。首轮入口为 `bash scripts/train_robotwin.sh`。已有首轮模型的工作区用 `bash scripts/retrain_robotwin.sh` 运行配对短测、全量续训、留出集验证和正式 A/B 仿真。

## 直接看结果

在[本机评测器](http://127.0.0.1:8772)打开任务 `0214565cb6634e1c`，查看逐任务结果、录像和控制轨迹。「研究验证」页可查看语义纠正比例，并拖动示例分数观察容差怎样影响损失。远程访问可转发 8772 端口。选择「新建评测」可以运行真实仿真，或选择两个断点在相同开局上比较。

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
- 训练优先使用 8 张卡，完成后自动评测最终策略。网页任务排队等待。服务未启动时，在已加载环境的终端运行 `nomos serve --port 8772`。
- [实现与复核步骤](docs/code_plan.md)给出了数据路径、损失函数、梯度流向、训练监控和检查命令。运行产物写入项目盘。
