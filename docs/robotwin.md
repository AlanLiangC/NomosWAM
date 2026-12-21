# RoboTwin 双臂训练与评测

## 当前方案

**最终策略成功 9,238/10,000 局。** 干净场景 4,655/5,000，随机化场景 4,583/5,000。使用三相机 Fast-WAM，在一个训练循环里联合学习动作适配器、视觉后果和指令方向。最终 EMA 为 `robotwin-wam-visual-v2-seed42-s1-0026680`。

正式评测任务号 `8f97cdb39fe54589` · [外部对照与证据范围](results.md#robotwin-的正式评测) · [数学定义](method.md#robotwin-的视觉变化评分)

### 数据与训练预算

| 数据 | 训练轨迹 | 原始控制步 | 轨迹总时长 | 留出轨迹 |
|---|---:|---:|---:|---:|
| RoboTwin，50 Hz | 27,250 | 6,020,408 | 33.45 小时 | 250 |
| LIBERO，20 Hz | 1,672 | 271,163 | 3.77 小时 | 40 |

RoboTwin 共有 50 项任务，每项 550 条，545 条用于微调、5 条留出。三路相机同步记录同一次控制，时长只算一遍。训练集有 14,355 条去重指令。本次微调与留出集按整条轨迹隔离。发布模型配套的归一化统计覆盖 27,500 条轨迹，无法保证基座训练时没有见过本地留出轨迹。留出误差仅用于跟踪训练。

五轮适配从已有 RoboTwin 任务能力的发布模型起步。LIBERO 则从通用视觉特征出发训练 50 轮。两套任务的训练预算不能直接换算。

- [数据读取](../src/nomoswam/semantic/rt_wam_data.py)按每 8 帧取一个起点，要求同一轨迹内存在第 24 步的图像。动作仍按原生 50 Hz 读取。每轮 682,868 个有效起点，分片补齐 140 个，8 卡各 16 个样本，合计每轮 5,336 步，5 轮共 **26,680 步**。
- [策略](../src/nomoswam/semantic/rt_wam.py)加载 `robotwin_uncond_3cam_384.pt` 的第 29,355 步，冻结约 60.2 亿参数的主干。动作网络最后 12 层的自注意力和交叉注意力 Q、V 使用秩 16 的 LoRA。策略更新 3,145,728 个参数，训练辅助模块更新 7,733,056 个，合计 **10,878,784**。部署只需原策略和 LoRA，语言特征由冻结的 T5 提供。
- 输入拼图高 384、宽 320，上方头部相机，下方左腕和右腕。双臂 14 维绝对关节及夹爪目标沿用发布版归一化。部署去噪 10 次，预测 32 步，执行前 24 步后重新观察，覆盖 0.48 秒。末尾不足 32 步时屏蔽越界动作的模仿损失。
- [语义纠正](../src/nomoswam/semantic/rt_wam_effect.py)衡量执行前 24 步比原地保持多带来了什么视觉变化。世界模型看当前视觉、本体和动作，方向网络看当前视觉、本体和指令。未来图像只用于监督两者。评分向量只含视觉特征，画面仍可见机械臂。策略从独立噪声生成候选，得分低于示范超过 0.01 才纠正。[方法与公式](method.md#robotwin-的视觉变化评分)解释了梯度流向。
- [训练配置](../configs/experiment/robotwin_wam.yaml)使用语义权重 0.01，策略和辅助模块的峰值学习率分别为 0.000025、0.0003，预热 500 步，EMA 衰减 0.99。首轮按打乱的轨迹流式编码，每卡在 2,048 个窗口内打乱，之后各卡在整个分片内重排。冻结 VAE 的特征只需编码一次。

### 验证与恢复

本机已有首轮模型、原始示范和仿真资源。以下命令从仓库根目录执行。需要重做原生推理一致性检查时，在显卡空闲时运行 `python scripts/check_rt_wam.py`。已核对两段完整预测，最大绝对误差均为 0。

```bash
source scripts/storage_env.sh
source .venv/bin/activate
bash scripts/train_robotwin_wam.sh all
```

1. `pilot` 复用已完成的开局，在每任务 16 条示范上跑两轮。先比较小模型和发布模型，再在完全相同的 100 个开局上测试短训 EMA。按场景逐局保存，失败和超时也计数。已有短训结果时无需重复执行。
2. `full` 只执行[启动检查](../src/nomoswam/semantic/rt_wam_gate.py)和全量训练。必须完成全部配对，相比小模型净增至少 10 胜，两类场景均无净损失，相比发布基座最多净退 3 胜。还会校验数据清单、训练配置、EMA、有效语义梯度和权重哈希。全量从发布权重重新初始化，中断后用同一命令从全量断点恢复。`all` 依次执行前两项。
3. [训练循环](../src/nomoswam/semantic/rt_wam_train.py)每 20 步记录一次，第 50 步、每 500 步及每轮结束更新恢复状态。第 50 步和每轮结束导出可供网页评测的策略。每轮用 250 条留出轨迹各一个固定中部窗口跟踪关节和夹爪误差，同时在训练分片上抽 32 个批次测量语义梯度。最终策略固定为第 26,680 步的 EMA。
4. 训练完成后写入验证与选定权重。[正式评测脚本](../scripts/eval_robotwin_wam.py)校验最终 EMA、训练步数、发布权重标识和留出验证记录，再将任务登记到网页共用队列。开发集与复核的 100 局各自单列。

本次实验目录为 `runs/experiments/robotwin-wam-visual-v2-seed42/`。查看 `gate.json` 核对短训结果，`plan.json` 核对数据量，`latest.json` 和 `metrics.jsonl` 跟踪更新，`progress.json` 对应已保存断点，`epoch-*.json` 和 `heldout.json` 记录中间及最终诊断，`selection.json` 在成功结束后生成。日志位于 `.runtime/logs/rt3/full.log`。

### 正式评测与网页恢复

最终 EMA `robotwin-wam-visual-v2-seed42-s1-0026680` 对应任务 `8f97cdb39fe54589`。使用种子 42、unseen 指令，干净与随机化场景各 50 项，每项 100 局。8 卡每卡同时运行两个仿真环境，共享策略，每路直播显示该卡的第一个环境。已结束的任务保留逐局回放。控制频率 50 Hz，每 10 步录一帧，另存末帧。每步动作和状态都保留。

- 网页看板支持实时切换 GPU 观看直播、查看已落盘回合与完整轮次统计，以及在轨迹页筛选「仅未成功」并检查录像与逐步动作。
- 看板默认监听 `127.0.0.1:8772`，远程访问可通过 SSH 端口转发 `ssh -N -L 8772:127.0.0.1:8772 <user>@<host>`。

在仓库根目录执行以下命令恢复网页。容器重启后也用同一命令。共享队列保存在 `runs/queue.db`，调度器取得 GPU 锁后会接续未完成的运行中作业。对已标为失败的作业，在原记录点「重试」即可。

```bash
source scripts/storage_env.sh
bash scripts/serve_portal.sh
```

需要从命令行启动或恢复本次正式任务时，加载虚拟环境后运行 `python scripts/eval_robotwin_wam.py`。首次运行会在前台持有 GPU 锁到评测结束，长任务可放在独立的 tmux 会话。已运行时复用原任务号，已完成时直接读取成绩。任务号存于实验目录的 `full.json`，原始记录在 `runs/evaluations/8f97cdb39fe54589/`。全部 10,000 局完成后生成 `summary.json`。网页和本次评测日志分别在 `.runtime/logs/portal/8772.log` 与 `.runtime/logs/rt3/official.log`。

### 全量结果复核

开发配对位于 `runs/reports/robotwin-v3/development/1850/`，全量分析保存在 `runs/reports/robotwin-v3/`。下面前四项可在 CPU 上运行，最后一项会占用显卡。每个新终端先加载项目盘环境。

```bash
source scripts/storage_env.sh
source .venv/bin/activate
python scripts/verify_semantic_eval.py 8f97cdb39fe54589
python scripts/confirm_rt_wam.py --report
python scripts/analyze_rt_wam.py
python scripts/check_rt_wam_arm.py
python scripts/check_rt_wam_arm.py --policy
```

- `final-pairs.json` 分开汇总开发集与种子 42 的第 0 轮。复核使用冻结的 100 个专家可行开局。原任务已退出队列。[复核程序](../scripts/confirm_rt_wam.py)检查这 100 个开局的整体 SHA-256，读取初态摘要、场景种子、原始文字和步数上限，重新运行发布版和全量模型。每个模型每个任务在每类场景只跑 1 局。逐局记录放在 `round-42-0/`，与正式任务数据库隔离，保留步数、终局判定和策略调用耗时，未录制视频。
- `effect-audit.json` 使用两版 EMA 的世界模型和方向网络，对同一批留出窗口做换指令和改夹爪检查。`arm-audit.json` 只互换左右臂的单词，在相同真实视觉变化上比较指令方向。`arm-policy.json` 记录原始策略、短训、全量策略在成对指令下的首段关节目标差。加 `--policy` 会同时重算指令方向检查，可省略上一行。
- 需要补齐仿真记录时，先用 `python -m nomoswam.semantic.rt_pairs --all-tasks --checkpoint robotwin-wam-visual-v2-seed42-s1-0026680 --replan 24` 补开发集，再用 `python scripts/confirm_rt_wam.py` 补首轮复核。两项都只运行缺失开局，使用 8 张卡。正式全套为每模型 10,000 局，另行计分。

### 双臂 NomosWAM 因果验证与高速并行评测

为将 NomosWAM 的“提议—验证—蒸馏”范式扩展至 60.2 亿参数双臂策略并大幅缩短评测耗时，仓库提供以下模块与脚本：

- **双臂因果验证器（[rt_c2.py](../src/nomoswam/semantic/rt_c2.py)）**：采用 156 维双臂接触门控控制仿射世界模型（保持左右臂独立静止与反对称不变性）以及 50 任务跨指令对比方向（对错任务实现 **195×** 权重压制）。
- **12 难任务污染池验证（[run_robotwin_nomoswam.py](../scripts/run_robotwin_nomoswam.py)）**：在 50% 污染的自主交互池上，NomosWAM (Strict) 在 12 个难任务（2,400 局）取得 **80.21%** 成功率，相对朴素 LoRA（58.33%）提升 **+21.88 pp**，相对仅视觉过滤（50.42%）提升 **+29.79 pp**，且部署无额外开销。
- **高速并行评测器（[fast_robotwin.py](../src/nomoswam/evaluation/fast_robotwin.py) · [eval_robotwin_fast.py](../scripts/eval_robotwin_fast.py)）**：多卡多环境并行推理与断点续评，用于高效复现 RoboTwin 2.0 闭环成功率。

```bash
source scripts/storage_env.sh
source .venv/bin/activate
python -u scripts/run_robotwin_nomoswam.py
python -u scripts/eval_robotwin_fast.py --help
```
