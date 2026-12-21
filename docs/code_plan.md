# Semantic Alignment 的实现与验证

[动机](motivation.md) · [RoboTwin 双臂训练与评测](robotwin.md) · [实测结果](results.md) · [存储路径](storage.md)

本项目的主线是一个端到端训练任务。策略提出候选动作块，世界模型预测局部后果，指令方向网络给出当前要推进的变化。三个模块从同一批带动作标注的示范中联合学习。训练结束后导出一个策略，闭环执行时只需要当前观测、本体状态、指令特征和采样噪声。

## 1. 从一个训练窗口看数据流

以下用 LIBERO 的 20 Hz 控制举例。当前 RoboTwin 用三相机 FastWAM 生成一份 32 步候选，按实际执行的前 24 步计算视觉变化。[双臂训练与恢复](robotwin.md#当前方案)给出数据、模型、配对判断和全量训练命令。

假设在时刻 $t$ 看见机械臂即将抓碗。记当前状态为 $z$，指令为 $c$，示范接下来 10 步的动作为 $A$。记半秒后真实观测编码出的状态为 $z^+$。

| 模块 | 能看到什么 | 学习目标 |
|---|---|---|
| 策略 $\pi$ | 当前 $z$、指令 $c$、噪声与去噪时间 | 预测一段干净的 10 × 7 动作，并生成可执行候选 |
| 世界模型 $F$ | $z$ 和待执行的动作块 | 用真实转移学习预测 $z^+$ |
| 指令方向 $D$ | $z$ 和 $c$ | 从成功示范学习当前阶段有用的变化方向 |

[数据窗口](../src/nomoswam/semantic/data.py)由同一条轨迹内的 $t$ 和 $t+10$ 两个时刻组成。$z^+$ 既是学习转移的标签，也是**另一个独立决策起点**，用来预测从 $t+10$ 开始的动作。尾部不足 10 步时无效位置用噪声替换并屏蔽损失。生成 $t$ 的候选时只给策略 $t$ 的观测。

- **视觉与本体。** [相机处理](../src/nomoswam/semantic/frames.py)检查外部、腕部相机原图均为 512 × 512、20 Hz，按双线性插值分别缩到 224 × 224。训练和仿真共用缩放代码。两视角共享 ImageNet 初始化的 ResNet-18，每个视角提取 256 维空间特征。本体 8 维按训练集极值归一化后乘 4，总共 520 维。
- **语言。** [文本编码](../src/nomoswam/semantic/model.py)对缓存的冻结 T5 非填充词向量求均值并归一化，得到 4,096 维向量。减去训练指令均值，再由策略和方向网络各自投影到 256 维。
- **动作。** [EffectPolicy](../src/nomoswam/semantic/effect.py)在噪声与示范的插值上直接预测干净动作块。`endpoint` 指去噪终点的整段动作。训练一半样本使用部署时的四个时间点，其余随机采样。部署从高斯噪声开始，每一步向预测的干净动作移动剩余步数的倒数，四步完成。输出裁剪到有效范围，夹爪前向二值化，反向用直通估计。
- **状态转移。** [Dynamics](../src/nomoswam/semantic/model.py)按顺序将 10 步动作分成 5 对，使用同一个残差网络更新 5 次。输入没有语言。世界模型学习预测特征和本体状态，无需生成像素。

## 2. 对齐的对象与梯度

将一个状态变化 $x$ 拆为视觉部分 $x_v$ 和本体部分 $x_q$。分开限制两部分的最大模长，小变化仍保留其幅度。

$$
h(x)=\frac{x}{\max(1,\lVert x\rVert_2)},\qquad
u(x)=\frac{[h(x_v),h(x_q)]}{\sqrt{2}}.
$$

$D(z,c)$ 输出单位向量。它从示范中学习此刻应发生的变化。对任意待评动作 $a$，定义

$$
S_{z,c}(a)=D(z,c)^\top u\big(F(z,a)-z\big).
$$

这个分数是预测变化在任务方向上的投影。它没有经过成功概率校准。对示范 $A$ 和候选使用相同的 $F$、$D$、起点和指令，避免把真实后继与预测后继直接混作两边的分数。允许的动作集合是

$$
\mathcal A_{\mathrm{ok}}(z,c;A)=
\{a\mid S_{z,c}(a)\ge S_{z,c}(A)-\delta\},\quad \delta=0.025.
$$

这个集合由当前场景、任务和参照动作共同决定。多个候选可以同时合格。我们只设了相对示范的下限，没有假定任意两个合格动作彼此等价。

从当前策略独立采样 $a_1,a_2$，用 $\operatorname{sg}$ 表示停止梯度。实现见 [EffectModel.score、align 和 components](../src/nomoswam/semantic/effect.py)。

$$
\begin{aligned}
L_\mathrm{dir}&=1-D(z,c)^\top u(z^+-z),\\
L_\mathrm{sem}&=\tfrac12\sum_{j=1}^{2}
\max\big(0,\operatorname{sg}(S_{z,c}(A))-\delta-S_{z,c}(a_j)\big),\\
L&=L_\mathrm{action}+0.25L_\mathrm{world}+0.10L_\mathrm{dir}+0.05L_\mathrm{sem}.
\end{aligned}
$$

| 损失 | 怎样算 | 更新谁 |
|---|---|---|
| $L_\mathrm{action}$ | 两个独立决策起点的动作均方误差各占一半 | 策略、视觉编码与策略语言投影 |
| $L_\mathrm{world}$ | 预测后继与真实后继的视觉均方误差，加本体均方误差除以 $4^2$ | 世界模型。两端观测特征都停止梯度 |
| $L_\mathrm{dir}$ | 用 1 减去示范实际变化在预测方向上的投影 | 指令方向网络及其语言投影。观测特征停止梯度 |
| $L_\mathrm{sem}$ | 两个候选各自低于下限的差额，达标则为零 | 梯度经候选动作回到策略。固定评分使用的世界模型参数、方向和起点，保留世界模型对动作的导数 |

只有语义项使用容差。策略还会收到动作模仿梯度。训练没有使用分叉的成功标签、额外仿真回放或未来目标输入。任务终局由仿真器独立判定。

## 3. 训练与恢复

每个新终端都从仓库根目录开始。已有项目盘环境可直接运行。

```bash
source scripts/storage_env.sh
source .venv/bin/activate
nomos doctor
df -h "$TMPDIR" .runtime runs
```

[主配置](../configs/experiment/effect.yaml)使用 `runs/data/libero_100pct.json`，按完整轨迹切分。40 项任务共有 1,672 条训练示范、40 条留出示范。新环境缺少清单时用 `nomos prepare --benchmark libero --data-only` 生成。复用项目盘已有的文本特征、ResNet 权重和 LIBERO 仿真环境，位置见[存储与恢复](storage.md)。首次生成双视角缓存需要约 76 GiB。

```bash
bash scripts/train_semantic.sh
```

[启动器](../src/nomoswam/semantic/launch.py)默认选择 `effect`，持有训练和本地评测共用的设备锁。一个进程对应一张卡。训练中手动提交的仿真留在队列里。完成后只用最后一步滑动平均策略自动跑全量评测。

| 训练项 | 当前配置 |
|---|---|
| 起点与批量 | 每轮 254,443 个有效起点，按轨迹分给 8 卡。重复 21 个起点补齐 994 批，每卡 32，全局 256 |
| 更新次数 | 50 轮，共 49,700 步。随机种子 42 |
| 优化器 | AdamW，视觉主干学习率 0.00003，其余 0.0003，权重衰减 0.01，梯度范数裁剪到 1 |
| 调度 | 前 1,000 步线性预热，叠加余弦衰减，最终为初始学习率的 20% |
| 运行方式 | 图像分片以 uint8 常驻各卡，BF16 自动混合精度、CUDA Graph、合并梯度通信 |
| 导出 | 滑动平均衰减 0.99，前 100 步取累计平均。部署只导出策略，保留归一化参数、文本中心和策略配置 |

训练循环见 [effect_train.py](../src/nomoswam/semantic/effect_train.py)。每 50 步记录一次指标，每 1,000 步以及第 100 步和末步保存恢复状态。第 100、1,000、每 5,000 步及末步另存可部署断点。监控时在另一个已加载环境的终端查看

```bash
run=runs/experiments/libero-semantic-v4-effect-seed42
cat "$run/status.json" "$run/latest.json"
tail -n 3 "$run/metrics.jsonl"
```

- `semantic_active` 是候选低于下限的比例。`semantic_loss` 是所有候选的平均不足量。`reference_score` 和 `candidate_score` 是两组平均投影分数。逐候选应用下限后再求均值，不能用两组均值之差代替。
- 训练中断后重新运行同一命令。`resume.pt` 加载模型、优化器、滑动平均和步数，配置或清单哈希冲突时停止。评测失败后沿用 `full.json` 里的任务号，跳过已提交回合。
- 同名实验已完成时，启动器核对所选断点、任务号和结果状态后返回，不会占用 GPU 重训。要完整重训，给 `effect.yaml` 的 `name` 取一个新名字，保留原目录。下面默认读取配置所指的实验。

## 4. 正式闭环和网页

[评测协议](../configs/evaluation/protocol.yaml)规定 20 Hz 控制，每 10 步重新观察和规划，单卡最多 8 个并行环境。Spatial、Object、Goal 每局最多 400 步，Long 最多 700 步。正式全量视频每 5 个控制步采一帧并保留终止帧，控制轨迹逐步保存。另跑 [8 个场景的同初态放碗检查](../src/nomoswam/semantic/paired.py)。

服务未启动时运行 `bash scripts/serve_portal.sh`，默认监听本地 `127.0.0.1:8772`（远程可用 SSH 端口转发）。选择「新建评测」后依次选择本地断点、任务和试次数。「研究验证」页显示实际评测结果、训练纠正比例，并提供手动调整示例得分的滑块。单模型可查看实时视频与逐步动作。双模型在相同场景和指令下评测，比较时只统计双方均完成且开局匹配的回合。当前正式任务号是 `0214565cb6634e1c`。

## 5. 一次完整复核

以下命令复用现有产物，默认 CPU 运行。重开终端时先加载环境。

```bash
source scripts/storage_env.sh
source .venv/bin/activate
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
python scripts/report_benchmarks.py
python scripts/report_effect.py
(cd runs/reports/semantic-branches-v1 && sha256sum --check --quiet SHA256SUMS)
python scripts/branch_probe.py
python scripts/score_branches.py
python scripts/diagnose_alignment.py --reference-only
python scripts/audit_effect.py --batches 128
python scripts/check_effect_proxy.py
python scripts/check_effect_proxy.py --train
```

| 入口 | 检查项 | 输出 |
|---|---|---|
| [report_effect.py](../scripts/report_effect.py) | 清单、EMA 逐参数相等、正式 2,000 局和 48 局额外检查、恢复记录 | `results.json`、`tasks.csv` |
| [report_benchmarks.py](../scripts/report_benchmarks.py) | 两套正式数据清单、EMA、时序与任务统计 | [逐任务表](data/benchmark_tasks.csv)、[校验摘要](data/benchmarks.json) |
| [diagnose_alignment.py](../scripts/diagnose_alignment.py) | 固定 240 对分叉，比较动作距离、后果距离、方向分数的风险排序 | [逐对数据](data/libero_branches.csv)、[重采样结果](data/libero_branches.json) |
| [verify_semantic_eval.py](../scripts/verify_semantic_eval.py) | 由报告脚本调用，验证初态标识、任务、动作、状态、视频时间戳与仿真汇总 | 评测目录中的 `verification.json` |
| [branch_probe.py](../scripts/branch_probe.py) | 核对固定测试集的 40 × 6 个任务与试次、干预方式、种子和采集策略 | 使用已保存的 `semantic-branches-v1` |
| [score_branches.py](../scripts/score_branches.py) | 按干预类型统计两边成功时的接受、仅原动作成功时的拒绝、单方成功排序 | `branch-scores.json` 和带步数的副本 |
| [audit_effect.py](../scripts/audit_effect.py) | 最近训练参数中动作与带权语义项各自的梯度 | `gradient-<步数>-128.json` |
| [check_effect_proxy.py](../scripts/check_effect_proxy.py) | 冻结最终评分器，重评五个策略断点、反转夹爪和错位动作 | `proxy.json`、`proxy-train.json` |

固定测试集使用独立采集策略。旧采集权重已清理，原始观测、动作、来源和结果完整保留，可直接重打分。若需用当前策略重新采集，使用新名称分别运行 `python scripts/branch_probe.py --panel semantic-branches-new` 和 `python scripts/score_branches.py --panel semantic-branches-new`。采集会启动 8 卡仿真，输出单独保存。新旧数据的分叉起点和后续控制器不同，统计必须分开。

## 6. LIBERO 同预算消融

[实验设计](ablation.md)与[冻结配置](../configs/experiment/libero_ablation.yaml)固定 3 个训练种子、3 条损失设置和同一套官方初态。训练期间不使用评测回放。每项实验在同一次端到端优化中完成。

```bash
source scripts/storage_env.sh
source .venv/bin/activate
bash scripts/run_libero_ablation.sh
OMP_NUM_THREADS=4 python scripts/report_libero_ablation.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python scripts/diagnose_alignment.py
python scripts/reproduce_tables.py
```

[启动器](../src/nomoswam/semantic/launch.py)和各训练进程调用同一个[配置函数](../src/nomoswam/semantic/ablation.py)。`no_align` 保留候选生成与评分，损失权重为 0。`zero_margin` 仅将容差改为 0。模型元数据中的 seed 是训练种子，评测种子单独固定为 42。开始执行动作前，[评测进程](../src/nomoswam/evaluation/worker.py)核验首帧、状态、布局、指令、种子和相机分辨率。开局不匹配时在动作前按原条件重新复位，仍不匹配就报错。执行结果不参与选择开局。

[统计脚本](../scripts/report_libero_ablation.py)会核对训练配置、导出、初态和所有回合，额外记录放碗三指令是否共用开局。加 `--partial` 只检查已经完成的模型，结果写到项目盘，不发布最终统计。所有九组都核验通过后，正式报告输出到 `docs/data/`。任务内按开局配对，套件内按整项任务重采样，另报告重采样训练种子的敏感性。

[分叉诊断](../scripts/diagnose_alignment.py)用三份完整策略的评分器给同一批历史动作重打分。加 `--reference-only` 只输出种子 42 的原始结果。[表格复算脚本](../scripts/reproduce_tables.py)只用 Python、NumPy 和 `docs/data/` 下的表格，独立计算正式成绩、逐局配对差和两类区间。

## 7. 回归检查

```bash
source scripts/storage_env.sh
source .venv/bin/activate
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
npm --prefix web run build
```

[消融测试](../tests/test_libero_ablation.py)覆盖配置差异、禁止漏局、初态错配、种子配对与梯度。额外检查见 [因果不变量](../tests/test_c2.py)、[语义损失](../tests/test_effect.py)、[RoboTwin 时序](../tests/test_rt_wam.py)、[仿真协议](../tests/test_evaluation_protocol.py)和[网页队列](../tests/test_service.py)。

## 8. NomosWAM 提议—验证—蒸馏实验入口

在完成基础环境准备后，可直接运行以下命令复现全部 NomosWAM 因果验证与跨具身实验（详见[诊断与验证研究](c2_study.md)）：

```bash
source scripts/storage_env.sh
source .venv/bin/activate

# 1. LIBERO-10% 无动作视频（干净 & 50% 未清洗，3 种子 × 1,000 局 = 18,000 局）
python -u scripts/run_c2_study.py --steps 12000 --eval-trials 25
python scripts/report_c2_study.py

# 2. LIBERO-10% 动作损坏解耦消融（独立验证控制仿射世界模型 E_phi）
python -u scripts/run_libero_action_ablation.py

# 3. LIBERO-100% 无奖励自主改进（2,000 官方局）
python -u scripts/run_libero_100pct_nomoswam.py

# 4. RoboTwin 2.0 6.02B 双臂因果验证（12 难任务 × 200 局 = 2,400 局）
python -u scripts/run_robotwin_nomoswam.py
```
