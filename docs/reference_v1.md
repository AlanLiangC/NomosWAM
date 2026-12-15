# NomosWAM 第一版实现参考 ｜ B0–B2 与 M1–M6

这里保留第一版已实现的公式、数据划分、命令、Web 接口和初期验收记录。新实验设计见[代码计划](code_plan.md)，背景见[研究动机](motivation.md)。B2 是监督对照，M6 是旧的冻结视频打分方案。E1–E3 尚未注册。首次安装见 [README](../README.md)。

下方训练命令供复现实验使用，需在独立运行目录中准备清单。同名作业只能用原配置恢复。开发集结果见[首日记录](training_2026-12-14.md)和[第 28 轮分析](analysis_2026-12-15.md)。本机三个冒烟实验只保留可评测的策略和日志，已清理其优化器恢复状态。

## 1. 第一版如何把视频分数传给策略

对当前状态 $s=(I_0,q_0)$、意图 $c$，让 $G_c(v)$ 表示整段行为结果是否满足任务，包括必要的过程要求。理想的可行解集合是

$$
\mathcal A_{\rm valid}(s,c)=
\{a:\Pr[G_c(v)=1\mid s,\operatorname{do}(a)]\geq 1-\delta\}.
$$

这里 $a$ 在理想定义里指完整行动方案。集合可以为空或分成几块，无需假设光滑。专家示范给出可行解的样本，无法穷举这个集合。模型输出多个动作与能判断多个动作都有效，是两个需要分别检验的能力。可参考[远端监督学习](https://people.eecs.berkeley.edu/~jordan/papers/distal.pdf)、[目标等价流形](https://pubmed.ncbi.nlm.nih.gov/16501988/)和[控制的概率推断视角](https://arxiv.org/abs/1805.00909)。

工程上只预演 32 步。窗口内的合理进展不等于整回合成功。策略 $\pi_\theta$ 从当前观测、本体和指令出发，从高斯噪声采样动作。世界模型 $F_\phi$ 在空指令下预测这些动作带来的未来 $z$。冻结的 Wan 视频先验给出代理分数 $S_\psi$。保留动作流匹配损失 $L_{\rm FM}$ 以学习执行能力。

$$
\min_\theta L_{\rm FM}+\lambda\,\mathbb E[\ell_c(S_\psi(F_\phi(I_0,a),I_0,c))],
\qquad
\nabla_\theta\ell_c=J_{\pi_\theta}^{\mathsf T}J_{F_\phi}^{\mathsf T}\nabla_z\ell_c.
$$

后式是固定采样噪声的理想链式法则。实现仅保留动作 10 步和视频 4 步积分各自最后 2 步的图，属于有偏近似。实际执行时移除预演和打分，通过 FastWAM 首帧 K/V 缓存采样动作，部署合并策略 LoRA。

### 1.1 M6 怎样判断“已经足够好”

使用 FastWAM 的真实时间方向。$x_\tau=(1-\tau)z+\tau\epsilon$，$u^*=\epsilon-z$，网络读入 $1000\tau$，$\tau\sim U[0.2,0.8]$。固定首帧、带噪未来、时间和噪声，仅改变文本条件。令 $u_c,u_\varnothing$ 为 Wan 的两次速度预测。

$$
S_\psi=\mathbb E_{\tau,\epsilon}
[\operatorname{MSE}(u_\varnothing,u^*)-\operatorname{MSE}(u_c,u^*)],
\qquad \ell_c(S)=\max(0,m_c-S).
$$

- 分数越高，提供这句指令带来的误差改善越大。受 [Diffusion Classifier](https://arxiv.org/abs/2303.16203)、[TADPoLe](https://arxiv.org/abs/2407.01903)、[VIPER](https://arxiv.org/abs/2305.14343) 启发，这只是可测的语义代理。模型可能偏好常见外观或动作幅度，分数没有概率单位。
- 每窗口用一次随机抽样估计分数，再应用折线损失。实际优化的是单次抽样损失的期望。诊断用共享的固定噪声做配对。M6 达到阈值后语义项为零，动作监督继续。`M6_no_margin` 用 $-S$ 检查持续增大分数的影响。
- `training/semantic.py` 只从打乱后的标注训练轨迹按任务确定性抽 16 个窗口，尽量覆盖不同轨迹，轨迹不足则分散起点。以任务内第 25 百分位固定 $m_c$，同一任务的指令改写共享阈值。校准在阶段二开始时运行，保存来源、轨迹、起点、噪声种子、得分和阈值到 `margins.json`。恢复核对清单、协议、校准样本与阈值摘要。验证、测试、无标注未来均不参与。
- 冻结先验参数，保留输入导数，包括 $u^*$ 对候选未来的导数。反传重算期间关闭所有策略 LoRA。通过冻结桥计算动作梯度 $g_a$，再用 $\langle a,\operatorname{sg}(g_a)\rangle$ 向策略反传。只在存在未达标样本的卡上估算梯度比例，跨卡求平均。首个有效批校准到动作监督输出梯度范数的 10%，100 个优化步线性预热。两个梯度处在不同变量空间，此比例只是尺度启发式。
- `semantic_score`、`semantic_loss`、`semantic_active` 记录原始分数、损失和仍在纠正的比例。全部达标时允许零语义梯度。仍需纠正却无梯度、分数或损失非有限时停止。监控长时间全开或全关、静止和离群动作，检查阈值失配与模型漏洞。

### 1.2 保留原始假设与对照

M1 采用 FM-SDS。令 $u_P=u_\varnothing+3(u_c-u_\varnothing)$，由 $\hat\epsilon=x_\tau+(1-\tau)u_P$ 得

$$
g_{\rm M1}=\operatorname{sg}\!\left[\frac{1-\tau}{\tau}(\hat\epsilon-\epsilon)\right].
$$

M2 复现原双差分，文本和动作条件共用同一噪声、时间和未来，空动作使用注意力掩码。

$$
g_{\rm M2}=\operatorname{sg}[(u_P(c)-u_P(\varnothing))-(u_F(a)-u_F(\varnothing))].
$$

当前 M1 的单样本梯度及 M2 的动作差分都没有估计学生的完整边缘分数，不能宣称已实现完整分布匹配或多样性保证。后续若引入学生分数估计，可对照 [DMD](https://arxiv.org/abs/2311.18828) 和 [Flow Matching 蒸馏](https://arxiv.org/abs/2509.25127)。M3 单独检验原单向 MoT 注入，M4_soup 检验 0.5 权重插值。带噪专家动作上的单步还原 $\hat a_0=a_t-tu_\theta$ 只适合有标签诊断。正式预演动作从纯噪声生成。

## 2. 工程与数据

| 模块 | 负责内容 | 可检查产物 |
|---|---|---|
| `configs/data/benchmarks.yaml`、`data/manifest.py` | 核对版本、任务、相机及标注预算，固定清单 | `runs/data/{benchmark}_{10,20,100}pct.json` |
| `data/samples.py` | 按 PTS 解码 AV1，投影当前状态，按训练统计归一化，按需缓存 | 当前帧或 9 帧视频、文本、状态与可选动作 |
| `models/prepare.py` | 校验本地 Wan 来源，调用上游 ActionDiT 插值脚本，生成空提示缓存 | `.runtime/ActionDiT.pt`、`.runtime/text` |
| `models/bridge.py`、`models/nomos.py`、`objectives/flow.py` | 先验切换、动作注入、FM 和截断梯度、仅动作部署 | 策略权重、桥接梯度、静止率、异常值比例 |
| `training/worker.py`、`training/validate.py`、`training/semantic.py` | 混合精度、ZeRO-2、固定留出集、离线门槛与训练集阈值 | `metrics.jsonl`、`validation`、`resume`、`checkpoints` |
| `training/supervisor.py`、`orchestration` | 训练段、GPU 排程、断点恢复、开发集选点、最终测试及报告 | `queue.db`、`progress.json`、`dev.json`、`selection.json`、`full.json` |
| `evaluation/client.py`、`simulator.py`、`worker.py` | 隔离仿真依赖，真实闭环重规划，匹配 A/B 场景 | 视频、逐步动作和状态、成功标志、延迟 |
| `evaluation/probe.py`、`intervene.py`、`metrics.py` | 干预实验、任务级重采样、配对汇总 | `runs/probes`、`runs/evaluations/<job>/summary.json` |
| `server/app.py`、`web/src` | FastAPI、SSE、MJPEG、React、TypeScript | 本机网页、JSON 报告与 MP4 回放 |

Python 模块路径相对 `src/nomoswam`。原始 FastWAM 和原始数据目录保持只读。训练日志与独立进程的标准输出可分别审计。Web 没有任意命令或用户上传模型的接口。

### 2.1 数据合同与重现

```bash
nomos prepare --benchmark all
nomos doctor --deep
```

用种子 42 在每个任务内固定打乱轨迹，先按任务向下取整，再按小数余数分配到全局四舍五入预算。验证固定在每个任务的序列前部，LIBERO 取 1 条，RoboTwin 取 5 条。验证在三档预算中完全相同。表中“标注”包括验证。每轮优化步数按每条标注训练轨迹 `length − 32` 个滑动窗口、有效批量 64 向上取整。轮尾不足时重复该轮确定顺序的开头。

| 实验 | 总轨迹 | 标注 | 标注训练 | 验证 | 仅当前观测 | 每轮步数 | 阶段一上限 | 按原计划的阶段二步数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `libero_10pct` | 1,712 | 171 | 131 | 40 | 1,541 | 266 | 2,128 | 532 |
| `libero_20pct` | 1,712 | 342 | 302 | 40 | 1,370 | 624 | 4,992 | 1,248 |
| `libero_100pct` | 1,712 | 1,712 | 1,672 | 40 | 0 | 3,401 | 27,208 | 6,802 |
| `robotwin_10pct` | 27,500 | 2,750 | 2,500 | 250 | 24,750 | 7,328 | 29,312 | 7,328 |
| `robotwin_20pct` | 27,500 | 5,500 | 5,250 | 250 | 22,000 | 15,467 | 61,868 | 15,467 |
| `robotwin_100pct` | 27,500 | 27,500 | 27,250 | 250 | 0 | 80,444 | 321,776 | 80,444 |

- LIBERO 的任务键是 `suite/LeRobot task_index`。仿真通过文字精确匹配场景，避免数据与模拟器的排序差异。Long 对应 `libero_10`。两个 224×224 视角水平拼成 224×448，动作 7 维，本体 8 维，按标注训练集 min/max 归一化。
- RoboTwin 的 50 个任务键来自随仓库提供的指令模板。仅对本次发布，按排序后每任务 550 条映射，并逐轨迹匹配 seen 模板。若长度、版本或模板不匹配，停止准备。取每条轨迹提供的第一条文本描述。头部相机 256×320，两个腕部视角各 128×160 拼在下方，结果 384×320。关节动作与本体均 14 维，按标注训练集均值和标准差处理。
- 标注样本取 `a[t:t+32]`、`q[t]`、`I[t+4k]`，$k=0,\ldots,8$。无标注样本只有 `I[t]`、`q[t]` 和指令，Parquet 只投影 `observation.state`。无标注轨迹不参与动作和状态统计。启用反馈的批次才额外采样当前观测。10% 与 20% 从余下轨迹取样。100% 从标注训练轨迹独立采当前窗口，仍按单帧路径读取。训练种子、阶段、轮次和窗口索引决定配对。
- 清单保存统计量、数据版本、划分与 SHA-256。恢复时校验摘要。`--cache` 在 VAE 编码后写入 `.runtime/latent-v1`，1 帧与 9 帧独立键，允许同批命中与未命中。更换原始数据、VAE 或预处理实现时使用新的 `NOMOS_RUNTIME` 和 `NOMOS_RUNS`。已有数据带文本缓存，新增仿真指令用本地 UMT5 编码。缓存只接受与当前模型一致的维度。

视频基座为项目空间 `../../pure_checkpoints/Wan-AI/Wan2.2-TI2V-5B`，原始数据版本 `version-20260810`，FastWAM 固定在 `7faa71108368fbb3b6885649f112af607427a2d4`。先验关闭策略 LoRA。动作与视频联合预热时使用 rank 16 的 Q、K、V、O LoRA。9 帧经 VAE 得到 1 个当前和 2 个未来时刻，干净动作投影按 16 步一组注入未来视频，首帧不读取动作。文本丢弃 25%，动作丢弃 10%。策略不读未来视频或干净专家动作。避免使用训练语料未经审计的下游微调权重。

## 3. 实验矩阵与训练顺序

| 变体 | 阶段一 | 阶段二 | 解释 |
|---|---|---|---|
| B0 | 视频主干全量和动作联合 FM | 继续联合 FM | 全参监督参考，显存和存储压力最大 |
| B1 | 视频 LoRA 和动作联合 FM | 继续联合 FM | 参数量对照 |
| B2 | 动作交叉注意力桥接和动作 FM | 冻结视频、投影、本体编码器，只训练动作 FM | 同阶段、同标注量主对照 |
| M1 | 同 B2 | 标注动作 FM 加 FM-SDS | 早期方案，通用冻结先验 |
| M2 | 同 B2 | 原始双 CFG 差分 | 单独检验原公式 |
| M3 | 单向 MoT，单独编码干净动作 | FM-SDS，桥内复制并冻结阶段一动作专家 | 单独检验原注入 |
| M4 | 另训文本条件域 LoRA | 域适配先验 | 检验通用模型域偏差 |
| M4_soup | 同 B2 | 基座加 0.5 倍策略 LoRA 作先验 | 权重插值消融 |
| M5 / M5_empty | 同 B2 | 错任务 / 空指令 | 检验语义贡献 |
| M6 | 同 B2 | 动作 FM 加带阈值的语义损失 | 旧版候选，冻结打分未通过诊断 |
| M6_no_margin | 同 B2 | 动作 FM 加负语义分数 | 检验阈值的作用 |

**先排查环境和算力。** 从正式运行中独立出来的检查不会绕过训练门槛。下方八卡冒烟命令用种子 17，与本工作区已有的双卡种子 42 记录分开。脚本将 M6 阈值临时设高以保证梯度生效，输出的损失不可用于比较方法。

```bash
OMP_NUM_THREADS=4 python -m torch.distributed.run --standalone --nproc-per-node 8 \
  scripts/check_gradients.py --benchmark robotwin --variant M6 --percent 100 --zero
nomos train --experiment libero_100pct --variant M6 --seed 17 --batch 8 --workers 0 --smoke
```

**旧版命令示例。** 以下为第一版的复现矩阵。冻结打分器在固定样本上的结果不会随 B2 训练改善，不建议直接重跑整组 M6。以下命令会占用多卡，满足选点条件后会发起完整评测。

```bash
for exp in libero_100pct robotwin_100pct; do
  for seed in 42 17 73; do
    for method in B2 M6; do
      nomos train --experiment "$exp" --variant "$method" --seed "$seed"
    done
  done
done
# 频率消融的作业名分别带 -every1 和 -every4
nomos train --experiment libero_100pct --variant M6 --feedback-every 1
nomos train --experiment libero_100pct --variant M6 --feedback-every 4
# 数据效率对照，同一预算内双方必须使用相同调度
nomos train --experiment libero_10pct --variant B2 --schedule early
nomos train --experiment libero_10pct --variant M6 --schedule early
```

低标注实验将 `libero` 替换为 `robotwin`、`10pct` 替换为 `20pct` 即可扩展。原 `nomos train --experiment libero_10pct --variant M1` 等命令仍可用。不同于默认值的调度与反馈周期追加到作业名。使用已改动协议恢复旧训练会被拒绝。已有推理断点、仿真和历史报告仍可读取。不同协议的训练请使用新的运行目录。

### 3.1 每轮如何闭环

1. **基本训练。** 默认 8 卡、BF16、ZeRO-2、每卡微批 1、累积 8 次、有效批量 64。修改微批需保持 `batch % (gpus × micro) = 0`。阶段一的动作与视频流匹配联合优化，阶段二 B2 和 M 系列只更新动作专家。AdamW，阶段峰值学习率分别为 $10^{-4}$ 和 $10^{-5}$，权重衰减 0.01，裁剪 1，预热 5% 限在 1–500 步，然后余弦衰减。每 10 步记录吞吐、显存与损失。
2. **检查窗口。** 100% 默认 `--schedule early`，每四分之一轮固定一次开发集仿真。10% 和 20% 默认 `legacy`，每轮一次。阶段一第 10、100 步加做全量离线验证。每 200 步抽至多 8 个固定窗口离线检查。早期调度的阶段一每个四分之一轮末和两种调度的阶段末都覆盖全部验证轨迹中间窗口。每 1,000 步或开发集窗口保存断点。第 100 步额外导出便携策略，默认不保存优化器，标记为 `policy_only`，不能从它恢复训练。
3. **动作和文本门槛。** 固定首帧、未来、时间、噪声。空文本下真实动作与跨任务替换、打乱、倒序、保持对比。先验比较正确和错配指令，另记空文本误差。两项任务宏平均胜率均须至少 60%，且按任务 bootstrap 的 95% 下界均超过 50%。不满足时检查时间对齐、动作遮蔽和语言捷径。
4. **真实后果门槛。** M6 两个变体以及 early 下的配对 B2 在上述条件通过后，对开发集成功回合回放同初态、同指令和相同动作前缀。最后 32 步改为保持，只有保持确实未成功才形成负例。保存 `semantic.mp4` 和两段得分。初态不匹配报错，前缀复现不一致或不足 32 步不计入。按任务检验成功得分高于对照的胜率，沿用 60% 和区间下界规则。无可用对照或仅一个任务时不放行。这个检查只能排除部分捷径，另用近似动作与多解检查。
5. **何时切换。** early 在首次通过相应门槛时切换，`switch.json` 固定实际切换步，剩余步数转入阶段二，保持全程总步数和全局窗口顺序。legacy 按表中两段长度。阶段一上限为 LIBERO 8 轮、RoboTwin 4 轮。若 M 系列到上限仍未通过，写 `gate_failed` 并停止。B2 可以完成纯监督训练，B0/B1 始终联合训练。M6 默认从阶段二第一步起每 8 步反馈一次，可用 1、4、8。其他 M 系列默认为每步。非反馈步骤只跑动作监督。
6. **恢复与调度。** 训练段结束后释放全部 GPU，仿真在同一文件锁下排队。人工评测请求在断点或开发集窗口运行。恢复用原训练命令，复用已完成任务，失败的开发集先重试。恢复状态保留最近一份，便携策略和元数据保留全部。现有 LoRA 便携策略约 2 GB，八卡恢复状态约 35 GiB，大规模实验须预算磁盘。
7. **选点。** 阶段二按开发集宏成功率最高、同分最早选点，冻结 `selection.json` 后只为入选断点发起独立完整评测。`--smoke` 只走一次阶段一更新和保存，不参加选点和报告。

### 3.2 快速试跑与恢复

```bash
nomos train --experiment robotwin_100pct --variant M6 --seed 42 --gpus 8 --batch 64 --micro 8 --workers 2 --cache --until-step 100
# 需要继续该实验时，移除 --until-step 即可
```

- `--until-step` 指全局优化步数。到达指定步会做完整离线检查，保存含优化器和随机状态的恢复断点，进入 `paused`。总步数、预热、余弦调度、开发集时点和门槛保持原样。若恰逢开发集时点，先完成该次仿真。普通的第 100 步只导出策略，指定 `--until-step 100` 则写完整断点。
- 当前 8 张约 48 GiB 的 4090 在阶段一使用每卡 8 个窗口，无梯度累积。缓存只加速已编码的窗口，迁移机器时可从同一版本数据重建。比较时需披露首次运行缓存状态。
- 单机运行时可把 `NOMOS_RESUME_CACHE` 设置为现有的本地高速目录。恢复时，主进程在初始化模型的同时把断点临时复制一份，所有进程读取完毕后清理。需要额外约 35 GiB 可用空间。未配置、多机或复制失败时从原目录恢复。保存位置不变。
- DeepSpeed 0.18.5 会在每个参数的反传钩子中重新统计参与梯度计算的参数。训练工作进程只在一次非重入反传内，按计算图任务与参数列表身份复用原函数的结果，结束即恢复。设置 `NOMOS_ZERO_CACHE=0` 可禁用。若更换为重入式激活检查点，请禁用该优化。
- `scripts/check_domain_prior.py` 在 CPU 上单独训练 M4 的文本条件 LoRA。取种子 42 训练顺序中每任务最早的 2 个训练窗口，合计 80 个，训练 20 步。比较相同留出录像、相同噪声下原指令与另一任务指令的去噪误差。在训练后加 `--repeat` 复用权重，每任务取 8 组时间和噪声，先平均误差差值再判胜负。两个版本的原始分数在 `runs/diagnostics/libero-domain-42`。这里的时间采样服从 M6 的均匀分布，和正式离线检查的训练调度器不同，不替代训练门槛。
- 加 `--ranking` 可独立训练带指令排序损失的对照，输出到 `runs/diagnostics/libero-ranking-42`。对没有被随机丢弃文本的训练样本，用同批下一条不同任务的指令算错配误差。记错配误差减正确误差为 $d$，在流匹配损失上加 $0.01\,\mathrm{softplus}(-d/0.01)$ 的均值。使用同一基座、运行环境和数据时，可在 `--ranking --repeat` 后加 `--reuse-base`，逐项核对首抽的基座误差差值后复用上一次 `--repeat` 的另外七次基座计算。该对照和 M4 的额外 CPU 训练均不参与策略更新。
- `python scripts/check_bowl_prior.py <开发集作业ID>` 对 LIBERO Goal 的两条留出示范和该次 Spatial 成功放碗的录像做事后检查。用八组共享噪声比较“放到盘子上”和“放到炉子上”，落盘到 `runs/diagnostics/bowl-<开发集作业ID>.json`。依赖完整的单模型开发集和至少一条不少于 32 步的放碗成功录像。

### 3.3 怎么衡量加速

```bash
nomos compare --metric efficiency --experiment libero_100pct --baseline B2 --candidate M6 --seeds 17 42 73 --output runs/libero-cost.json
nomos compare --metric efficiency --experiment robotwin_100pct --baseline B2 --candidate M6 --seeds 17 42 73 --output runs/robotwin-cost.json
nomos compare --metric success --experiment libero_100pct --baseline B2 --candidate M6 --seeds 17 42 73
nomos compare --metric success --experiment robotwin_100pct --baseline B2 --candidate M6 --seeds 17 42 73
```

- 每个开发集断点记入 `efficiency.json`。`gpu_hours` 来自 `compute.tsv`，含训练进程启动、模型加载、阶段一、校准、前向、反传、离线验证和保存。`train_hours` 是训练段墙钟时间，不含排队。`total_gpu_hours` 再加自动开发集仿真，完整测试单列。训练与评测分别保存用时，包含正常退出的失败重试。若主进程被强行终止，未写入的时间无法恢复，需将该运行标为成本不完整。固定硬件、卡数、缓存和并发条件。共享主机上其他进程会扰动耗时。
- `windows` 按全局优化步乘批量计，包括补齐的重复窗口。另记预演窗口、校准窗口和动作、视频、先验的样本级前向调用数。调用数按实际调度计算，不包含激活重算、验证调用及失败重试。开销结论依据实测 GPU 小时。
- 各基准和种子独立计算。对 30%、50%、70% 三档成功率，取连续两次开发集达到门槛的第二个断点成本 $C(r)$。加速比为 $C_{B2}(r)/C_{M6}(r)$。任一方未达标则该档为空。全种子齐备才汇总中位数。共同成本区间内使用上一个已测断点的成功率，报告区间终点成功率和面积除以区间宽度，不向外延伸。
- 网页允许查看部分曲线。正式效率报告要求训练完成、进入第二阶段、开发集检查点完整，且每个点的仿真记录能复算其成功率。按套件、任务、回合、场景种子、初态摘要和指令匹配。冒烟、门槛失败和不同训练配置不能混算。逐种子的 `candidate_feedback_windows_at_target` 记录达标时累计预演窗口数。若为 0，达标发生在反馈介入前，不能归功于语义纠正。
- 开发集曲线用于比较训练过程。结论还需核对完整评测的逐种子配对差与区间、P95、静止率、异常值及同初态成功多样性。优先报告两基准 50% 档，其他两档展示趋势。速度比超过 1 才算在该档省算力。若只有少标注增益，单列数据效率。旧报告 `meets_targets` 仍表示绝对成功率提高至少 3 个百分点、配对区间下界大于零、P95 比值不超过 1.05 的次要指标。

## 4. 反事实检查与闭环评测

```bash
nomos doctor
python scripts/check_sim.py libero --all
python scripts/check_sim.py robotwin --suite demo_clean
python scripts/check_sim.py robotwin --suite demo_randomized
# 替换为 doctor 列出的断点。当前工作区保留了下列两个 LIBERO 冒烟断点
nomos validate --checkpoint smoke-libero-M1-s1-0000002
nomos probe --checkpoint smoke-libero-M1-s1-0000002 --suite libero_spatial --task libero_spatial/0
nomos eval --checkpoint smoke-libero-M1-s1-0000001 smoke-libero-M1-s1-0000002 \
  --preset custom --suite libero_spatial --task libero_spatial/0 --trials 1 --seed 42
nomos eval --checkpoint robotwin_10pct-M1-seed42-smoke-s1-0000001 \
  --suite demo_clean --task adjust_bottle --trials 1 --instruction unseen
```

`validate` 可以在训练结束后按原清单重算完整离线验证，写到断点目录的 `diagnostic.json`。它不会修改训练进度、原始门槛或选点记录。

```bash
# 用实际登记的断点替换示例，早期断点只验证接口
CKPT=libero_100pct-M6-seed42-smoke-s1-0000001
nomos probe --mode semantic --checkpoint "$CKPT" --suite libero_goal --task libero_goal/3
nomos probe --mode gradient --checkpoint "$CKPT" --suite libero_goal --task libero_goal/3 --prefix 0
nomos probe --mode equivalence --checkpoint "$CKPT" --suite libero_goal --task libero_goal/3
nomos probe --mode semantic --checkpoint robotwin_10pct-M1-seed42-smoke-s1-0000001 --suite demo_clean --task place_a2b_left
```

`probe` 在独立开发场景中持有 GPU 锁运行。结果写入 `runs/probes`，保存原始动作、录像、指令、接受种子、初态摘要及 `probe.json`。配对只改变指定因素。默认种子 42，可换种子检查稳健性。

| 模式 | 固定什么、改变什么 | 看什么 |
|---|---|---|
| `response`（默认） | 同一场景执行负向、保持、正向 32 步。LIBERO 改末端 x 增量，RoboTwin 改第一维关节目标 | 左侧真实仿真、右侧世界模型。三乘三潜空间 MSE 与响应余弦仅供诊断 |
| `semantic` | 固定真实录像，在相同噪声下换指令。LIBERO Goal 的 3、4 互换盘子与炉子，RoboTwin 的 `place_a2b_left/right` 互换左右关系并保留手臂，其余任务用异任务文本 | 成功窗口的原指令得分是否更高。未完成窗口不预设哪句应该胜出 |
| `gradient` | 归一化原动作及沿未截断语义分数梯度正负方向、均方根幅度 0.02 的扰动，世界模型反传仍截断。`--prefix` 指定开始前真实执行的策略步数 | 优先看成功，平局时上面四项任务用目标平面距离，左右目标取 ±0.13 米。差距小于 0.1 毫米或无几何量时不判。短窗口无进展不推断长任务失败 |
| `equivalence` | 同一初态与指令，只改变策略噪声，完整闭环执行八次 | 报告成功数、成功率、不同成功路径的距离、末 32 步成功与失败排序、满足对应任务训练阈值的成功轨迹比例。无阈值、缺少配对或不足两条成功轨迹时对应项留空 |

逐断点在任务内平均，再按任务重采样给出置信区间。成功路径差异可以来自冗余抖动，需要结合录像审查。只凭一种成功路径，无法证明学到了多解。若八次采样中出现可评分成功轨迹，用第一条作参考，回放时依次将末尾 1、4、8、16、32 步改为保持，记录第一个在原时限内实际未成功的对照。它单独计算排序胜率，不计入八次采样成功率。

| 协议 | LIBERO 四套 | RoboTwin |
|---|---|---|
| `custom` | 指定套件、任务、官方初态数 1–50 | 指定 clean / randomized、任务、回合数 1–100 和 seen / unseen |
| `dev` | 40 个任务各 1 个独立程序化重置 | 50 个任务 × 两种场景，各 1 个独立种子区间 |
| `full` | 每任务 50 个官方初态，每模型 2,000 回合 | 50 × 2 × 100，每模型 10,000 回合，默认 unseen |

- LIBERO 的观察旋转与夹爪符号按上游处理，先静置 30 步，前三套最多 400 步，Long 700 步。RoboTwin 使用双臂 ALOHA 的绝对关节目标和任务配置中的步数上限，以环境的成功信号为准。
- RoboTwin 各回合从 `(seed + 1) × 100000 + trial × 100` 开始预留 100 个候选种子，dev 在原 seed 上加 10,000。用专家解可行性筛选后固定接受种子和完整指令。仅在专家演示阶段，若找不到抓取位姿而触发缺少目标位姿的特定断言，记录该种子并继续筛选。候选耗尽、资产错误或其他断言使作业报错。策略执行阶段不换场景。该分段协议便于并行和配对，不能直接混合使用不同种子扫描方式的排行榜数字。seen 单独提交，不与 unseen 合并。
- 仿真进程载入完整策略和 UMT5 权重时，通过 Transformers 的 `no_init_weights` 跳过会被覆盖的随机初始化。使用本仓库固定的 Wan 结构和权重。更换结构后可设置 `NOMOS_FAST_EVAL_LOAD=0` 关闭该优化并重新核对参数。训练流程保持原初始化。
- 按场景在 GPU 间分片，A/B 同卡顺序运行。核对接受种子、字面指令与初态摘要。中断恢复跳过已入库回合。配对差为每回合 B 成功指示减 A，任务内平均，再按任务宏平均。RoboTwin 两种场景按同一任务聚类重采样。bootstrap 5,000 次、种子 2026。只有一个任务时不给区间，未完成回合不记失败。正式跨种子比较还要求完整协议一致。
- P50、P95 单位毫秒，计时从组装推理输入到动作还原，包含采样和传回 CPU，排除仿真、相机拼图、首次文本编码、视频写盘和模型加载。平滑性用执行动作二阶差分绝对值，按回合平均。成功轨迹差异用相对初态的 16 点本体状态路径，按训练标准差缩放，取同任务同场景两两均方距离的平方根。少于两条成功路径给空值。

```bash
nomos report --experiment libero_10pct --output runs/libero-10.json
nomos report --job b8ab677509854e51
# 正式配对实验全部完成后，复用已选断点的完整测试记录
nomos compare --experiment libero_10pct --baseline B2 --candidate M1 --seeds 17 42 73 --output runs/low-label-libero.json
nomos compare --experiment robotwin_10pct --baseline B2 --candidate M1 --seeds 17 42 73 --output runs/low-label-robotwin.json
```

## 5. Web 工作流与故障恢复

`nomos serve --port 8772` 提供 [研究工作台](http://127.0.0.1:8772) 和 [API 文档](http://127.0.0.1:8772/api/docs)。创建页示范首帧来自有标注训练轨迹，已标明来源。评测只使用模拟器返回帧。首次加载权重、编译和专家筛种子时会有等待时间。正式报告需要作业状态为已完成。

| 入口 | 行为 |
|---|---|
| `GET /api/experiments/{name}/efficiency` | 开发集断点成本与三档达标值 |
| `GET /api/probes`、`/api/probes/{id}`、`/api/probes/{id}/clips/{index}` | 只读汇总、单项报告、支持 Range 的录像 |
| `GET /api/catalog`、`/api/models` | 任务、环境缺件、本地已登记断点 |
| `POST /api/evaluations` | 按检查点 ID 和白名单字段创建作业，返回作业 ID |
| `GET /api/events`、`/api/state` | SSE 推送作业、训练和当前回合状态，刷新页面可恢复 |
| `GET /api/live/{job}/{arm}?rank=0` | 运行中指定 GPU 工作者的 MJPEG |
| `POST /api/evaluations/{job}/cancel` 或 `retry` | 请求 JSON 空对象，取消或从已完成回合续跑 |
| `GET /api/evaluations/{job}/episodes` | 可按 success 过滤及按 offset / limit 分页 |
| `GET /api/episodes/{id}/stream`、`/trace` | 支持 HTTP Range 的 MP4 和动作、状态、延迟序列 |
| `GET /api/comparisons/{job}`、`/api/experiments/{id}/metrics` | 模型对照和训练曲线 |

在「研究验证」切换预训练效率、世界模型和语义等价性。效率页支持训练 GPU 小时、含开发集的 GPU 小时、优化步数和示范窗口数。选择相同清单、协议与种子的模型叠加曲线。「训练监控」单列离线验证和真实仿真验证，有反馈时显示各次语义得分、损失和需要纠正的比例。运行上述诊断命令后在「研究验证」点刷新，切换不同动作，拖动录像查看同步动作曲线及任务得分。[真实诊断页面](research.png)。

`--queue-only` 只登记评测，需已有网页服务或训练调度器处理。通常直接使用 `nomos eval`，CLI 会在可用窗口接管队列。服务退出后再次启动，在持有 GPU 锁时恢复遗留 running 作业。错误详情见 `runs/evaluations/<job>/worker-*.log`。生产级多节点排程、外网多人访问与认证不在这个个人研究工作台的范围内。

## 6. 2026 年 12 月 14 日的验收记录

### 八卡首轮训练

见[2026-12-14 实测](training_2026-12-14.md)。LIBERO B2 在第 851 步跑完四套开发集，成功 6/40。RoboTwin M6 在第 100 步完成 50 个任务的 250 个留出窗口检查。两套数据的冻结指令打分器均低于预设门槛。

### 训练前的双卡检查

| 项目 | 实测结果 | 本地日志文件（位于 `.runtime/logs`） |
|---|---|---|
| 100% 数据 | 两个新增清单摘要前缀 `014bf564` 和 `438673e9`。三档训练嵌套，29,212 条全部文件及所需文本通过审计 | `prepare-100.log`、`doctor-100.json` |
| LIBERO M6 | 双卡 ZeRO-2、全标注清单，有效批量 2，阶段一更新一次并保存。独立单卡反传检查的阶段二峰值 18.06 GB | `smoke-m6.log`、`grad-m6.log` |
| RoboTwin M6 | 全标注清单，双卡 ZeRO-2 零学习率第二阶段检查，梯度范数约 11.91，峰值 23.80 GB。两套梯度检查都强制激活语义项 | `rt-m6-zero.log` |
| LIBERO 真实仿真 | M6 一步和 M1 两步断点使用相同 Goal 3 初态。每个断点分别执行原动作、顺向和反向动作各 32 步，均未成功。六段结束时碗与盘子中心的平面距离均约 0.14185 米，方向不可判 | `gradient-m6-probe.log`、`gradient-probe.log` |
| RoboTwin 真实仿真 | Clean 的 `place_a2b_left` 使用早期 M1 断点。未完成窗口的原指令与反向指令得分约 0.00250、0.00622，不计入成功片段指令胜率 | `rt-m6-probe.log` |
| 自动化 | 44 项测试通过。含小尺寸 FastWAM 有限差分、阈值与校验、提前切换、真实后果门槛逻辑、完整曲线与重试成本。可控模拟器验证八次采样与第九段对照独立计数。Ruff、TypeScript、Vite 通过 | `test-research.log`、`build-research.log` |
| 网页 | Chromium 读取真实录像并切换动作，390 像素宽度无横向溢出。曲线四种横轴用浏览器内测试数据检查，未向正式实验写入样本 | `research-browser.log` |

双卡检查用于限制在共享机器上的临时显存占用。上述数据不支持预训练加速、方向正确或多解增益的结论。尚未在成熟策略上执行八次同初态真实采样，也没有真实的 M6 阶段二训练结果。

### 原始链路

以下是开发过程中的功能检查。断点仅更新了 1–2 步，样本数过小，不能用来估计正式任务成功率或方法增益。运行数据保存在本工作区的 `runs` 和 `.runtime/logs`，仓库保留代码、实验说明和[真实网页截图](online-eval.png)。

| 检查 | 实际结果 | 本地复核位置 |
|---|---|---|
| 清单 | 两个基准的两档预算均生成，验证固定、训练嵌套。29,212 条轨迹的 Parquet 与全部相机文件均存在，LIBERO 的 40 条及 RoboTwin 的 14,465 条去重首选文本均命中缓存。摘要前缀依次为 `88a0cea9`、`90781dfc`、`509dd693`、`bf34ca9e` | `runs/data` |
| 8 卡更新 | LIBERO 用真实标注样本更新 1 步后从 ZeRO-2 断点恢复至第 2 步。RoboTwin 更新 1 步。两项冒烟有效批量均为 8 | `.runtime/logs/train8.log`、`resume.log`、`rt-smoke.log` |
| 反向路径 | RoboTwin 8 个进程均完成阶段二零学习率 ZeRO-2 检查，全局梯度范数约 12.56，单卡已分配显存峰值约 18.64 GB | `.runtime/logs/zero-grad.log` |
| 离线诊断 | LIBERO 第 2 步、40 个窗口。动作胜率 51.25%（95% 区间 40.625%–62.5%），指令胜率 47.5%（32.5%–62.5%），归一化动作 MAE 约 0.351。两项均未过门槛 | `runs/experiments/smoke-libero-M1/validation/s1-2-smoke.json` |
| 反事实 | LIBERO Spatial 任务 0，真实响应范数 138.33、预测响应范数 23.16、方向余弦约 −0.0013。当前断点尚未学会响应该干预 | `runs/probes/smoke-libero-M1-s1-0000002/libero_spatial/libero_spatial/0/42` |
| LIBERO | 全部 40 个任务执行真实重置、动作及重复初态检查。Spatial 0 和 Goal 0 各有一组 A/B，每臂 400 步，均未完成任务 | `.runtime/logs/lib-all.log`、作业 `b8ab677509854e51`、`1ee5efc00b934620` |
| RoboTwin | 50 个任务的环境类和两套配置均可加载。`adjust_bottle` 在 clean、randomized 中通过专家可行性、重置、动作和重复初态检查。Clean 用真实策略完成 400 步，任务未成功 | `.runtime/logs/tasks.log`、`rt-check.log`、`rt-random.log`、作业 `1380cb7c7c0b4dac` |
| 浏览器 | Chromium 经表单提交 Goal 配对任务，读到 448×224 的直播、两段各 20.05 秒的 MP4、同步播放与报告。另检查训练曲线、模型选择、轨迹页和 390 像素宽度 | `.runtime/logs/browser-submit.log`、`browser-final.log` |
| 自动测试 | 28 项通过，使用实际小尺寸 FastWAM 模块验证所有消融，另覆盖配对统计、恢复、门槛、数据读取与 API。Web 通过 TypeScript 和 Vite 生产构建 | `tests`、`.runtime/logs/test.log`、`build.log` |

**当时尚未完成的研究验证**　仍缺三种子全量训练、两个基准的正式独立测试及 B2 对 M6 或 M1 的完整配对比较。Randomized 只跑了真实环境检查。早期 Spatial 和 Clean 作业的初态校验使用种子、指令和本体状态，后续 Goal 作业及当前代码还纳入模拟器场景状态。命令行默认单卡微批 1，本次八卡训练显式指定了微批。真实耗时受首次加载、存储、专家筛选和渲染开销影响。

**环境说明**　当前主环境复用了项目内已有 Python 依赖，实测 PyTorch 2.10 和 DeepSpeed 0.18.5。仿真独立使用 Python 3.11、MuJoCo 3.3.2、robosuite 1.4.0、hf-libero 0.1.6、SAPIEN 3.0.0b1、cuRobo 0.7.7。RoboTwin 在本机初始化时输出 Warp 获取 CUDA 设备 UUID 的驱动警告以及可选 PyTorch3D 缺失提示。RGB 及 qpos 路径运行完成，点云采样未验证。训练脚本的 CUDA 诊断使用单独的进程，不在正式实验中绕过阶段门槛。建议在正式长训前先按目标机器实际环境执行一次冒烟和重置检查。
