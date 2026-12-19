import { useEffect, useState } from 'react'
import { FlaskConical, RefreshCw } from 'lucide-react'
import { api, Job, num, pct, Report, Run, selectedRun, suiteName, suiteResults, title } from './types'
import { Chart } from './Viewer'
import { Ablation } from './Ablation'

type Axis = 'gpu_hours' | 'total_gpu_hours' | 'step' | 'windows'
type Point = Record<Axis, number> & {
  checkpoint: string
  stage: number
  success: number
  teacher_calls: number
  feedback_windows: number
}
type Curve = { points: Point[]; targets: Record<string, number | null> }
type Item = {
  id: string
  mode: string
  checkpoint: string
  suite: string
  task: string
  seed?: number
  prefix?: number
}
type Summary = { rate: number | null; n: number; tasks: number; ci: (number | null)[] }
type List = { items: Item[]; by_checkpoint: Record<string, Record<string, Summary>> }
type Clip = {
  url: string
  label: string
  paired: boolean
  reference?: string
  actions?: number[][]
  success?: boolean
  score?: number
  wrong_score?: number
  progress?: number
}
type Detail = Item & {
  scene: { fixed_prompt: string; scene_seed: number }
  contrast?: string
  clips: Clip[]
  response_cosine?: number
  direction_win?: number | null
  coverage?: number
  diversity?: number
  margin?: number
}
const axes: Record<Axis, string> = {
  gpu_hours: '训练 GPU 小时',
  total_gpu_hours: '含开发集的 GPU 小时',
  step: '优化步数',
  windows: '示范窗口数',
}
const colors = ['#215cde', '#bb5b16']
const labels: Record<string, string> = {
  response: '动作响应',
  gradient: '梯度方向',
  semantic: '指令对照',
  equivalence: '同初态多解',
}
const names: Record<string, string> = {
  original: '原动作',
  improve: '建议方向',
  reverse: '反方向',
  minus: '负向',
  plus: '正向',
  hold: '保持',
}
const metrics: Record<string, string> = {
  ranking: '成功与失败排序胜率',
  near_win: '成功与近似动作排序胜率',
  acceptance: '多条成功轨迹接受率',
  direction_win: '改进方向胜率',
  prompt_win: '成功片段指令胜率',
  coverage: '同初态采样成功率',
}

function Efficiency({ runs }: { runs: Run[] }) {
  const [left, select] = useState(''),
    [right, compare] = useState('')
  const [axis, setAxis] = useState<Axis>('gpu_hours')
  const [data, load] = useState<Curve[]>([]),
    [error, fail] = useState('')
  const choices = runs.filter((r) => !r.smoke)
  const a = choices.find((r) => r.id === left) || choices[0]
  const others = choices.filter(
    (r) =>
      r.id !== a?.id &&
      r.benchmark === a?.benchmark &&
      r.seed === a?.seed &&
      r.protocol === a?.protocol &&
      r.manifest === a?.manifest &&
      r.batch === a?.batch &&
      r.gpus === a?.gpus &&
      r.micro === a?.micro &&
      r.workers === a?.workers &&
      r.zero === a?.zero &&
      r.cache === a?.cache,
  )
  const b = others.find((r) => r.id === right)
  useEffect(() => {
    if (!a) {
      load([])
      return
    }
    let live = true
    fail('')
    Promise.all([a, b].filter(Boolean).map((r) => api<Curve>('experiments/' + r!.id + '/efficiency')))
      .then((v) => {
        if (live) load(v)
      })
      .catch((e) => {
        if (live) {
          load([])
          fail(String(e))
        }
      })
    return () => {
      live = false
    }
  }, [a?.id, b?.id, a?.progress?.global_step, b?.progress?.global_step, a?.status?.state, b?.status?.state])
  const points = data.flatMap((d) => d.points)
  const end = Math.max(0.001, ...points.map((p) => p[axis]))
  const x = (v: number) => 70 + (840 * v) / end,
    y = (v: number) => 277 - 250 * v
  return (
    <section className="panel lab">
      <div className="row wrap">
        <h2>达到同一成功率，要用多少算力？</h2>
        <select value={axis} onChange={(e) => setAxis(e.target.value as Axis)} aria-label="曲线横轴">
          {Object.entries(axes).map(([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ))}
        </select>
      </div>
      <p>
        纵轴为开发集真实仿真的任务平均成功率。连续两次达标才记录成本，按第二个断点计。悬停数据点可查看阶段与累计预演窗口数。
      </p>
      {error && <div className="notice">{error}</div>}
      {a && (
        <div className="line wrap">
          {[choices, others].map((list, i) => (
            <label key={i} style={{ color: colors[i] }} className="series">
              {i ? 'B' : 'A'}
              <select
                aria-label={i ? '候选训练' : '基线训练'}
                value={(i ? b : a)?.id || ''}
                onChange={(e) => (i ? compare(e.target.value) : select(e.target.value))}
              >
                {i === 1 && <option value="">选择同协议、同种子的训练</option>}
                {list.map((r) => (
                  <option key={r.id}>{r.id}</option>
                ))}
              </select>
            </label>
          ))}
        </div>
      )}
      {!points.length ? (
        <div className="lab-empty">
          <FlaskConical size={27} />
          <h3>还没有开发集曲线</h3>
          <span>正式训练完成第一个开发集评测后会在这里出点。冒烟断点只用于检查训练流程。</span>
        </div>
      ) : (
        <svg className="budget" viewBox="0 0 960 320" role="img" aria-label="开发集成功率曲线">
          {[0, 0.3, 0.5, 0.7, 1].map((t) => (
            <g key={t}>
              <text x={55} y={y(t) + 5} textAnchor="end">
                {Math.round(t * 100)}%
              </text>
              <line x1={70} x2={910} y1={y(t)} y2={y(t)} stroke="#dce3ef" strokeDasharray="5 4" />
            </g>
          ))}
          {[0, 0.25, 0.5, 0.75, 1].map((t) => (
            <text key={t} x={x(t * end)} y={305} textAnchor="middle">
              {+(t * end).toPrecision(4)}
            </text>
          ))}
          {data.map((d, j) => (
            <g key={j} fill={colors[j]}>
              <polyline
                fill="none"
                stroke={colors[j]}
                strokeWidth="2.5"
                points={d.points
                  .flatMap((p, i) => [
                    ...(i ? [x(p[axis]) + ',' + y(d.points[i - 1].success)] : []),
                    x(p[axis]) + ',' + y(p.success),
                  ])
                  .join(' ')}
              />
              {d.points.map((p) => (
                <circle key={p.step} r="4.5" cx={x(p[axis])} cy={y(p.success)}>
                  <title>
                    {title(p.checkpoint)}　阶段 {p.stage}　{num(p[axis])}　{pct(p.success)}　预演{' '}
                    {p.feedback_windows ?? 0} 个窗口
                  </title>
                </circle>
              ))}
            </g>
          ))}
        </svg>
      )}
      {points.length > 0 && (
        <div className="table">
          <table>
            <thead>
              <tr>
                {[
                  '训练',
                  '30% 达标成本',
                  '50% 达标成本',
                  '70% 达标成本',
                  '最近成功率',
                  '累计先验调用样本',
                ].map((k) => (
                  <th key={k}>{k}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.map((d, i) => (
                <tr key={i}>
                  <td style={{ color: colors[i] }}>
                    {i ? 'B' : 'A'} · {axes[axis]}
                  </td>
                  {['30', '50', '70'].map((t) => (
                    <td key={t}>
                      {d.targets[t] == null
                        ? '未达标'
                        : num(d.points.find((p) => p.gpu_hours === d.targets[t])?.[axis])}
                    </td>
                  ))}
                  <td>{pct(d.points.at(-1)?.success)}</td>
                  <td>{d.points.at(-1)?.teacher_calls ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}

function Playback({ d, index, pick }: { d: Detail; index: number; pick: (i: number) => void }) {
  const [dim, choose] = useState(0),
    [ratio, seek] = useState(0)
  const clip = d.clips[index] || d.clips[0]
  const act = clip.actions || []
  // Equivalence recordings show every simulator step. Paired clips sample at steps 0,4,...,32.
  const full = d.mode === 'equivalence' && !clip.reference
  const at = Math.min(full ? Math.floor(ratio * (act.length + 1)) : 4 * Math.floor(ratio * 9), act.length - 1)
  return (
    <>
      <div className="lab-play">
        <div>
          {clip.paired && (
            <div className="split-label">
              <b>仿真画面</b>
              <b>世界模型预测</b>
            </div>
          )}
          <video
            aria-label="诊断录像"
            key={clip.url}
            src={clip.url}
            muted
            playsInline
            controls
            preload="auto"
            onTimeUpdate={(e) => seek(e.currentTarget.currentTime / (e.currentTarget.duration || 1))}
          />
          {act.length > 0 && (
            <div className="lab-signal">
              <div className="row">
                <select value={dim} aria-label="动作维度" onChange={(e) => choose(+e.target.value)}>
                  {act[0].map((_, i) => (
                    <option key={i} value={i}>
                      动作维度 {i + 1}
                    </option>
                  ))}
                </select>
                <span className="mono">
                  {at + 1} / {act.length}　{num(act[at]?.[dim], 4)}
                </span>
              </div>
              <Chart data={act.map((a) => a[dim])} at={at} />
            </div>
          )}
        </div>
        <div className="lab-info">
          <small>原始任务</small>
          <h3>{d.scene.fixed_prompt}</h3>
          {d.contrast && (
            <>
              <small>只换指令，保留同一段录像</small>
              <h3>{d.contrast}</h3>
            </>
          )}
          <small>
            场景种子 {d.scene.scene_seed}　{d.prefix ? '已执行 ' + d.prefix + ' 步' : ''}
          </small>
          {d.response_cosine != null && (
            <p>
              正负动作的响应余弦　<b>{num(d.response_cosine, 5)}</b>
            </p>
          )}
          {d.mode === 'gradient' && (
            <p>
              方向检验　
              <b>
                {d.direction_win == null ? '无可判别差异' : d.direction_win ? '建议方向更好' : '反方向更好'}
              </b>
            </p>
          )}
          {d.mode === 'equivalence' && (
            <p>
              八次采样成功率 {pct(d.coverage)}　成功路径差异 {num(d.diversity, 4)}
            </p>
          )}
          {d.margin != null && <p>训练集阈值 {num(d.margin, 6)}</p>}
          {clip.reference && (
            <p>取自{clip.reference}的末 32 步。只在末尾保持，原完成时刻仍未成功。此对照独立统计。</p>
          )}
          <p>
            {d.mode === 'response'
              ? '两侧使用同一初态和动作。响应余弦衡量潜空间变化的方向一致性。'
              : '得分表示指令带来的去噪误差改善。分数越高，模型对这句指令的支持越强。成功与否由仿真环境判定。'}
          </p>
        </div>
      </div>
      <div className="table">
        <table>
          <thead>
            <tr>
              {['切换录像', '仿真结果', '原指令得分', '对照得分', '目标平面偏差（米）'].map((k) => (
                <th key={k}>{k}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {d.clips.map((c, i) => (
              <tr key={i} className={i === index ? 'picked' : ''}>
                <td>
                  <button
                    onClick={() => {
                      pick(i)
                      seek(0)
                    }}
                  >
                    {names[c.label] || c.label}
                  </button>
                </td>
                <td>
                  {c.success == null
                    ? '—'
                    : c.success
                      ? '成功'
                      : d.mode === 'equivalence' && !c.reference
                        ? '未成功'
                        : '窗口内未完成'}
                </td>
                <td>{num(c.score, 6)}</td>
                <td>{num(c.wrong_score, 6)}</td>
                <td>{c.progress == null ? '—' : num(-c.progress, 5)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}

function Probes({ semantic }: { semantic: boolean }) {
  const [list, load] = useState<List>(),
    [selected, select] = useState(''),
    [detail, show] = useState<Detail>()
  const [index, pick] = useState(0),
    [error, fail] = useState(''),
    [rev, refresh] = useState(0)
  useEffect(() => {
    api<List>('probes')
      .then(load)
      .catch((e) => fail(String(e)))
  }, [rev])
  const choices =
    list?.items.filter((v) =>
      semantic
        ? ['semantic', 'equivalence', 'gradient'].includes(v.mode)
        : ['response', 'gradient', 'semantic'].includes(v.mode),
    ) || []
  const chosen = choices.find((v) => v.id === selected) || choices[0]
  useEffect(() => {
    let ok = true
    pick(0)
    show(undefined)
    if (chosen)
      api<Detail>('probes/' + chosen.id)
        .then((v) => {
          if (ok) show(v)
        })
        .catch((e) => fail(String(e)))
    return () => {
      ok = false
    }
  }, [chosen?.id, rev])
  const results = chosen && list?.by_checkpoint[chosen.checkpoint]
  return (
    <>
      <section className="panel lab">
        <div className="row wrap">
          <h2>{semantic ? '换一种做法，还能做对吗？' : '执行同一段动作，预测与仿真有多接近？'}</h2>
          <button
            onClick={() => {
              fail('')
              refresh((v) => v + 1)
            }}
          >
            <RefreshCw size={15} />
            刷新报告
          </button>
        </div>
        {error && <div className="notice">{error}</div>}
        {chosen ? (
          <select
            className="lab-select"
            aria-label="诊断记录"
            value={chosen.id}
            onChange={(e) => select(e.target.value)}
          >
            {choices.map((v) => (
              <option key={v.id} value={v.id}>
                {labels[v.mode]}　{suiteName[v.suite]} / {v.task}　{title(v.checkpoint)}　种子 {v.seed ?? '—'}
                {' · '}起点 {v.prefix || 0}
              </option>
            ))}
          </select>
        ) : (
          <p>{list ? '当前没有诊断记录。运行 nomos probe 生成录像后刷新。' : '读取记录中…'}</p>
        )}
        {detail && chosen && <Playback key={chosen.id} d={detail} index={index} pick={pick} />}
      </section>
      {results && (
        <section className="panel lab">
          <h2>同一断点的诊断汇总</h2>
          <p>每项指标先在任务内平均，再对任务等权。没有有效样本或不足两个任务时，对应统计量留空。</p>
          <div className="table">
            <table>
              <thead>
                <tr>
                  {['指标', '任务数', '有效记录', '均值', '95% 任务区间'].map((k) => (
                    <th key={k}>{k}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Object.entries(metrics).map(([k, label]) => {
                  const r = results[k]
                  if (!r) return null
                  return (
                    <tr key={k}>
                      <td>{label}</td>
                      <td>{r.tasks}</td>
                      <td>{r.n}</td>
                      <td>{pct(r.rate)}</td>
                      <td>{r.ci[0] == null ? '—' : r.ci.map(pct).join(' ~ ')}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  )
}

type Evaluation = { current?: Job; report?: Report }

function Alignment({ run, current, report: currentReport }: { run: Run } & Evaluation) {
  const [stored, setReport] = useState<Report>()
  const [error, fail] = useState('')
  const [candidate, change] = useState(790)
  const job = run.status?.state === 'completed' ? run.status.job : Object.values(run.full ?? {}).at(-1)
  const visible = !!job && current?.id === job
  const complete = (visible ? current.state : run.status?.state) === 'completed'
  const report = visible ? currentReport : stored
  useEffect(() => {
    let active = true
    setReport(undefined)
    fail('')
    if (job && !visible) {
      api<Report>('comparisons/' + job)
        .then((r) => { if (active) setReport(r) })
        .catch((e) => { if (active) fail(String(e)) })
    }
    return () => { active = false }
  }, [job, visible])
  const rt = run.benchmark === 'robotwin'
  const wam = run.protocol === 'robotwin-wam-v3'
  const horizon = rt ? `接下来 ${wam ? 24 : 10 * (run.spacing ?? 1)} 步` : '接下来半秒'
  const tolerance = run.tolerance!
  const threshold = 0.8 - tolerance
  const loss = Math.max(0, threshold - candidate / 1000)
  const disabled = run.latest?.semantic_weight === 0
  const check = report?.matched
  const arm = report?.models.B && run.execution === 'overlap' ? 'B' : 'A'
  const rows = report?.tasks.filter((row) => row.arm === arm)
  const trials = rows?.reduce((n, row) => n + row.n, 0)
  const successes = rows?.reduce((n, row) => n + Math.round(row.success * row.n), 0)
  return (
    <>
      <section className="panel lab">
        <h2>语义对齐 · 哪些动作差异值得纠正？</h2>
        <p>训练时，策略从同一起点提出 {run.latest?.candidates ?? (wam ? 1 : '多个')} 个候选动作。世界模型预测{horizon}会发生什么，再看这种变化和指令所需的方向有多一致。不同动作都可以达标。</p>
        {run.execution === 'overlap' && <p>每 10 步重新观察，新旧计划逐步交接。正式对比中 A 为首轮模型，B 为本次续训模型。</p>}
        {run.episodes_per_task && <p>开发集短训 · 每任务 {run.episodes_per_task} 条训练轨迹。短测结果单独统计。</p>}
        <small>{run.id}　·　训练至 {run.latest?.step.toLocaleString('zh-CN') ?? '—'} 步</small>
      </section>
      {error && <div className="notice">{error}</div>}
      <div className="stats">
        <div><small>{complete ? '正式任务成功率' : '已测任务成功率'}</small><strong>{pct(report?.models[arm]?.success)}</strong>
          {trials != null && <small>模型 {arm} · 成功 {successes} / {trials} 局</small>}
          {job && <p><a href={'?job=' + job + '&view=report'}>查看分任务结果</a></p>}</div>
        {rt ? <div><small>RoboTwin · 分环境成功率</small>
          <p>干净场景　{suiteResults(report, 'demo_clean', arm)}</p>
          <p>随机场景　{suiteResults(report, 'demo_randomized', arm)}</p>
        </div> : <div><small>固定开局与噪声，三条指令都成功</small>
          <strong>{check ? check.all_destinations + ' / ' + check.triples : '—'}</strong>
          <small>额外场景，单独计分</small></div>}
        <div><small>最近训练区间低于下限的候选</small>
          <strong>{pct(run.latest?.semantic_active)}</strong>
          <small>{disabled ? '语义损失权重为零，只记录分数。' : '训练信号，和仿真成功率分开统计'}</small></div>
      </div>
      <section className="panel lab">
        <div className="row wrap">
          <h3>动手算一次语义损失</h3>
          <em>示意数据 · 不改变模型</em>
        </div>
        <p>假设示范得分 0.800，训练使用的容差为 {tolerance}，下限为 {num(threshold, 4)}。拖动滑块，观察单个候选低于下限时的不足量。</p>
        <div className="line wrap">
          <label htmlFor="candidate-score">候选得分 {num(candidate / 1000, 3)}</label>
          <input id="candidate-score" type="range" min={0} max={1000} step={1}
            value={candidate} onChange={(e) => change(Number(e.target.value))} />
          <strong aria-live="polite">{disabled ? '关闭语义损失' : loss > 0 ? '触发纠正' : '达到下限'} · 不足量 {num(loss, 4)}</strong>
        </div>
        <p>只要达标，这一项损失就是零。动作模仿仍然生效。最终任务是否完成，由仿真器判定。</p>
      </section>
    </>
  )
}

export function Research({ runs, current, report }: { runs: Run[] } & Evaluation) {
  const [page, jump] = useState(() => new URLSearchParams(window.location.search).get('study') === 'libero' ? 4 : 0)
  function openTab(index: number) {
    const url = new URL(window.location.href)
    if (index === 4) url.searchParams.set('study', 'libero')
    else url.searchParams.delete('study')
    window.history.replaceState(null, '', url)
    jump(index)
  }
  const [choice, select] = useState('')
  const aligned = runs.filter((r) => ['libero-effect-v4', 'robotwin-effect-v1', 'robotwin-recovery-v2', 'robotwin-wam-v3'].includes(r.protocol ?? '') && r.tolerance != null)
  const run = selectedRun(aligned, choice, current?.checkpoints[0])
  const showOther = !run || runs.some((r) => !aligned.includes(r))
  const tabs = ['语义对齐', '训练效率', '世界模型', '语义等价性', 'LIBERO 消融']
  const active = !run && page === 0 ? 1 : page
  return (
    <>
      <div className="line lab-tabs">
        {tabs.map((v, i) => (i === 4 || (i === 0 ? run : showOther)) && (
          <button key={v} aria-pressed={active === i} onClick={() => openTab(i)}>
            {v}
          </button>
        ))}
      </div>
      {active === 0 && aligned.length > 1 && (
        <select aria-label="语义对齐实验" value={run.id} onChange={(e) => select(e.target.value)}>
          {aligned.map((r) => <option key={r.id}>{r.id}</option>)}
        </select>
      )}
      {active === 4 ? <Ablation /> : active === 0 ? <Alignment key={run.id} run={run} current={current} report={report} /> :
        active === 1 ? <Efficiency runs={runs} /> : <Probes key={active} semantic={active === 3} />}
    </>
  )
}
