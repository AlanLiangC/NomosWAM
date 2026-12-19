import { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Activity,
  ArrowUpRight,
  Boxes,
  ChartNoAxesCombined,
  ChevronLeft,
  ChevronRight,
  CirclePlus,
  Clock3,
  Cpu,
  FlaskConical,
  Layers,
  MonitorPlay,
  Route,
  RotateCcw,
  Square,
  Video,
} from 'lucide-react'
import {
  api,
  benchLabel,
  Catalog,
  Episode,
  Job,
  Metric,
  Model,
  num,
  pct,
  Report,
  Run,
  selectedRun,
  Snapshot,
  status,
  suiteName,
  suiteResults,
  time,
  title,
} from './types'
import { NewJob } from './NewJob'
import { Research } from './Research'
import { Chart, Viewer } from './Viewer'
import './style.css'

const pages = ['在线评测', '训练监控', '实验对比', '轨迹浏览', '模型管理', '研究验证']
const views = ['live', 'training', 'report', 'traces', 'models', 'research']
const initial = new URLSearchParams(window.location.search)
function taskLabel(j: Job) {
  if (j.cases.length === 1) return j.cases[0][1]
  const tasks = new Set(j.cases.map(([, task]) => task)).size
  const scenes = new Set(j.cases.map(([suite]) => suite)).size
  if (j.benchmark === 'robotwin' && scenes > 1 && tasks * scenes === j.cases.length)
    return tasks + ' 项 × ' + scenes + ' 场景'
  return j.cases.length + ' 项'
}
const icons = [MonitorPlay, Activity, ChartNoAxesCombined, Route, Boxes, FlaskConical]
const empty: Snapshot = { jobs: [], models: [], runs: [] }
const state = (key: string) => (
  <span className={'status ' + key}>
    <i />
    {status[key] || key}
  </span>
)
function Stats({ rows }: { rows: [string, string][] }) {
  return (
    <div className="stats">
      {rows.map(([k, v]) => (
        <div key={k}>
          <small>{k}</small>
          <strong>{v}</strong>
        </div>
      ))}
    </div>
  )
}
function Training({ runs, checkpoint }: { runs: Run[]; checkpoint?: string }) {
  const [name, pick] = useState(() => initial.get('run') ?? ''),
    [data, set] = useState<Metric[]>([])
  const run = selectedRun(runs, name, checkpoint),
    m = run?.latest
  useEffect(() => {
    if (run) api<Metric[]>('experiments/' + run.id + '/metrics').then(set)
  }, [run?.id, m?.stage, m?.step])
  if (!run) return <p className="panel">还没有训练记录。开始训练后会自动显示曲线和验证结果。</p>
  const valid = data.filter((x) => x.validation?.gate).at(-1)?.validation
  const check = run.semantic_check
  const effect = m?.direction_loss != null
  const reachability = !effect && m?.candidates != null
  const fields = [
    ['action_fm', '动作 FM'],
    ['action_loss', '动作预测误差'],
    ['direction_loss', '指令对应的变化方向误差'],
    ['world_loss', '世界模型预测误差'],
    ['value_loss', reachability ? '可达性损失' : '成败预测交叉熵'],
    ['reference_score', effect ? '示范引起的变化与指令方向的一致度' : '示范动作的可达性得分'],
    ['candidate_score', effect ? '候选引起的变化与指令方向的一致度' : '候选动作的可达性得分'],
    ['sufficient_fraction', '达到可达性阈值的候选占比'],
    ['partial_fraction', '回放中不足 10 步的动作段占比'],
    ['corrected_tasks', '触发纠正的任务数'],
    ['endpoint_loss', '当前画面是否满足指令的判断损失'],
    ['achieved_fm', '首次完成目标的动作 FM'],
    ['reached_fraction', '回放中首次完成目标的窗口占比'],
    ['reassigned_fraction', '回放中按其他目标学习动作的窗口占比'],
    ['video_fm', '视频 FM'],
    ['grad_norm', '梯度范数'],
    ['bridge_grad', '桥接梯度'],
    ['head_cosine', '动作头梯度余弦'],
    ['static_rate', '静止占比'],
    ['semantic_score', '语义得分'],
    ['semantic_loss', '语义损失'],
    ['semantic_eligible', '具备成败反馈的示范窗口占比'],
    ['semantic_active', effect ? '低于容差下限的候选占比' : reachability ? '触发语义纠正的候选占比' : '触发语义纠正的窗口占比'],
    ['outlier_rate', '离群动作分量占比'],
  ] as const
  return (
    <>
      <div className="line wrap">
        <select className="wide" aria-label="训练实验" value={run.id} onChange={(e) => pick(e.target.value)}>
          {runs.map((r) => (
            <option key={r.id}>{r.id}</option>
          ))}
        </select>
        {run.status ? state(run.status.state) : <small>已记录断点</small>}
      </div>
      <Stats
        rows={[
          ['阶段 / 轮次', m ? 'S' + m.stage + ' / ' + m.epoch : '—'],
          ['优化步', m ? m.step + ' / ' + m.total : '—'],
          ['吞吐 · 样本/秒', num(m?.samples_s)],
          ['峰值显存 · GB', num(m?.peak_gb, 1)],
          run.variant === 'Semantic' && run.status?.state === 'training'
            ? ['预计剩余训练时间', m?.eta_s ? Math.ceil(m.eta_s / 60) + ' 分钟' : '—']
            : ['训练 GPU 小时', num(run.gpu_hours)],
        ]}
      />
      {effect && m && (
        <section className="panel">
          <h3>语义对齐 · 哪些动作差异需要纠正？</h3>
          {run.protocol === 'robotwin-wam-v3' && <p>RoboTwin 双臂 · 三相机 FastWAM · 预测 32 步，执行前 24 步后重新观察。语义评分使用这 24 步带来的视觉变化。</p>}
          {run.benchmark === 'robotwin' && run.spacing && <p>
            RoboTwin 双臂 · {run.action_mode === 'relative' ? '相对起点的关节位移' : '绝对关节位置'} · 10 个预测点覆盖 {run.spacing * 10} 步 · 两个夹爪连续控制{run.execution === 'overlap' && ' · 每 10 步更新并交接计划'}
          </p>}
          <p>
            每个起点检查 {m.candidates ?? 1} 个候选。本区间有 {pct(m.semantic_active)} 的候选得分比示范低超过 {run.tolerance}。
            {m.semantic_weight === 0
              ? '这组关闭了语义损失，仍计算分数供分析，语义项传给策略的梯度为零。'
              : <>只有低于下限的候选会受到额外纠正，语义损失权重为 {m.semantic_weight}。动作模仿仍然生效。</>}
          </p>
        </section>
      )}
      {run.variant === 'Semantic' && !effect && m && (
        <section className="panel">
          <div className="row">
            <h3>训练中的真实仿真反馈</h3>
            <b>{reachability ? m.mixed_tasks : m.eligible_tasks} / 40 项任务已有两种结果</b>
          </div>
          <p>
            累计成功 {m.sim_success} 次，失败 {m.sim_failure} 次。正式评测单独计分。
            {reachability
              ? <>每个示范起点检查 {m.candidates} 组候选动作。本区间有 {m.corrected_tasks} 项任务触发纠正，比例为全部候选的 {pct(m.semantic_active)}。可达性得分不代表实际成功率。</>
              : '每项任务最近 16 个回合里同时出现成功和失败后，策略才会用世界模型检查这项任务的动作。'}
          </p>
          {m.reached_fraction != null && (
            <p>
              本记录区间的回放样本中，{pct(m.reached_fraction)} 首次满足了某条指令，
              其中按其他指令学习的样本占全部回放的 {pct(m.reassigned_fraction)}。这两项受抽样方式影响。
            </p>
          )}
        </section>
      )}
      {valid?.gate && (
        <div className="panel line wrap">
          <b>离线验证</b>
          {state(valid.gate.passed ? 'completed' : 'gate_failed')}
          <span>动作胜率 {pct(valid.gate.action_win.rate)}</span>
          <span>指令胜率 {pct(valid.gate.prompt_win.rate)}</span>
          <span>动作 MAE {num(valid.action_mae, 4)}</span>
        </div>
      )}
      {run.semantic_gate && !run.smoke && (
        <div className="panel line wrap">
          <b>真实仿真验证</b>
          {check ? (
            <>
              {state(check.passed ? 'completed' : 'gate_failed')}
              <span>第 {check.step} 步</span>
              <span>成功比保持得分高的比例 {pct(check.rate)}</span>
              <span>
                {check.tasks} 个任务 · {check.n} 组有效对照
              </span>
            </>
          ) : (
            <small>等待阶段一开发集评测</small>
          )}
        </div>
      )}
      <div className="grid">
        {fields.map(([f, label]) => {
          const points = data.flatMap((r) => (r[f] == null ? [] : [r[f]!]))
          if (!points.length) return null
          return (
            <section className="panel" key={f}>
              <div className="row">
                <h3>{label}</h3>
                <b>{num(points.at(-1), 5)}</b>
              </div>
              <Chart data={points} />
              <small>{points.length} 个记录点</small>
            </section>
          )
        })}
      </div>
    </>
  )
}
function Comparison({ r, job }: { r: Report; job: Job }) {
  const p = r.paired
  const covered = r.covered
  const fraction = (result: { n: number; successes: number }) =>
    result.n ? pct(result.successes / result.n) + ' · ' + result.successes + '/' + result.n : '—'
  const checks = r.matched ? [{ title: '同场景放碗', check: r.matched }]
    : Object.entries(r.models).flatMap(([arm, m]) => m.matched ? [{title: arm + ' · 同场景放碗', check: m.matched}] : [])
  const pp = (v: number | null) => (v == null ? '—' : num(v * 100, 1) + ' pp')
  return (
    <>
      {job.render_size && <p>双视角渲染 {job.render_size} × {job.render_size}　·　{job.state === 'completed' ? '评测完成' : '评测中途各任务进度不同，结果会随进度变化'}</p>}
      {covered && job.state !== 'completed' && (
        <section className="panel">
          <h3>完整轮次 · 暂计</h3>
          <p>从第一轮起，每轮须跑完 {job.cases.length} 个任务与场景组合才计入下列统计。其余已完成的回合可在下方查看。</p>
          <Stats rows={[
            ['连续完成轮次', covered.rounds + ' / ' + job.trials],
            ['完整轮次成功率', fraction(covered)],
            ['干净场景', fraction(covered.suites.demo_clean)],
            ['随机场景', fraction(covered.suites.demo_randomized)],
          ]} />
        </section>
      )}
      {job.checkpoints.length === 1 ? (
        <Stats
          rows={[
            [job.state === 'completed' && job.preset === 'full' ? '正式任务成功率' : '已测任务成功率', pct(r.models.A?.success)],
            ['按任务重采样的 95% 区间', r.models.A?.ci?.[0] != null ? r.models.A.ci.map(pct).join(' 至 ') : '—'],
            ['已完成回合', job.done + ' / ' + job.total],
            ['已测任务与场景组合', r.tasks.length + ' / ' + job.cases.length],
            ['P95 延迟', num(r.models.A?.p95, 0) + ' ms'],
            ['评测 GPU 小时', num(r.gpu_hours, 3)],
          ]}
        />
      ) : <Stats
        rows={[
          ['A 配对成功率', pct(p.A ?? (job.state === 'completed' ? r.models.A?.success : undefined))],
          ['B 配对成功率', pct(p.B ?? (job.state === 'completed' ? r.models.B?.success : undefined))],
          ['成功率增益 · B − A', pp(p.gain)],
          ['配对 95% 区间', p.ci[0] != null ? p.ci.map(pp).join(' 至 ') : '任务数不足'],
          ['有效配对', String(p.count)],
          ['P95 比值', num(p.p95_ratio, 3)],
          ['评测 GPU 小时', num(r.gpu_hours, 3)],
        ]}
      />}
      {job.benchmark === 'robotwin' && job.checkpoints.length === 1 && job.state !== 'completed' &&
        <p>当前只统计已测部分。上方先对每个任务的已测场景取平均，再对任务等权平均。下方按场景统计实际成功局数。各任务进度不同，最终成绩以全部完成为准。</p>}
      {job.benchmark === 'robotwin' && job.checkpoints.length === 2 && job.state !== 'completed' &&
        <p>上方仅比较两边都已完成的相同开局。下方按各自已完成的回合统计，两边进度可能不同。</p>}
      {job.benchmark === 'robotwin' && <Stats rows={Object.keys(r.models).flatMap((arm): [string,string][] => [
        [arm + ' · 干净场景已测回合', suiteResults(r, 'demo_clean', arm)],
        [arm + ' · 随机场景已测回合', suiteResults(r, 'demo_randomized', arm)],
      ])} />}
      {checks.map(({title,check}) => (
        <section className="panel" key={title}>
          <h3>{title} · 独立统计</h3>
          <p>对齐 {check.matched_scenes} 个场景，排除 {check.excluded_scenes} 个初态不一致的场景。以下回合不计入正式成功率。</p>
          <Stats rows={[
            ['固定场景与噪声 · 三条指令都成功', check.all_destinations + ' / ' + check.triples],
            ['固定场景与指令 · 两次采样都成功', check.two_successes + ' / ' + check.pairs],
          ]} />
          {check.two_successes > 0 && check.mean_path_distance_threshold_m != null && (
            <p>在两次都成功的 {check.two_successes} 对中，{check.distinct_successful_paths} 对的末端路径平均相距至少 {num(100 * check.mean_path_distance_threshold_m, 0)} cm。路径差异只作描述，不参与成功判定。</p>
          )}
        </section>
      ))}
      <section className="panel">
        <div className="row">
          <h2>任务表现</h2>
          <a href={'/api/comparisons/' + job.id} download={job.id + '.json'}>
            导出报告 <ArrowUpRight size={14} />
          </a>
        </div>
        {job.checkpoints.length === 2 && (
          <p>上方成功率和增益只使用双方都完成且开局一致的回合，按任务等权计算。下表列出各模型已完成的全部回合。</p>
        )}
        <div className="table">
          <table>
            <thead>
              <tr>
                <th>模型</th>
                <th>套件</th>
                <th>任务</th>
                <th>回合</th>
                <th>成功率</th>
                <th>模型整体动作二阶差分</th>
                <th>模型整体 P95 延迟</th>
              </tr>
            </thead>
            <tbody>
              {r.tasks.map((t) => (
                <tr key={t.arm + t.suite + t.task}>
                  <td>
                    <b className={'arm ' + t.arm}>{t.arm}</b> {title(job.checkpoints[t.arm === 'A' ? 0 : 1])}
                  </td>
                  <td>{suiteName[t.suite]}</td>
                  <td>{t.task}</td>
                  <td>{t.n}</td>
                  <td>{pct(t.success)}</td>
                  <td>{num(r.models[t.arm].roughness, 4)}</td>
                  <td>{num(r.models[t.arm].p95, 0)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {job.checkpoints.length === 1 && <p>在新建评测中选择双模型配对，使用相同初始状态与指令计算成功率差。</p>}
      </section>
    </>
  )
}

function App() {
  const [page, nav] = useState(() => Math.max(0, views.indexOf(initial.get('view') ?? 'live'))),
    [data, set] = useState(empty),
    [cat, catalog] = useState<Catalog>(),
    [online, connected] = useState(false)
  const [id, pick] = useState(() => initial.get('job') ?? ''),
    [ed, show] = useState(false),
    [seedModel, init] = useState<Model>()
  const [filter, change] = useState('all'),
    [offset, move] = useState(0),
    [selected, select] = useState<Episode>()
  const [episodes, load] = useState<{ rows: Episode[]; count: number }>({ rows: [], count: 0 }),
    [report, stats] = useState<Report>(),
    [error, fail] = useState('')
  const job =
    data.jobs.find((j) => j.id === id) || data.jobs.find((j) => j.state === 'running') || data.jobs[0]
  const rows = episodes.rows.filter((r) => r.job === job?.id)
  useEffect(() => {
    if (!job) return
    const location = new URL(window.location.href)
    location.searchParams.set('job', job.id)
    location.searchParams.set('view', views[page])
    if (page !== 1) location.searchParams.delete('run')
    if (page !== 5) location.searchParams.delete('study')
    window.history.replaceState(null, '', location)
  }, [job?.id, page])
  const refresh = () =>
    api<Catalog>('catalog')
      .then(catalog)
      .catch((e) => fail(String(e)))
  useEffect(() => {
    refresh()
    const events = new EventSource('/api/events')
    events.onmessage = (e) => {
      connected(true)
      set(JSON.parse(e.data))
    }
    events.onerror = () => connected(false)
    return () => events.close()
  }, [])
  useEffect(() => {
    if (!job) return
    let ok = true
    const query = '?offset=' + offset + '&limit=50' + (filter === 'all' ? '' : '&success=' + filter)
    const go = async () => {
      try {
        const [res, report] = await Promise.all([
          api<typeof episodes>('evaluations/' + job.id + '/episodes' + query),
          api<Report>('comparisons/' + job.id),
        ])
        if (ok) {
          load(res)
          stats(report)
        }
      } catch (e) {
        if (ok) fail(String(e))
      }
    }
    go()
    return () => {
      ok = false
    }
  }, [job?.id, job?.done, job?.state, filter, offset])
  function switchJob(id: string) {
    pick(id)
    move(0)
    change('all')
    select(undefined)
    if (id !== job?.id) stats(undefined)
    fail('')
  }
  function open(m?: Model) {
    refresh()
    init(m)
    show(true)
  }
  async function modify(j: Job, op: string) {
    try {
      await api('evaluations/' + j.id + '/' + op, {})
      set(await api<Snapshot>('state'))
    } catch (e) {
      fail(String(e))
    }
  }
  const act = data.active,
    training = act?.state === 'training'
  const running = data.jobs.find((j) => j.state === 'running')
  return (
    <>
      <header>
        <div className="shell row">
          <div className="logo line">
            <svg viewBox="0 0 36 36" width="34" height="34" aria-hidden="true">
              <rect width="36" height="36" rx="10" fill="#255be6" />
              <path
                d="M8 25V11l13 14M15 11l13 14V11"
                fill="none"
                stroke="white"
                strokeWidth="3.2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            NomosWAM
          </div>
          <nav>
            {pages.map((name, i) => {
              const Icon = icons[i]
              return (
                <button
                  className={page === i ? 'chosen' : ''}
                  key={i}
                  onClick={() => {
                    nav(i)
                    change('all')
                    move(0)
                    select(undefined)
                  }}
                >
                  <Icon size={17} />
                  {name}
                </button>
              )
            })}
          </nav>
          <div className="system line">
            <i className={online ? 'online' : ''} />
            {online ? (training ? '训练中' : running ? '仿真中' : '已连接') : '连接中'}
            <span />
            <Cpu size={16} />
            {cat?.gpu_count ?? '—'} GPU
          </div>
        </div>
      </header>
      <main className="shell">
        <div className="row head">
          <div className="line wrap">
            <h1>{pages[page]}</h1>
            {page === 0 && job && state(job.state)}
          </div>
          <button className="primary" onClick={() => open()}>
            <CirclePlus size={17} />
            新建评测
          </button>
        </div>
        {error && <div className="notice">{error}</div>}
        {training && (
          <div className="notice">
            <Clock3 size={16} />
            {act.experiment} 正在训练，评测请求已启用排队。
          </div>
        )}
        {ed && cat && (
          <NewJob
            catalog={cat}
            start={seedModel}
            models={data.models}
            done={(j) => {
              show(false)
              if (j) {
                set({ ...data, jobs: [j, ...data.jobs.filter((k) => k.id !== j.id)] })
                nav(0)
                switchJob(j.id)
              }
            }}
          />
        )}
        {page === 1 ? (
          <Training runs={data.runs} checkpoint={training ? undefined : job?.checkpoints[0]} />
        ) : page === 5 ? (
          <Research runs={data.runs} current={job} report={report} />
        ) : page === 4 ? (
          <div className="panel">
            <div className="row">
              <h2>
                本地模型 <em>{data.models.length}</em>
              </h2>
              <small>保存断点后自动登记</small>
            </div>
            <div className="table">
              <table>
                <thead>
                  <tr>
                    {['断点', '基准', '标签预算', '种子', '清单哈希', '保存时间', ''].map((k) => (
                      <th key={k}>{k}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {data.models.map((m) => (
                    <tr key={m.id}>
                      <td>
                        <b>{title(m.id)}</b> {m.smoke && <small>冒烟</small>}
                      </td>
                      <td>{benchLabel[m.benchmark]}</td>
                      <td>{m.percent}%</td>
                      <td>{m.seed}</td>
                      <td className="mono">{m.manifest.slice(0, 10)}</td>
                      <td>{time(m.created)}</td>
                      <td>
                        <button onClick={() => open(m)}>
                          评测 <ArrowUpRight size={14} />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {!data.models.length && <p>还没有已登记的模型。</p>}
          </div>
        ) : !job ? (
          <section className="panel blank">
            <Video />
            <h2>尚无仿真记录</h2>
            <p>新建评测，选择本地断点和任务，查看实时画面与成功率。</p>
          </section>
        ) : (
          <>
            {page !== 0 && (
              <select
                className="wide"
                aria-label="评测作业"
                value={job.id}
                onChange={(e) => switchJob(e.target.value)}
              >
                {data.jobs.map((j) => (
                  <option value={j.id} key={j.id}>
                    {benchLabel[j.benchmark]} {j.render_size ? j.render_size + '²' : ''} · {taskLabel(j)} · {time(j.created)} · {j.id.slice(0, 6)}
                  </option>
                ))}
              </select>
            )}
            {job.error && <pre className="notice">{job.error}</pre>}
            {page === 2
              ? report && <Comparison r={report} job={job} />
              : cat && (
                  <Viewer
                    rows={rows}
                    report={report}
                    trace={page === 3}
                    selected={selected}
                    job={job}
                    catalog={cat}
                  />
                )}
            {page === 0 && (
              <>
                <section className="panel">
                  <div className="row">
                    <h2 className="line">
                      <Layers size={18} />
                      评测队列 <em>{data.jobs.length}</em>
                    </h2>
                    <button className="plain" onClick={() => nav(3)}>
                      查看轨迹 <ArrowUpRight size={15} />
                    </button>
                  </div>
                  <div className="table">
                    <table>
                      <thead>
                        <tr>
                          {['创建时间', '评测任务', '模型', '进度', '状态', '操作'].map((k) => (
                            <th key={k}>{k}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {data.jobs.map((j) => (
                          <tr className={j.id === job.id ? 'current' : ''} key={j.id}>
                            <td>{time(j.created)}</td>
                            <td>
                              <button className="link" onClick={() => switchJob(j.id)}>
                                {benchLabel[j.benchmark]} ·{' '}
                                {taskLabel(j)}
                              </button>
                              <small>　{j.preset}{j.render_size && ' · ' + j.render_size + '²'}</small>
                            </td>
                            <td title={j.checkpoints.join(' / ')}>
                              {j.checkpoints.length === 2 ? 'A / B 配对' : '单模型'}
                            </td>
                            <td>
                              {j.done} / {j.total}
                            </td>
                            <td>{state(j.state)}</td>
                            <td>
                              {['running', 'queued'].includes(j.state) ? (
                                <button onClick={() => modify(j, 'cancel')}>
                                  <Square size={12} />
                                  取消
                                </button>
                              ) : j.state === 'completed' ? (
                                <button
                                  onClick={() => {
                                    switchJob(j.id)
                                    nav(2)
                                  }}
                                >
                                  报告 <ChevronRight size={14} />
                                </button>
                              ) : (
                                <button onClick={() => modify(j, 'retry')}>
                                  <RotateCcw size={13} />
                                  重试
                                </button>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              </>
            )}
            {page === 3 && (
              <section className="panel">
                <div className="row">
                  <h2>
                    回合记录 <em>{episodes.count}</em>
                  </h2>
                  <select
                    aria-label="回合筛选"
                    value={filter}
                    onChange={(e) => {
                      move(0)
                      change(e.target.value)
                      select(undefined)
                    }}
                  >
                    <option value="all">全部结果</option>
                    <option value="false">仅未成功</option>
                    <option value="true">仅成功</option>
                  </select>
                </div>
                <div className="table">
                  <table>
                    <thead>
                      <tr>
                        {['任务', '模型', '场景种子', '回合', '步数', '结果', ''].map((k) => (
                          <th key={k}>{k}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {rows.map((e) => (
                        <tr key={e.id}>
                          <td>
                            {suiteName[e.suite]} · {e.task}
                          </td>
                          <td>{e.arm}</td>
                          <td>{e.scene_seed}</td>
                          <td>{e.trial + 1}</td>
                          <td>{e.steps}</td>
                          <td>{e.success ? '成功' : '未成功'}</td>
                          <td>
                            <button
                              onClick={() => {
                                select(e)
                                scrollTo(0, 0)
                              }}
                            >
                              定位 <ChevronRight size={14} />
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="row">
                  <button
                    disabled={!offset}
                    onClick={() => {
                      move(offset - 50)
                      select(undefined)
                    }}
                  >
                    <ChevronLeft size={16} />
                    上一页
                  </button>
                  <button
                    disabled={offset + 50 >= episodes.count}
                    onClick={() => {
                      move(offset + 50)
                      select(undefined)
                    }}
                  >
                    下一页
                    <ChevronRight size={16} />
                  </button>
                </div>
              </section>
            )}
          </>
        )}
      </main>
    </>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
