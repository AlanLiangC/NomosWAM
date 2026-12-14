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
  Snapshot,
  status,
  suiteName,
  time,
  title,
} from './types'
import { NewJob } from './NewJob'
import { Research } from './Research'
import { Chart, Viewer } from './Viewer'
import './style.css'

const pages = ['在线评测', '训练监控', '实验对比', '轨迹浏览', '模型管理', '研究验证']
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
function Training({ runs }: { runs: Run[] }) {
  const [name, pick] = useState(''),
    [data, set] = useState<Metric[]>([])
  const run = runs.find((r) => r.id === name) || runs[0],
    m = run?.latest
  useEffect(() => {
    if (run) api<Metric[]>('experiments/' + run.id + '/metrics').then(set)
  }, [run?.id, m?.stage, m?.step])
  if (!run) return <p className="panel">还没有训练记录。开始训练后会自动显示曲线和验证结果。</p>
  const valid = data.filter((x) => x.validation?.gate).at(-1)?.validation
  const check = run.semantic_check
  const fields = [
    ['action_fm', '动作 FM'],
    ['video_fm', '视频 FM'],
    ['grad_norm', '梯度范数'],
    ['bridge_grad', '桥接梯度'],
    ['head_cosine', '动作头梯度余弦'],
    ['static_rate', '静止占比'],
    ['semantic_score', '语义得分'],
    ['semantic_loss', '语义损失'],
    ['semantic_active', '需要语义纠正的比例'],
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
          ['训练 GPU 小时', num(run.gpu_hours)],
        ]}
      />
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
          if (!points.length && (f.startsWith('semantic_') || f === 'outlier_rate')) return null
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
  const pp = (v: number | null) => (v == null ? '—' : num(v * 100, 1) + ' pp')
  return (
    <>
      <Stats
        rows={[
          ['成功率增益 · B − A', pp(p.gain)],
          ['配对 95% 区间', p.ci[0] != null ? p.ci.map(pp).join(' 至 ') : '任务数不足'],
          ['有效配对', String(p.count)],
          ['P95 比值', num(p.p95_ratio, 3)],
          ['评测 GPU 小时', num(r.gpu_hours, 3)],
        ]}
      />
      <section className="panel">
        <div className="row">
          <h2>任务表现</h2>
          <a href={'/api/comparisons/' + job.id} download={job.id + '.json'}>
            导出报告 <ArrowUpRight size={14} />
          </a>
        </div>
        <div className="table">
          <table>
            <thead>
              <tr>
                <th>模型</th>
                <th>套件</th>
                <th>任务</th>
                <th>回合</th>
                <th>成功率</th>
                <th>动作二阶差分</th>
                <th>P95 延迟</th>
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
        {!p.count && <p>在新建评测中选择双模型配对，使用相同初始状态与指令计算成功率差。</p>}
      </section>
    </>
  )
}

function App() {
  const [page, nav] = useState(0),
    [data, set] = useState(empty),
    [cat, catalog] = useState<Catalog>(),
    [online, connected] = useState(false)
  const [id, pick] = useState(''),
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
            {act.experiment} 使用 GPU 训练中，队列将在下个断点运行。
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
          <Training runs={data.runs} />
        ) : page === 5 ? (
          <Research runs={data.runs} />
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
                    {benchLabel[j.benchmark]} · {j.cases[0][1]} · {time(j.created)} · {j.id.slice(0, 6)}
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
                                {j.cases.length > 1 ? j.cases.length + ' 项' : j.cases[0][1]}
                              </button>
                              <small>　{j.preset}</small>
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
