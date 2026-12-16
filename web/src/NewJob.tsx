import { useEffect, useRef, useState } from 'react'
import { X, ArrowRight, AlertCircle } from 'lucide-react'
import { api, Bench, benchLabel, Catalog, Job, Model, suiteName, title } from './types'

export function NewJob({
  catalog,
  models,
  done,
  start,
}: {
  catalog: Catalog
  models: Model[]
  done: (job?: Job) => void
  start?: Model
}) {
  const modal = useRef<HTMLDialogElement>(null)
  const [bench, setBench] = useState<Bench>(start?.benchmark || models[0]?.benchmark || 'libero')
  const [dual, setDual] = useState(models.filter((m) => m.benchmark === bench).length >= 2)
  const [first, setFirst] = useState(start?.id || ''),
    [second, setSecond] = useState('')
  const [preset, setPreset] = useState('custom'),
    [seed, setSeed] = useState(42),
    [trials, setTrials] = useState(1)
  const [suite, setSuite] = useState(''),
    [task, setTask] = useState(''),
    [language, setLang] = useState('unseen')
  const [error, setError] = useState(''),
    [busy, setBusy] = useState(false)
  const cfg = catalog.benchmarks[bench],
    lib = bench === 'libero',
    custom = preset === 'custom'
  const choices = models.filter((m) => m.benchmark === bench)
  const a = choices.find((m) => m.id === first) || choices[0]
  const b = choices.find((m) => m.id === second && m.id !== a?.id) || choices.find((m) => m.id !== a?.id)
  const activeSuite = suite || cfg.suites[0]
  const blocked = cfg.missing.some(
    (f) => !(custom && activeSuite === 'demo_clean' && f.endsWith('/background_texture/unseen')),
  )
  const available = cfg.tasks.filter(
    (t) => !lib || activeSuite === 'all' || t.startsWith(activeSuite + '/'),
  )
  const selected = task || available[0]
  const total =
    (custom ? (selected === 'all' ? available.length : 1) : cfg.tasks.length) *
    (!lib && (!custom || activeSuite === 'all') ? 2 : 1) *
    (custom ? trials : preset === 'dev' ? catalog.dev_trials : cfg.protocol.full_trials) *
    (dual ? 2 : 1)
  useEffect(() => {
    modal.current?.showModal()
  }, [])
  async function submit() {
    setBusy(true)
    try {
      done(
        await api<Job>('evaluations', {
          checkpoints: dual ? [a.id, b!.id] : [a.id],
          preset,
          seed,
          trials: custom ? trials : 1,
          instruction: lib ? 'unseen' : language,
          selected: selected === 'all' ? null : [selected],
          suites: activeSuite === 'all' ? null : [activeSuite],
        }),
      )
    } catch (e) {
      setError(String(e))
      setBusy(false)
    }
  }
  return (
    <dialog
      ref={modal}
      onCancel={() => done()}
      onClick={(e) => {
        if (e.target === modal.current) done()
      }}
    >
      <form
        onSubmit={(e) => {
          e.preventDefault()
          submit()
        }}
      >
        <div className="row">
          <h2>新建在线评测</h2>
          <button type="button" aria-label="关闭" className="icon" onClick={() => done()}>
            <X />
          </button>
        </div>
        <div className="fields">
          <label>
            仿真环境
            <select
              value={bench}
              onChange={(e) => {
                setBench(e.target.value as Bench)
                setSuite('')
                setTask('')
                setTrials(1)
                setError('')
              }}
            >
              {(['libero', 'robotwin'] as const).map((k) => (
                <option key={k} value={k}>
                  {benchLabel[k]}
                </option>
              ))}
            </select>
          </label>
          <label>
            评测模式
            <select value={dual ? 'dual' : 'solo'} onChange={(e) => setDual(e.target.value === 'dual')}>
              <option value="solo">单模型</option>
              <option value="dual">双模型配对</option>
            </select>
          </label>
        </div>
        {[a, ...(dual ? [b] : [])].map((m, i) => (
          <label key={i}>
            模型 {'AB'[i]}
            <select
              required
              value={m?.id || ''}
              onChange={(e) => (i ? setSecond : setFirst)(e.target.value)}
            >
              {!m && <option value="">没有可用的断点</option>}
              {choices
                .filter((x) => !i || x.id !== a?.id)
                .map((x) => (
                  <option key={x.id} value={x.id}>
                    {title(x.id)}
                  </option>
                ))}
            </select>
          </label>
        ))}
        <label>
          评测协议
          <select value={preset} onChange={(e) => setPreset(e.target.value)}>
            <option value="custom">自定义任务</option>
            <option value="dev">开发集 · 全任务独立重置</option>
            <option value="full">完整评测 · 全任务每项 {cfg.protocol.full_trials} 回合</option>
          </select>
        </label>
        {custom && (
          <>
            <label>
              任务套件
              <select
                value={activeSuite}
                onChange={(e) => {
                  setSuite(e.target.value)
                  setTask('')
                }}
              >
                <option value="all">全部套件</option>
                {cfg.suites.map((s) => (
                  <option key={s} value={s}>
                    {suiteName[s]}
                  </option>
                ))}
              </select>
            </label>
            <label>
              任务
              <select value={selected} onChange={(e) => setTask(e.target.value)}>
                <option value="all">全部 {available.length} 个任务</option>
                {available.map((t) => (
                  <option key={t} value={t}>
                    {lib ? t + ' · ' : ''}
                    {cfg.labels[t] || t}
                  </option>
                ))}
              </select>
            </label>
          </>
        )}
        <div className="fields">
          <label>
            随机种子
            <input
              type="number"
              required
              min={0}
              max={9999}
              value={seed}
              onChange={(e) => setSeed(+e.target.value)}
            />
          </label>
          {custom && (
            <label>
              每任务回合数
              <input
                type="number"
                min={1}
                max={cfg.protocol.full_trials}
                required
                value={trials}
                onChange={(e) => setTrials(+e.target.value)}
              />
            </label>
          )}
          {!lib && (
            <label>
              指令集
              <select value={language} onChange={(e) => setLang(e.target.value)}>
                <option value="unseen">未见指令</option>
                <option value="seen">已见指令</option>
              </select>
            </label>
          )}
        </div>
        {selected !== 'all' && custom && (
          <div className="teaser">
            <img src={'/api/preview/' + bench + '?task=' + encodeURIComponent(selected)} alt="示范初始帧" />
            <div>
              <small>训练集示范首帧</small>
              <p>{cfg.labels[selected]}</p>
            </div>
          </div>
        )}
        {blocked && (
          <div className="notice">
            <AlertCircle size={16} />
            仿真资源尚未就绪。请运行 scripts/setup_sim.sh {bench} 后刷新。
          </div>
        )}
        {(!a || (dual && !b)) && (
          <div className="notice">该环境需要 {dual ? 2 : 1} 个模型断点，训练保存后自动登记。</div>
        )}
        {error && <div className="notice">{error}</div>}
        <div className="row">
          <span>
            共 <b>{total}</b> 回合 · 训练优先
            {lib && cfg.protocol.render_size && ' · 渲染 ' + cfg.protocol.render_size + '²'}
          </span>
          <button className="primary" disabled={!a || (dual && !b) || busy || blocked}>
            加入队列 <ArrowRight size={16} />
          </button>
        </div>
      </form>
    </dialog>
  )
}
