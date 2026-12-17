import { useEffect, useRef, useState } from 'react'
import { ArrowDownToLine, Maximize, Pause, Play, Radio, RotateCcw, StepForward, Video } from 'lucide-react'
import { api, benchLabel, Catalog, Episode, Job, num, pct, Report, suiteName, title, url } from './types'

type Trace = { states: number[][]; actions: number[][]; fps: number }
export function Chart({ data, at, color = '#245ee9' }: { data: number[]; at?: number; color?: string }) {
  if (!data.length) return <small>等待记录</small>
  const lo = Math.min(...data),
    hi = Math.max(...data)
  const x = (i: number) => (600 * i) / Math.max(1, data.length - 1)
  const y = (v: number) => (hi === lo ? 42 : 78 - ((v - lo) / (hi - lo)) * 72)
  const points = data.map((v, i) => x(i) + ',' + y(v)).join(' ')
  return (
    <svg
      className="chart"
      viewBox="0 0 600 84"
      preserveAspectRatio="none"
      role="img"
      aria-label="数值变化趋势"
    >
      {[6, 42, 78].map((v) => (
        <line key={v} x1="0" y1={v} x2="600" y2={v} stroke="#e7ebf1" strokeDasharray="4 4" />
      ))}
      <polyline
        points={points}
        fill="none"
        stroke={color}
        strokeWidth="2"
        vectorEffect="non-scaling-stroke"
      />
      {data.length === 1 && <circle cx="4" cy={y(data[0])} r="3" fill={color} />}
      {at != null && <line x1={x(at)} x2={x(at)} y1={0} y2={84} stroke="#8496b1" strokeWidth={2} />}
    </svg>
  )
}

function TraceChart({ ep, step }: { ep: Episode; step: number }) {
  const [t, set] = useState<Trace>(),
    [dim, setDim] = useState(0),
    [key, choose] = useState<'actions' | 'states'>('actions')
  useEffect(() => {
    let ok = true
    set(undefined)
    setDim(0)
    api<Trace>('episodes/' + ep.id + '/trace').then((v) => {
      if (ok) set(v)
    })
    return () => {
      ok = false
    }
  }, [ep.id])
  const data = t?.[key].map((x) => x[dim]) || [],
    pos = Math.min(step, data.length - 1)
  return (
    <div className="trace">
      <div className="row">
        <div className="line">
          <select
            aria-label="信号类型"
            value={key}
            onChange={(e) => {
              choose(e.target.value as 'actions' | 'states')
              setDim(0)
            }}
          >
            <option value="actions">动作</option>
            <option value="states">本体状态</option>
          </select>
          <select aria-label="维度" value={dim} onChange={(e) => setDim(+e.target.value)}>
            {t?.[key][0].map((_, i) => (
              <option key={i} value={i}>
                维度 {i + 1}
              </option>
            ))}
          </select>
          <b className="mono">{num(data[pos], 4)}</b>
        </div>
        <a href={url(ep.id, 'trace')} download={ep.id + '.json'} title="下载动作与状态">
          <ArrowDownToLine size={16} />
        </a>
      </div>
      <Chart data={data} at={pos} color={ep.arm === 'A' ? '#245ee9' : '#d97736'} />
    </div>
  )
}

export function Viewer({
  job,
  rows,
  report,
  trace,
  selected,
  catalog,
}: {
  job: Job
  rows: Episode[]
  report?: Report
  trace?: boolean
  selected?: Episode
  catalog: Catalog
}) {
  const [playing, setPlay] = useState(false),
    [clock, setClock] = useState(0),
    [speed, setSpeed] = useState(1)
  const vids = useRef<(HTMLVideoElement | null)[]>([])
  const [rank, setRank] = useState('0')
  const ranks = [...new Set(Object.keys(job.live ?? {}).map((k) => k.split('-')[0]))].sort((a, b) => Number(a) - Number(b))
  const channelRank = ranks.includes(rank) ? rank : ranks[0]
  const live = job.state === 'running' && !selected
  const active = live
    ? Object.entries(job.live || {}).filter(([k]) => k.startsWith(channelRank + '-'))
      .map(([, ep]) => ep).sort((a, b) => (b.published || 0) - (a.published || 0))[0]
    : undefined
  const ref = selected || active || rows[0]
  const suite = ref?.suite || job.cases[0][0],
    task = ref?.task || job.cases[0][1]
  const info = catalog.benchmarks[job.benchmark]
  const arms = job.checkpoints.map((_, i) => 'AB'[i])
  const match = (r: Episode) => r.task === task && r.suite === suite && r.trial === ref?.trial
  const [other, setOther] = useState<Episode>()
  const missingArm = !live && arms.length === 2 && !!ref && !rows.some((r) => match(r) && r.arm !== ref.arm)
  useEffect(() => {
    let current = true
    setOther(undefined)
    if (missingArm && ref)
      api<Episode[]>('episodes/' + ref.id + '/pair').then((pair) => {
        if (current) setOther(pair.find((r) => r.arm !== ref.arm))
      })
    return () => {
      current = false
    }
  }, [missingArm, ref?.id, job.done])
  const eps = arms.map(
    (arm) =>
      (selected?.job === job.id && selected.arm === arm ? selected : undefined) ||
      rows.find((r) => r.arm === arm && match(r)) ||
      (other?.job === job.id && other.arm === arm && match(other) ? other : undefined),
  )
  const fps = info.fps,
    duration = Math.max(...eps.map((e) => (e?.steps || 0) / fps))
  const key = eps.map((e) => e?.id).join()
  useEffect(() => {
    setClock(0)
    setPlay(false)
  }, [job.id, key])
  function seek(t: number) {
    setClock(t)
    vids.current.forEach((v) => {
      if (v && v.readyState) {
        v.currentTime = Math.min(t, v.duration)
        if (playing && t < v.duration) v.play().catch(() => setPlay(false))
      }
    })
  }
  useEffect(() => {
    const players = vids.current.filter((v): v is HTMLVideoElement => !!v)
    players.forEach((v) => {
      v.playbackRate = speed
      if (!playing) v.pause()
      else if (!v.ended) v.play().catch(() => setPlay(false))
    })
    if (!playing || !players.length) return
    const tick = window.setInterval(() => {
      const master = players.reduce((a, b) => (a.duration > b.duration ? a : b))
      setClock(Math.min(duration, master.currentTime))
      players.forEach((v) => {
        if (!v.ended && Math.abs(v.currentTime - master.currentTime) > 0.12)
          v.currentTime = master.currentTime
      })
      if (master.ended) setPlay(false)
    }, 70)
    return () => window.clearInterval(tick)
  }, [playing, speed, key, duration])
  const step = Math.round(clock * fps),
    playable = !!duration && !live
  return (
    <div className="viewer">
      <div className="task row">
        <div>
          <div className="line wrap">
            <span className="tag">
              {benchLabel[job.benchmark]} · {suiteName[suite]}
            </span>
            {live && ranks.length > 1 && (
              <select aria-label="直播通道" value={channelRank} onChange={(e) => setRank(e.target.value)}>
                {ranks.map((r) => <option key={r} value={r}>GPU {r}</option>)}
              </select>
            )}
            <small>
              {task}　/　回合 {(ref?.trial || 0) + 1}　/　种子 {ref?.scene_seed ?? job.seed}
            </small>
            {job.render_size && (
              <small>渲染 {job.render_size}² · 控制 {fps} Hz · 回放 {fps / (job.video_stride || 1)} 帧/秒</small>
            )}
          </div>
          <h3>{ref?.instruction || info.labels[task] || task}</h3>
        </div>
        <div className="count">
          <div className="row">
            <small>{job.rate ? job.rate + ' 回合/秒' : '评测进度'}</small>
            <b>
              {job.done} / {job.total}
            </b>
          </div>
          <progress max={job.total} value={job.done} />
        </div>
      </div>
      <div className={'players ' + (arms.length === 1 ? 'solo' : '')}>
        {arms.map((arm, i) => {
          const ep = eps[i],
            stat = report?.models[arm]
          const channel = Object.entries(job.live || {}).find(([k, r]) => k.endsWith(arm) && match(r))
          const streaming = live && channel && !ep
          return (
            <article key={arm}>
              <div className="row playerheading">
                <div className="line">
                  <b className={'arm ' + arm}>{arm}</b>
                  <strong>{title(job.checkpoints[i])}</strong>
                </div>
                {ep ? (
                  <span className={'label ' + (ep.success ? 'ok' : 'miss')}>
                    {ep.success ? '任务成功' : '未成功'}
                  </span>
                ) : streaming ? (
                  <span className="line ok">
                    <Radio size={14} />
                    直播
                  </span>
                ) : (
                  <small>等待仿真</small>
                )}
              </div>
              <div className={'video ' + job.benchmark}>
                {ep ? (
                  <video
                    key={ep.id}
                    src={url(ep.id, 'stream')}
                    preload="auto"
                    playsInline
                    muted
                    ref={(v) => {
                      vids.current[i] = v
                    }}
                    onClick={() => playable && setPlay(!playing)}
                  />
                ) : streaming ? (
                  <img
                    src={'/api/live/' + job.id + '/' + arm + '?rank=' + channel[0].split('-')[0]}
                    alt="实时画面"
                  />
                ) : (
                  <>
                    <img
                      className="dim"
                      src={'/api/preview/' + job.benchmark + '?task=' + encodeURIComponent(task)}
                      alt="训练集示范首帧"
                    />
                    <span className="watermark">
                      <Video size={17} />
                      训练集示范首帧
                    </span>
                  </>
                )}
                {ep && (
                  <>
                    <span className="osd">
                      {Math.min(step, ep.steps)} / {ep.steps} 步
                    </span>
                    <button
                      className="expand"
                      aria-label="全屏回放"
                      onClick={() => vids.current[i]?.requestFullscreen()}
                    >
                      <Maximize size={15} />
                    </button>
                  </>
                )}
                {streaming && (
                  <span className="osd">
                    {channel[1].step} / {channel[1].limit} 步
                  </span>
                )}
              </div>
              <div className="playerstats">
                {[
                  [job.state === 'completed' ? '任务成功率' : '已测任务成功率', pct(stat?.success)],
                  ['P50 延迟', stat?.p50 ? num(stat.p50, 0) + ' ms' : '—'],
                  ['P95 延迟', stat?.p95 ? num(stat.p95, 0) + ' ms' : '—'],
                ].map(([k, v]) => (
                  <div key={k}>
                    <small>{k}</small>
                    <b>{v}</b>
                  </div>
                ))}
              </div>
              {trace && ep && <TraceChart ep={ep} step={step} />}
            </article>
          )
        })}
      </div>
      {playable ? (
        <div className="controls line">
          <button
            className="play"
            aria-label={playing ? '暂停' : '同步播放'}
            onClick={() => {
              if (clock >= duration) seek(0)
              setPlay(!playing)
            }}
          >
            {playing ? <Pause /> : <Play />}
          </button>
          <button className="icon" aria-label="回到起点" onClick={() => seek(0)}>
            <RotateCcw />
          </button>
          <button
            className="icon"
            aria-label="下一个控制步" title="前进一个控制步，视频按录制帧率更新"
            onClick={() => {
              setPlay(false)
              seek(Math.min(duration, clock + 1 / fps))
            }}
          >
            <StepForward />
          </button>
          <input
            aria-label="同步进度"
            type="range"
            step={1 / fps}
            min={0}
            max={duration}
            value={clock}
            onChange={(e) => seek(+e.target.value)}
          />
          <span className="mono">
            {num(clock, 1)} / {num(duration, 1)} s
          </span>
          <select aria-label="回放速度" value={speed} onChange={(e) => setSpeed(+e.target.value)}>
            {[0.25, 0.5, 1, 1.5, 2].map((n) => (
              <option key={n} value={n}>
                {n}×
              </option>
            ))}
          </select>
        </div>
      ) : (
        <div className="controls line">
          {job.current || '等待调度'}
          {job.state === 'queued' && ' · 训练将在下个断点释放 GPU'}
        </div>
      )}
    </div>
  )
}
