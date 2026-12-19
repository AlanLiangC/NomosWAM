import { useEffect, useState } from 'react'
import { api, status } from './types'

const labels = { full: '完整方法', no_align: '关闭语义损失', zero_margin: '零容差' }

type Cell = {
  name: string
  arm: keyof typeof labels
  seed: number
  weight: number
  tolerance: number
  state: string
  step?: number
  steps?: number
  job?: string
  done?: number
  total?: number
  wins?: number
}
type Contrast = {
  full_only: number
  control_only: number
  gain_pp: number
  task_ci_pp: number[]
  crossed_ci_pp: number[]
}
type Study = {
  cells: Cell[]
  eval_seed: number
  contrasts?: Record<'no_align' | 'zero_margin', Contrast>
}
const points = (n: number) => (n > 0 ? '+' : '') + n.toFixed(2)
const interval = (arr: number[]) => arr.map(points).join(' 至 ')

export function Ablation() {
  const [study, set] = useState<Study>()
  const [error, fail] = useState('')
  useEffect(() => {
    let active = true
    async function refresh() {
      try {
        const result = await api<Study>('ablations/libero')
        if (active) {
          set(result)
          fail('')
        }
      } catch (e) {
        if (active) fail(String(e))
      }
    }
    refresh()
    const timer = window.setInterval(refresh, 15000)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [])
  if (!study) return <p className="panel">{error || '读取实验记录…'}</p>
  const complete = study.cells.filter(c => c.wins != null).length
  return (
    <>
      {error && <div className="notice">{error}</div>}
      <section className="panel lab">
        <div className="row wrap">
          <h2>LIBERO · 语义纠正与容差</h2>
          <em>评测完成 {complete} / {study.cells.length}</em>
        </div>
        <p>每组训练 50 轮，固定最后一步 EMA。评测种子 {study.eval_seed}，四套 40 项任务各 50 个相同开局。关闭语义损失时保留评分计算，零容差时只要落后示范就会受到纠正。</p>
        {study.contrasts ? (
          <>
            <h3>完整方法减去对照 · 百分点</h3>
            <div className="table">
              <table>
                <thead><tr>
                  <th>对照</th><th>成功率差</th><th>完整方法独赢</th><th>对照独赢</th>
                  <th>95% 区间 · 任务</th><th>95% 区间 · 任务与种子</th>
                </tr></thead>
                <tbody>
                  {(['no_align', 'zero_margin'] as const).map(key => {
                    const d = study.contrasts![key]
                    return <tr key={key}>
                      <td>{labels[key]}</td><td><b>{points(d.gain_pp)}</b></td>
                      <td>{d.full_only}</td><td>{d.control_only}</td>
                      <td>{interval(d.task_ci_pp)}</td><td>{interval(d.crossed_ci_pp)}</td>
                    </tr>
                  })}
                </tbody>
              </table>
            </div>
            <p>主对照为关闭语义损失。每项对比含 3 个训练种子的 6,000 对结果，开局跨种子共享。</p>
          </>
        ) : <small>所有实验跑齐并通过逐局配对核验后，这里会显示成功率差与区间。</small>}
      </section>
      <section className="panel">
        <h2>训练和评测记录</h2>
        <div className="table">
          <table>
            <thead><tr>
              <th>训练种子</th><th>条件</th><th>权重</th><th>容差</th><th>训练步数</th>
              <th>评测回合</th><th>状态</th><th>成功率</th><th>回放</th>
            </tr></thead>
            <tbody>
              {study.cells.map(c => <tr key={c.name} className={['running','training'].includes(c.state) ? 'current' : ''}>
                <td>{c.seed}</td><td>{labels[c.arm]}</td><td>{c.weight}</td><td>{c.tolerance}</td>
                <td>{c.steps ? <a href={'?view=training&run=' + encodeURIComponent(c.name)}>{c.step} / {c.steps}</a> : '—'}</td>
                <td>{c.job ? <a href={'?view=report&job=' + c.job}>{c.done} / {c.total}</a> : '—'}</td>
                <td>{c.state === 'pending' ? '待启动' : status[c.state] ?? c.state}</td>
                <td>{c.wins != null && c.total ? <b>{(100 * c.wins / c.total).toFixed(2)}%</b> : '—'}</td>
                <td>{c.job && <a href={'?view=' + (c.state === 'running' ? 'live' : 'traces') + '&job=' + c.job}>
                  {c.state === 'running' ? '直播' : '轨迹'}
                </a>}</td>
              </tr>)}
            </tbody>
          </table>
        </div>
        <small>点击训练步数查看曲线，点击评测回合查看分任务报告。每 15 秒更新。</small>
      </section>
    </>
  )
}
