export type Bench = 'libero' | 'robotwin'
export type Suite = {
  suites: string[]
  tasks: string[]
  labels: Record<string, string>
  missing: string[]
  protocol: { full_trials: number }
  fps: number
}
export type Catalog = { benchmarks: Record<Bench, Suite>; gpu_count: number; dev_trials: number }
export type Model = {
  id: string
  experiment: string
  benchmark: Bench
  variant: string
  percent: number
  stage: number
  seed: number
  step: number
  smoke: boolean
  manifest: string
  created: number
}
export type Episode = {
  id: string
  job: string
  arm: string
  suite: string
  task: string
  trial: number
  scene_seed: number
  instruction: string
  success: boolean
  steps: number
  step: number
  limit: number
  latency: number[]
  fps: number
  roughness: number
}
export type Job = {
  id: string
  benchmark: Bench
  checkpoints: string[]
  cases: string[][]
  trials: number
  seed: number
  instruction: string
  total: number
  done: number
  preset: string
  state: string
  error: string
  current: string
  created: number
  live?: Record<string, Episode>
}
export type Pair = {
  count: number
  gain: number | null
  ci: (number | null)[]
  p95_ratio?: number
  meets_targets?: boolean
}
export type Report = {
  paired: Pair
  models: Record<string, { success: number; ci: number[]; p95: number; p50: number; roughness?: number }>
  tasks: { arm: string; suite: string; task: string; success: number; n: number }[]
  suites: Record<string, Pair>
  gpu_hours?: number
}
export type Metric = {
  step: number
  total: number
  stage: number
  epoch: number
  lr: number
  grad_norm: number
  peak_gb: number
  samples_s: number
  action_fm: number
  video_fm?: number
  bridge_grad?: number
  head_cosine?: number
  static_rate?: number
  semantic_score?: number
  semantic_loss?: number
  semantic_active?: number
  outlier_rate?: number
  validation?: {
    action_mae: number
    gate?: { passed: boolean; action_win: { rate: number }; prompt_win: { rate: number } }
  }
}
export type Run = {
  id: string
  protocol?: string
  manifest?: string
  batch?: number
  micro?: number
  workers?: number
  gpus?: number
  zero?: boolean
  cache?: boolean
  semantic_gate?: boolean
  semantic_check?: { step: number; rate: number | null; passed: boolean; n: number; tasks: number }
  status?: { state: string }
  benchmark: Bench
  seed: number
  variant: string
  smoke: boolean
  latest?: Metric
  gpu_hours?: number
  progress?: { next_eval: number; global_step?: number }
}
export type Snapshot = {
  jobs: Job[]
  runs: Run[]
  models: Model[]
  active?: { state: string; experiment: string }
}
export const benchLabel = { libero: 'LIBERO', robotwin: 'RoboTwin' }
export const suiteName: Record<string, string> = {
  libero_spatial: 'Spatial',
  libero_object: 'Object',
  libero_goal: 'Goal',
  libero_10: 'Long',
  demo_clean: 'Clean',
  demo_randomized: 'Randomized',
}
export const status: Record<string, string> = {
  completed: '已完成',
  running: '运行中',
  queued: '排队中',
  failed: '出错',
  cancelled: '已取消',
  training: '训练中',
  paused: '已暂停',
  gate_failed: '未通过验证',
  smoke_completed: '冒烟完成',
  evaluating: '评测中',
  interrupted: '已中断',
  window: '评测窗口',
}
export const pct = (x?: number | null) => (x == null ? '—' : (100 * x).toFixed(1) + '%')
export const num = (x?: number | null, n = 2) => (x == null ? '—' : x.toFixed(n))
export const time = (x: number) =>
  new Date(x * 1000).toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  })
export const title = (id: string) => id.replace(/-s([12])-0*(\d+)$/, ' · S$1 / $2')
export const url = (id: string, route: string) => '/api/episodes/' + id + '/' + route
export async function api<T>(path: string, data?: unknown): Promise<T> {
  const res = await fetch(
    '/api/' + path,
    data === undefined
      ? {}
      : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) },
  )
  const value = await res.json()
  if (!res.ok) throw new Error(typeof value.detail === 'string' ? value.detail : JSON.stringify(value.detail))
  return value
}
