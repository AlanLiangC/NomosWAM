export type Bench = 'libero' | 'robotwin'
export type Suite = {
  suites: string[]
  tasks: string[]
  labels: Record<string, string>
  missing: string[]
  protocol: { full_trials: number; render_size?: number; full_video_stride?: number }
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
  published?: number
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
  render_size?: number
  video_stride?: number
  rate?: number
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
  A?: number
  B?: number
  count: number
  gain: number | null
  ci: (number | null)[]
  p95_ratio?: number
  meets_targets?: boolean
}
type Count = { n: number; successes: number }
export type Report = {
  covered?: Count & { rounds: number; suites: Record<string, Count> }
  matched?: {
    matched_scenes: number
    excluded_scenes: number
    all_destinations: number
    triples: number
    mean_path_distance_threshold_m?: number
    distinct_successful_paths: number
    two_successes: number
    pairs: number
  }
  paired: Pair
  models: Record<string, { success: number; ci: number[]; p95: number; p50: number; roughness?: number; matched?: Report['matched'] }>
  tasks: { arm: string; suite: string; task: string; success: number; n: number }[]
  suites: Record<string, Pair>
  gpu_hours?: number
}
export function suiteResults(report: Report | undefined, suite: string, arm = 'A') {
  const rows = (report?.tasks ?? []).filter((r) => r.suite === suite && r.arm === arm)
  const n = rows.reduce((sum, row) => sum + row.n, 0)
  const wins = rows.reduce((sum, row) => sum + Math.round(row.success * row.n), 0)
  return n ? `${pct(wins / n)} · ${wins}/${n}` : '—'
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
  action_fm?: number
  action_loss?: number
  direction_loss?: number
  semantic_weight?: number
  world_loss?: number
  value_loss?: number
  endpoint_loss?: number
  achieved_fm?: number
  reached_fraction?: number
  reassigned_fraction?: number
  semantic_eligible?: number
  eligible_tasks?: number
  candidates?: number
  corrected_tasks?: number
  mixed_tasks?: number
  reference_score?: number
  candidate_score?: number
  sufficient_fraction?: number
  partial_fraction?: number
  sim_success?: number
  sim_failure?: number
  eta_s?: number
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
  tolerance?: number
  action_mode?: "absolute" | "relative"
  spacing?: number
  execution?: "chunk" | "overlap"
  episodes_per_task?: number
  full?: Record<string, string>
  status?: { state: string; job?: string }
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
export function selectedRun(runs: Run[], name: string, checkpoint?: string) {
  return runs.find((r) => r.id === name)
    ?? runs.find((r) => checkpoint?.startsWith(r.id + '-s'))
    ?? runs.find((r) => ['training', 'validating', 'evaluating'].includes(r.status?.state ?? ''))
    ?? runs.find((r) => r.protocol === 'robotwin-wam-v3' && r.full)
    ?? runs.find((r) => r.execution === 'overlap')
    ?? runs[0]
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
  trained: '训练完成',
  running: '运行中',
  queued: '排队中',
  failed: '出错',
  cancelled: '已取消',
  training: '训练中',
  paused: '已暂停',
  gate_failed: '未通过验证',
  smoke_completed: '冒烟完成',
  validating: '留出集验证中',
  evaluating: '评测中',
  interrupted: '已中断',
  window: '评测窗口',
}
export const pct = (x?: number | null) => (x == null ? '—' : (100 * x).toFixed(2).replace(/0$/, '') + '%')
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
