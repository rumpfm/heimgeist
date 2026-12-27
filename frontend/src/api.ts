// Typed client for the Heimgeist backend (see backend/src/heimgeist/api/app.py).

export type Level = 'error' | 'warning' | 'info' | 'tip'

export interface Finding {
  level: Level
  message: string
  params: string[]
  fix: Record<string, unknown> | null
}

export interface Recommendation {
  param: string
  value: unknown
  reason: string
}

export interface Metric {
  key: string
  label: string
  value: number | string
  unit: string | null
  help: string | null
  formula?: string | null
}

export interface FieldSchema {
  title?: string
  description?: string
  type?: 'string' | 'integer' | 'number' | 'boolean' | 'null' | 'array'
  enum?: string[]
  items?: FieldSchema
  anyOf?: FieldSchema[]
  default?: unknown
  minimum?: number
  maximum?: number
  'x-group'?: string
  'x-advanced'?: boolean
  'x-visible-if'?: Record<string, unknown[]>
  'x-unit'?: string
  'x-tasks'?: string[]
  'x-kinds'?: string[]
  'x-accept'?: string
  'x-widget'?: 'files' | 'cards' | 'alternative' | 'checklist'
}

export interface Option {
  value: unknown
  label: string
  hint: string | null
  default?: boolean
  description?: string | null
  example?: string | null
  resolved?: unknown // the automatic choice of a number: the value it stands for
  why?: string | null // the automatic choice: why it is picked (shown behind the field's "?")
}

export interface SubstepState {
  id: string
  title: string
  summary: string
  help: string
  fields: string[]
  final: boolean
  errors: number
  warnings: number
  blocked: string | null
}

export interface Role {
  key: string
  label: string
  kind: string
  multiple: boolean
  optional: boolean
  help: string
}

export interface TaskInfo {
  id: string
  title: string
  summary: string
  examples: string[]
  roles: Role[]
  example_unit: string
}

export interface UploadedFile {
  name: string
  size: number
}

export interface ConfigSchema {
  properties: Record<string, FieldSchema>
}

export interface StepInfo {
  id: string
  title: string
  summary: string
  milestone: string
  implemented: boolean
  tasks: string[] | null
  kinds: string[] | null
  runnable: boolean
  run_label: string
  rerun_label: string | null // the button once results exist
  stale_warns: boolean // false: changing settings is routine, no warning colour
  stale_hint: string // what to do when the results no longer match the settings
  summary_page: boolean // its results are a summary page among its files, not on the step page
  monitored: boolean // its results and live progress are in the Training Monitor
  cancel_label: string
  config_schema: ConfigSchema | null
}

export interface Job {
  id: string
  project_id: string
  step_id: string
  status: 'running' | 'done' | 'failed' | 'cancelled'
  progress: number | null
  message: string
  error: string | null
  live: Panel[] | null // result panels while the job runs
  started_at: string
  finished_at: string | null
}

export interface RunState {
  status: 'none' | 'fresh' | 'stale'
  reason: string | null
  finished_at: string | null
  duration_s: number | null
  job: Job | null
}

export interface Panel {
  type: string
  title: string
  help: string | null
  data: Record<string, unknown>
  substep?: string | null
}

export type Phase = 'pretraining' | 'annealing' | 'sft'

export interface Project {
  id: string
  name: string
  task: { type: string }
  kind: 'scratch' | 'finetune'
  based_on: string | null
  umbrella: string | null // the project (in the app's words) this run belongs to
  phase: Phase | null
  trained: boolean
  created_at: string
  updated_at: string
}

/** What the app calls a project: a goal, reached through runs of three phases. */
export interface Umbrella {
  id: string
  name: string
  goal: string
  description: string
  created_at: string
  updated_at: string
}

export interface UmbrellaSummary {
  umbrella: Umbrella
  runs: Record<Phase, number>
  checkpoints: Record<Phase, number>
  storage: number // bytes on disk, all runs together
}

export interface CheckpointRef { run: string; version: string | null }

export interface Checkpoint {
  id: string
  number: number
  name: string
  label: string
  description: string
  kind: 'final' | 'epoch' | 'stopped' | null
  epoch: number | null
  epochs: number | null
  step: number | null
  steps: number | null
  kept_step?: number | null // Keep the best set the weights back to this step's measurement
  tokens_seen: number | null
  valid_loss: number | null
  results: { loss?: number; bits_per_char?: number; split?: string }
  created_at: string
  trained_at: string | null
  duration_s: number | null
  current: boolean
  size: number // bytes of its saved folder
  config?: string | null // the model in one line: layers, width, heads, vocabulary, context
  from: CheckpointRef | null
  data: {
    files: { name: string; size: number | null }[]
    train_tokens: number | null
    available: {
      lines: Record<string, number>
      shape: string | null
      words: number | null
      characters: number | null
      read: number | null
    } | null
  }
  model: {
    params: number | null
    trainable: number | null
    vocab_size: number | null
    d_model: number | null
    n_layers: number | null
    n_heads: number | null
    context: number | null
    tokenizer: string | null
    specials: string[]
    training: {
      learning_rate: number | null
      schedule: string | null
      min_lr_ratio: number | null
      warmup_steps: number | null
      batch_size: number | null
      accumulation: number | null
      seq_len: number | null
      optimizer: string | null
      replay_fraction: number | null
      precision: string | null
    }
    method: string | null
    train_tokens: number | null
    valid_tokens: number | null
  } | null
}

export interface Run {
  id: string
  name: string
  phase: Phase
  kind: Project['kind']
  created_at: string
  updated_at: string
  start: CheckpointRef | null
  base_name: string | null
  checkpoints: Checkpoint[] // newest first
  storage: RunStorage
  tokenizer: RunTokenizer | null // as its Tokenizer step built it; null before
}

export interface RunTokenizer {
  algorithm: string | null
  vocab_size: number | null
  tokenizers: number // one per group of fields
  lowercase: boolean | null
  chars_per_token: number | null
}

/** Bytes a run takes on disk: saved checkpoints, copies of the uploads, what the steps produced, settings. */
export interface RunStorage { total: number; checkpoints: number; uploads: number; steps: number; other: number }

export interface UmbrellaDetail { umbrella: Umbrella; runs: Run[] }

/** A saved checkpoint to chat with (backend core/chat.py). */
export interface ChatCheckpoint {
  project: string; project_name: string; run: string; run_name: string; phase: Phase | null; phase_name: string
  version: string; number: number; label: string; trained_at: string | null; valid_loss: number | null
  conversation: boolean; context: number | null; params: number | null
}
/** The settings of an export (backend core/package.py). */
export interface ExportSettings {
  name: string; strategy: 'greedy' | 'temperature' | 'top_k' | 'top_p'
  temperature: number; top_k: number; top_p: number; precision: 'auto' | 'float32' | 'float16'
}
export interface ExportResult {
  path: string; bytes: number; parameters: number; precision: string; sample: string; conversation: boolean; files: string[]
}
/** A run that trains or has trained (backend api/app.py monitor_runs). */
export interface MonitorRun {
  run: string; run_name: string; project: string; project_name: string; phase: Phase | null
  status: 'running' | 'stopped' | 'done'; when: string | null
}
/** A reading of how the computer works (backend core/telemetry.py), in bytes and percent. */
export interface PerfReading {
  t: number; step: number; tokens_per_s: number | null
  rss?: number | null; device_mem?: number | null; gpu?: number | null; gpu_mem?: number | null; cpu?: number | null
}
export interface TrainHistory {
  points: { step: number; train: number; lr: number; grad_norm: number }[]
  evals: { step: number; train: number; valid: number }[]
  samples: { step: number; text: { prompt: string; continuation: string } }[]
  steps_done: number; tokens_seen: number; seconds: number; seconds_per_step: number
  stopped_early: boolean; diverged: boolean; best_step: number | null; restored_best: boolean
  resumed_from: number | null; checkpoint_step: number | null; checkpoint_time: number | null
  snapshots: number[]; perf?: PerfReading[]
}
/** What the Training Monitor shows of one run (backend api/app.py monitor_run). */
export interface MonitorState {
  run: string; run_name: string; phase: Phase | null; project: string | null
  status: 'running' | 'stopped' | 'done' | 'none'
  job: { id: string; status: string; progress: number | null; message: string; started_at: string; error: string | null } | null
  data: {
    history: TrainHistory; steps: number; tokens_per_step: number; device: string; device_label: string
    precision: string | null; batch_size: number; seq_len: number; learning_rate: number | null
    uniform: number | null; reference: number | null; conversation: boolean; awake: boolean
    device_memory: number | null; machine: string
    remote: { provider: string; gpu: string | null; price_per_hour: number | null; cost?: number | null } | null
  } | null
  system: { rss: number | null; gpu: number | null; gpu_mem: number | null }
  resume: { step: number; steps: number; saved_at: string } | null
  remote: RemoteRun | null
  checkpoints: { id: string; number: number; label: string; kind: string | null; step: number | null
    valid_loss: number | null; created_at: string; current: boolean; size: number }[]
}
/** A cloud machine a run trains on, while it exists (backend api/app.py remote_view). */
export interface RemoteRun {
  pod: string; gpu_name: string | null; price_per_hour: number | null; datacenter: string | null
  started: number | null; stop_at: string | null; terminated: boolean | null; cost_so_far: number | null
}
/** An entry of the Plug-ins section (backend remote/plugins.py summary). */
export interface PluginInfo { id: string; title: string; ready: boolean; tested: boolean }
/** Configure RunPod: settings, and whether each key is set (never the key). */
export interface RunPodSettings {
  storage_mode: 'volume' | 'direct'
  datacenter: string; volume_id: string; s3_user_id: string; image: string; image_digest: string
  tested_at: string | null; test_ok: boolean | null
  keys: { api_key: boolean; s3_secret: boolean }
  kept_in: string; missing: string[]; datacenters: string[]; default_image: string
}
export interface RunPodChange {
  storage_mode?: 'volume' | 'direct'
  datacenter?: string; volume_id?: string; s3_user_id?: string; image?: string
  api_key?: string; s3_secret?: string; accept_image?: boolean
}
export interface RunPodTest {
  gpu: { ok: boolean; message: string }; storage: { ok: boolean; message: string }; image: { ok: boolean; message: string; changed?: boolean }
}
export interface WorkerImage { image: string; tag: string; note: string; published: boolean }
export interface WorkerImages { images: WorkerImage[]; default: string; repository: string; version: string; error: string | null }
export interface RunPodAccount {
  balance: number | null; spend_per_hour: number | null; balance_source: string; billing_url: string; console_url: string
  volume: { id: string; name: string | null; size_gb: number | null; type: string | null; datacenter: string | null
    price_per_gb_month: number | null; per_month: number | null } | null
}
export interface RunPodPod {
  id: string; name: string; status: string; gpu: string | null; gpu_count: number; cost_per_hour: number | null
  datacenter: string | null; created_at: string | null; started_at: string | null; stop_at: string | null
  image: string | null; ours: boolean; gone: boolean; run?: string; run_name?: string; cost_so_far?: number | null
}
export interface RunPodVolume { id: string; name: string; size: number; dataCenter: string; type: string }
export interface VolumeFile {
  key: string; size: number; modified: string | null; run: string | null; run_name: string | null
  kind: 'input' | 'job' | 'upload' | 'other'
}

export interface ChatMessage { role: 'user' | 'assistant'; content: string }
export interface ChatSettings {
  mode: 'chat' | 'complete'; sampling: 'greedy' | 'temperature' | 'top_k' | 'top_p'
  temperature: number; top_k: number; top_p: number; max_tokens: number; seed: number | null
}

export interface RunFile {
  path: string; size: number; mtime: number; what: string
  view?: 'summary' | 'checkpoint' // not a file: a step's summary page, or a checkpoint's info page
  step?: string
  current?: boolean // in the checkpoint that is the run's current model
}

/** What is inside a file of a run (backend core/inspector.py); the fields depend on `kind`. */
export interface Inspection {
  kind: 'tensors' | 'tokenizer' | 'json' | 'jsonl' | 'arrays' | 'text' | 'binary'
  path: string
  absolute: string
  name: string
  size: number
  modified: string
  origin: string
  note?: string
  about: { what: string; more: string }
  [key: string]: unknown
}

export interface StepStatus {
  id: string
  implemented: boolean
  saved: boolean
  errors: number
  warnings: number
  run_status: RunState['status'] | null
}

export interface ProjectDetail {
  project: Project
  steps: StepStatus[]
  umbrella: Umbrella | null
}

export type Values = Record<string, unknown>

export interface StepEvaluation {
  step_id: string
  values: Values | null
  saved: boolean
  findings: Finding[]
  recommendations: Recommendation[]
  metrics: Metric[]
  defaults: Values | null
  options: Record<string, Option[]>
  disabled?: Record<string, string> // fields greyed out because current choices leave them unused, with the reason
  hidden?: string[] // fields not shown for this run: there is nothing to choose
  guide: Panel[]
  run: RunState | null
  report: Panel[]
  substeps: SubstepState[]
  reading?: Reading | null // background work the page waits for, e.g. a large file being read
  locked?: Record<string, string> // fields that define the model, fixed since the project's first training: why
  run_locked?: string | null // why the step cannot run again (the tokenizer, fixed with the model)
}

/** A saved version of a project's trained model: every training run, and snapshots from the epochs of long runs. */
export interface Version {
  id: string
  number: number
  name: string
  label: string // "v3 · <name>" or "v3 · <what it is>"
  description: string // e.g. "epoch 1 of 3 (step 400)"
  kind: 'final' | 'stopped' | 'epoch'
  created_at: string
  trained_at: string | null
  run: string | null
  step: number
  steps: number
  epoch: number | null
  epochs: number | null
  tokens_seen: number | null
  valid_loss: number | null
  base: string | null
  lineage: string[]
  data: { files?: (string | null)[]; train_tokens?: number } | null
  results: { loss?: number; bits_per_char?: number; split?: string; measured?: string }
  current: boolean
  config: string | null // the model in one line: layers, width, heads, vocabulary, context
}

/** What a checkpoint is, for its info page (GET /projects/{pid}/versions/{vid}/info). */
export interface CheckpointInfo {
  run: { id: string; name: string; phase: Phase | null }
  checkpoint: Checkpoint & { config: string | null; kept_step: number | null }
  settings: Record<string, unknown> // the training settings it was trained with
  siblings: { id: string; number: number; step: number | null; kind: string | null }[] // its training run's checkpoints
  curve: { points: { step: number; train: number; lr: number; grad_norm: number }[]; evals: { step: number; train: number; valid: number }[]
    uniform: number | null; steps: number; best_step: number | null } | null
  remote: { provider?: string; gpu?: string; price?: number } | null
}

/** For the file explorer: which step outputs are out of date, and each checkpoint's model in one line. */
export interface RunFit {
  outputs: Record<string, { status: 'fresh' | 'stale'; reason: string | null }>
  checkpoints: Record<string, { config: string | null }>
}

export interface Reading {
  message: string
  progress: number | null
}

export class ApiError extends Error {
  status: number
  detail: unknown
  constructor(status: number, detail: unknown) {
    super(typeof detail === 'string' ? detail : `Request failed (${status})`)
    this.status = status
    this.detail = detail
  }
}

async function request<T>(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const isForm = body instanceof FormData
  const res = await fetch(`/api${path}`, {
    method,
    headers: body === undefined || isForm ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : isForm ? body : JSON.stringify(body),
    signal,
  })
  // 204 has no body, even when the server labels it JSON.
  const data = res.status !== 204 && res.headers.get('content-type')?.includes('json') ? await res.json() : null
  if (!res.ok) throw new ApiError(res.status, data?.detail ?? res.statusText)
  return data as T
}

const enc = encodeURIComponent

/** POST a JSON body and hand each JSON line of the streamed answer to onItem as it arrives. */
async function postStream(url: string, body: unknown, onItem: (item: Record<string, unknown>) => void, signal?: AbortSignal) {
  const res = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body), signal })
  if (!res.ok || !res.body) {
    const data = res.headers.get('content-type')?.includes('json') ? await res.json() : null
    const detail = data?.detail
    throw new ApiError(res.status, typeof detail === 'string' ? detail : Array.isArray(detail) ? detail[0]?.msg : res.statusText)
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += value
    const lines = buffer.split('\n')
    buffer = lines.pop() ?? ''
    for (const line of lines) if (line.trim()) onItem(JSON.parse(line))
  }
  if (buffer.trim()) onItem(JSON.parse(buffer))
  }


export const api = {
  steps: () => request<StepInfo[]>('GET', '/steps'),
  tasks: () => request<TaskInfo[]>('GET', '/tasks'),
  projects: () => request<Project[]>('GET', '/projects'),
  umbrellas: () => request<UmbrellaSummary[]>('GET', '/umbrellas'),
  umbrella: (uid: string) => request<UmbrellaDetail>('GET', `/umbrellas/${enc(uid)}`),
  createUmbrella: (body: { name: string; goal: string; description: string }) =>
    request<Umbrella>('POST', '/umbrellas', body),
  changeUmbrella: (uid: string, body: Partial<Pick<Umbrella, 'name' | 'goal' | 'description'>>) =>
    request<Umbrella>('PATCH', `/umbrellas/${enc(uid)}`, body),
  deleteUmbrella: (uid: string) => request<null>('DELETE', `/umbrellas/${enc(uid)}`),
  createRun: (uid: string, phase: Phase, start?: CheckpointRef, name?: string) =>
    request<Project>('POST', `/umbrellas/${enc(uid)}/runs`, { phase, start, name }),
  files: (pid: string) => request<RunFile[]>('GET', `/projects/${enc(pid)}/files`),
  fit: (pid: string) => request<RunFit>('GET', `/projects/${enc(pid)}/fit`),
  inspect: (pid: string, path: string, params: Record<string, string | number> = {}) =>
    request<Inspection>('GET', `/projects/${enc(pid)}/inspect?` +
      new URLSearchParams([['path', path], ...Object.entries(params).map(([k, v]) => [k, String(v)])])),
  revealFile: (pid: string, path: string) =>
    request<{ ok: boolean }>('POST', `/projects/${enc(pid)}/inspect/reveal`, { path }),
  changeRun: (pid: string, body: { name?: string; phase?: Phase }) =>
    request<Project>('PATCH', `/projects/${enc(pid)}`, body),
  createProject: (name: string, task: string, kind: Project['kind'] = 'scratch') =>
    request<Project>('POST', '/projects', { name, task, kind }),
  versions: (pid: string) => request<Version[]>('GET', `/projects/${enc(pid)}/versions`),
  renameVersion: (pid: string, vid: string, name: string) =>
    request<Version>('PATCH', `/projects/${enc(pid)}/versions/${enc(vid)}`, { name }),
  deleteVersion: (pid: string, vid: string) => request<null>('DELETE', `/projects/${enc(pid)}/versions/${enc(vid)}`),
  exportVersion: (pid: string, vid: string, body: ExportSettings) =>
    request<ExportResult>('POST', `/projects/${enc(pid)}/versions/${enc(vid)}/export`, body),
  reveal: (path: string) => request<{ ok: boolean }>('POST', '/reveal', { path }),
  restoreVersion: (pid: string, vid: string) =>
    request<Version>('POST', `/projects/${enc(pid)}/versions/${enc(vid)}/restore`),
  deleteProject: (pid: string) => request<null>('DELETE', `/projects/${enc(pid)}`),
  upload: (pid: string, files: File[]) => {
    const form = new FormData()
    files.forEach((f) => form.append('files', f, f.name))
    return request<UploadedFile[]>('POST', `/projects/${enc(pid)}/uploads`, form)
  },
  deleteUpload: (pid: string, name: string) => request<null>('DELETE', `/projects/${enc(pid)}/uploads/${enc(name)}`),
  project: (pid: string) => request<ProjectDetail>('GET', `/projects/${enc(pid)}`),
  /** A new project from a run's settings with a change to its locked model settings; returns its run. */
  forkRun: (pid: string, body: { name: string; step: string; values: Values }) =>
    request<Project>('POST', `/projects/${enc(pid)}/fork`, body),
  stepState: (pid: string, sid: string) => request<StepEvaluation>('GET', `/projects/${enc(pid)}/steps/${enc(sid)}`),
  /** Live feedback for the form values; with `save`, valid values are saved as well. */
  evaluate: (pid: string, sid: string, values: Values, save: boolean, signal?: AbortSignal) =>
    request<StepEvaluation>('POST', `/projects/${enc(pid)}/steps/${enc(sid)}/evaluate`, { values, save }, signal),
  run: (pid: string, sid: string, values: Values) =>
    request<Job>('POST', `/projects/${enc(pid)}/steps/${enc(sid)}/run`, { values }),
  job: (jid: string) => request<Job>('GET', `/jobs/${enc(jid)}`),
  cancel: (jid: string) => request<Job>('POST', `/jobs/${enc(jid)}/cancel`),
  /** A live question to a step's output. */
  query: <T>(pid: string, sid: string, name: string, params: Record<string, string | number>, signal?: AbortSignal) =>
    request<T>('GET', `/projects/${enc(pid)}/steps/${enc(sid)}/query/${enc(name)}?` +
      new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)])), undefined, signal),
  versionInfo: (pid: string, vid: string) => request<CheckpointInfo>('GET', `/projects/${enc(pid)}/versions/${enc(vid)}/info`),
  /** Run code in a fresh python3 process; its output is handed to onItem as it is printed. Aborting ends it. */
  runPython: (code: string, onItem: (item: Record<string, unknown>) => void, signal?: AbortSignal) =>
    postStream('/api/python/run', { code }, onItem, signal),
  stopPython: (runId: string) => request<{ stopped: boolean }>('POST', `/python/stop/${enc(runId)}`),
  monitorRuns: () => request<MonitorRun[]>('GET', '/monitor'),
  monitor: (run: string) => request<MonitorState>('GET', `/monitor/${enc(run)}`),
  /** End the run's cloud machine now, without waiting for it to save. */
  terminateRun: (run: string) => request<{ terminated: boolean }>('POST', `/monitor/${enc(run)}/terminate`),
  plugins: () => request<PluginInfo[]>('GET', '/plugins'),
  runpod: () => request<RunPodSettings>('GET', '/plugins/runpod'),
  changeRunpod: (body: RunPodChange) => request<RunPodSettings>('PUT', '/plugins/runpod', body),
  testRunpod: () => request<{ result: RunPodTest; settings: RunPodSettings }>('POST', '/plugins/runpod/test'),
  runpodImages: () => request<WorkerImages>('GET', '/plugins/runpod/images'),
  runpodVolumes: () => request<RunPodVolume[]>('GET', '/plugins/runpod/volumes'),
  runpodAccount: () => request<RunPodAccount>('GET', '/plugins/runpod/account'),
  runpodPods: () => request<RunPodPod[]>('GET', '/plugins/runpod/pods'),
  terminatePod: (id: string) => request<null>('DELETE', `/plugins/runpod/pods/${enc(id)}`),
  openRunpod: (page: 'billing' | 'console') => request<{ opened: boolean }>('POST', `/plugins/runpod/open/${page}`),
  volumeFiles: () => request<{ files: VolumeFile[]; bytes: number }>('GET', '/plugins/runpod/files'),
  deleteVolumeFile: (key: string) => request<null>('DELETE', `/plugins/runpod/files?${new URLSearchParams({ key })}`),
  pushFiles: (files: File[]) => {
    const form = new FormData()
    files.forEach((f) => form.append('files', f, f.name))
    return request<Job>('POST', '/plugins/runpod/files', form)
  },
  pushRun: (run: string) => request<Job>('POST', `/plugins/runpod/push/${enc(run)}`),
  chatCheckpoints: () => request<ChatCheckpoint[]>('GET', '/chat/checkpoints'),
  /** The model's answer, handed to onItem piece by piece as it is written. */
  chat: (body: { run: string; version: string; messages: ChatMessage[] } & ChatSettings,
    onItem: (item: Record<string, unknown>) => void, signal?: AbortSignal) => postStream('/api/chat', body, onItem, signal),
  /** Read a stream of JSON objects (one per line) and hand each to onItem as it arrives. */
  stream: async (pid: string, sid: string, name: string, params: Record<string, string | number>,
    onItem: (item: Record<string, unknown>) => void, signal?: AbortSignal) => {
    const res = await fetch(`/api/projects/${enc(pid)}/steps/${enc(sid)}/stream/${enc(name)}?` +
      new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)])), { signal })
    if (!res.ok || !res.body) {
      // 204 has no body, even when the server labels it JSON.
  const data = res.status !== 204 && res.headers.get('content-type')?.includes('json') ? await res.json() : null
      throw new ApiError(res.status, data?.detail ?? res.statusText)
    }
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
    let buffer = ''
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += value
      const lines = buffer.split('\n')
      buffer = lines.pop() ?? ''
      for (const line of lines) if (line.trim()) onItem(JSON.parse(line))
    }
    if (buffer.trim()) onItem(JSON.parse(buffer))
  },
  discardOutput: (pid: string, sid: string) => request<string[]>('DELETE', `/projects/${enc(pid)}/steps/${enc(sid)}/output`),
  action: <T>(pid: string, sid: string, name: string, body: Record<string, unknown> = {}) =>
    request<T>('POST', `/projects/${enc(pid)}/steps/${enc(sid)}/action/${enc(name)}`, body),
  fileUrl: (pid: string, sid: string, name: string) => `/api/projects/${enc(pid)}/steps/${enc(sid)}/files/${enc(name)}`,
}
