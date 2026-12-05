import { promises as fs } from "node:fs"
import { homedir } from "node:os"
import { basename, dirname, extname, isAbsolute, join, resolve } from "node:path"
import { AcpConnection } from "./acp/connection"
import {
  AcpAbortError,
  AcpRpcError,
  AcpTimeoutError,
  flattenConfigOptions,
  modeConfigOption,
  modelConfigOption,
  thoughtLevelConfigOption,
} from "./acp/protocol"
import type {
  AvailableCommand,
  ContentBlock,
  ElicitationRequest,
  ElicitationResponse,
  InitializeResult,
  ModelOption,
  PermissionOutcome,
  PermissionRequest,
  PlanEntry,
  PromptResult,
  SessionConfigOption,
} from "./acp/protocol"
import type { AcpAgentConfig, AcpConfig } from "./config"
import { SessionStore } from "./store"

export interface PromptImage {
  data: string
  mimeType: string
}

export interface PromptAudio {
  data: string
  mimeType: string
}

export interface PromptDocument {
  name: string
  mimeType: string
  text?: string
  uri?: string
}

export interface PromptInput {
  prompt: string
  /** Full conversation replay prompt used automatically if session resume fails and a fresh session is created. */
  fallbackPrompt?: string
  session: string
  cwd: string
  files?: string[]
  images?: PromptImage[]
  /** Audio attachments to send via ACP `audio` content blocks when advertised. */
  audio?: PromptAudio[]
  /** Text/document attachments to send via ACP `resource` or `resource_link` blocks. */
  documents?: PromptDocument[]
  /** Images matching `fallbackPrompt`, used if session resume falls back to a fresh session. */
  fallbackImages?: PromptImage[]
  fallbackAudio?: PromptAudio[]
  fallbackDocuments?: PromptDocument[]
  timeout?: number
  newSession?: boolean
  /** Whether to persist this session ID on disk for resume across reloads (default true). */
  persist?: boolean
  /** ACP model value to select for this session before prompting. */
  model?: string
  /** ACP thinking / effort level value to select for this session before prompting. */
  thoughtLevel?: string
  /** ACP session mode value to select for this session before prompting. */
  mode?: string
  /** When true and a turn is already running on this session, try sending a mid-turn steer prompt instead of queueing or cancelling. */
  steer?: boolean
  signal?: AbortSignal
  permission: (request: PermissionRequest) => Promise<PermissionOutcome>
  elicitation?: (request: ElicitationRequest) => Promise<ElicitationResponse>
  onEvent?: (event: PromptEvent) => void
}

export interface ChildSessionRef {
  id: string
  parentId?: string
  depth?: number
  title?: string
  description?: string
}

export type PromptEvent =
  | { type: "text"; text: string; childSession?: ChildSessionRef }
  | { type: "thought"; text: string; childSession?: ChildSessionRef }
  | {
      type: "tool"
      id: string
      title: string
      status: string
      kind?: string
      rawInput?: unknown
      rawOutput?: unknown
      content?: unknown
      locations?: Array<{ path: string; line?: number | null }>
      childSession?: ChildSessionRef
    }
  | {
      type: "plan"
      planId: string
      entries?: PlanEntry[]
      markdown?: string
      removed?: boolean
      childSession?: ChildSessionRef
    }
  | {
      type: "subagent_state"
      childSession: ChildSessionRef
      status: "running" | "idle" | "error" | "cancelled"
      stopReason?: string
    }
  | { type: "queue"; position: number }

export interface PromptOutcome {
  agent: string
  session: string
  sessionId: string
  text: string
  thought?: string
  stopReason: string
  toolCalls: PromptResult["toolCalls"]
  usage?: PromptResult["usage"]
  durationMs: number
  model?: string
  thoughtLevel?: string
  mode?: string
  agentInfo?: InitializeResult["agentInfo"]
}

export interface SessionSummary {
  agent: string
  label: string
  sessionId: string
  cwd: string
  turns: number
  createdAt: string
  model?: string
  thoughtLevel?: string
  mode?: string
}

export interface AgentSummary {
  name: string
  command: string
  status: AgentStatus
  agentInfo?: InitializeResult["agentInfo"]
  authMethods?: InitializeResult["authMethods"]
  sessions: number
  permission: string
  model?: string
  thoughtLevel?: string
  mode?: string
  modelCount: number
  thoughtLevelCount: number
  modeCount: number
  lastError?: string
}

export type AgentStatus = "idle" | "starting" | "ready" | "failed"

interface SessionState {
  sessionId: string
  cwd: string
  turns: number
  createdAt: string
  lastUsedAt: number
  model?: string
  thoughtLevel?: string
  mode?: string
}

interface UnsolicitedInbox {
  events: PromptEvent[]
  usage?: PromptResult["usage"]
  lastEventAt: number
  settled: boolean
  wakeNotified: boolean
  wakeTimer?: ReturnType<typeof setTimeout>
  settleTimer?: ReturnType<typeof setTimeout>
  listeners: Set<(item: PromptEvent | { type: "settled"; usage?: PromptResult["usage"] }) => void>
  lastMessageId?: string
  emittedText: boolean
  lastThoughtMessageId?: string
  emittedThought: boolean
}

export interface AgentRegistryOptions {
  /** Mirrored OpenCode skills root passed via ACP `additionalDirectories` when supported. */
  skillsDir?: string
  /** Whether to advertise ACP `clientCapabilities.elicitation.form` on spawned connections. */
  advertiseElicitation?: boolean
  /** Invoked whenever an agent advertises an updated list of ACP slash commands. */
  onAvailableCommands?: (agent: string, commands: AvailableCommand[]) => void
  /** Invoked when an idle ACP session emits unsolicited background updates (e.g. a background subagent waking up). */
  onUnsolicitedUpdate?: (agent: string, sessionLabel: string) => void
}

export class AgentRegistry {
  readonly config: AcpConfig
  readonly sessionStore: SessionStore
  #agents = new Map<string, AgentRuntime>()
  #log: (level: "info" | "warn" | "error", message: string) => void
  #disposed = false
  #draining = false

  constructor(
    config: AcpConfig,
    log?: (level: "info" | "warn" | "error", message: string) => void,
    options?: AgentRegistryOptions,
  ) {
    this.config = config
    this.#log = log ?? (() => {})
    this.sessionStore = new SessionStore({
      path: config.sessionStorePath,
      ttlMs: config.sessionTtlMs ?? 0,
    })
    const globalSkillsEnabled = config.skills !== false
    for (const agent of config.agents) {
      const skillsEnabled = agent.skills ?? globalSkillsEnabled
      this.#agents.set(
        agent.name,
        new AgentRuntime(agent, config.timeout, this.#log, {
          maxTimeout: config.maxTimeout ?? 0,
          modelCacheTtlMs: config.modelCacheTtlMs ?? 0,
          maxSessions: config.maxSessions ?? 20,
          sessionStore: this.sessionStore,
          ...(skillsEnabled && options?.skillsDir ? { skillsDir: options.skillsDir } : {}),
          advertiseElicitation: options?.advertiseElicitation ?? config.elicitation ?? false,
          ...(options?.onAvailableCommands
            ? {
                onAvailableCommands: (commands: AvailableCommand[]) =>
                  options.onAvailableCommands!(agent.name, commands),
              }
            : {}),
          ...(options?.onUnsolicitedUpdate && config.unsolicitedWake !== false
            ? {
                onUnsolicitedUpdate: (sessionLabel: string) =>
                  options.onUnsolicitedUpdate!(agent.name, sessionLabel),
              }
            : {}),
        }),
      )
    }
  }

  get disposed(): boolean {
    return this.#disposed || (this.#draining && [...this.#agents.values()].every((agent) => agent.disposed))
  }

  get draining(): boolean {
    return this.#draining && !this.disposed
  }

  get defaultAgent(): string {
    return this.config.defaultAgent
  }

  get names(): string[] {
    return [...this.#agents.keys()]
  }

  resolve(name?: string): AgentRuntime {
    const requested = name?.trim() || this.config.defaultAgent
    const agent = this.#agents.get(requested)
    if (!agent) {
      throw new Error(`Unknown ACP agent "${requested}". Configured agents: ${this.names.join(", ")}`)
    }
    return agent
  }

  summaries(): AgentSummary[] {
    return [...this.#agents.values()].map((agent) => agent.summary())
  }

  sessions(agentName?: string): SessionSummary[] {
    const agents = agentName ? [this.resolve(agentName)] : [...this.#agents.values()]
    return agents.flatMap((agent) => agent.sessions())
  }

  /**
   * Gracefully wind down the registry on plugin reload: reject new turns,
   * dispose idle agents immediately, and let agents with in-flight turns finish
   * before disposing their ACP connections.
   */
  async drain(): Promise<void> {
    if (this.#disposed || this.#draining) return
    this.#draining = true
    await Promise.all([...this.#agents.values()].map((agent) => agent.drain()))
    if ([...this.#agents.values()].every((agent) => agent.disposed)) {
      this.#disposed = true
    }
  }

  async dispose(): Promise<void> {
    this.#disposed = true
    this.#draining = false
    await Promise.all([...this.#agents.values()].map((agent) => agent.dispose()))
  }
}

export class AgentRuntime {
  readonly name: string
  readonly #config: AcpAgentConfig
  readonly #timeout: number
  readonly #maxTimeout: number
  readonly #modelCacheTtlMs: number
  readonly #maxSessions: number
  readonly #sessionStore: SessionStore
  readonly #skillsDir?: string
  readonly #advertiseElicitation: boolean
  readonly #onAvailableCommands?: (commands: AvailableCommand[]) => void
  readonly #onUnsolicitedUpdate?: (sessionLabel: string) => void
  readonly #log: (level: "info" | "warn" | "error", message: string) => void
  #connection?: AcpConnection
  #connecting?: Promise<AcpConnection>
  #disposed = false
  #draining = false
  #inFlight = 0
  #exitCleanup?: () => void
  #status: AgentStatus = "idle"
  #lastError?: string
  #sessions = new Map<string, SessionState>()
  #sessionIdToLabel = new Map<string, string>()
  #childSessions = new Map<string, { parentSessionId: string; ref: ChildSessionRef }>()
  #unsolicited = new Map<string, UnsolicitedInbox>()
  #sessionQueues = new Map<string, { tail: Promise<unknown>; depth: number }>()
  #activeTurns = new Map<
    string,
    Set<{ label: string; sessionId: string; controller: AbortController; onEvent?: (event: PromptEvent) => void }>
  >()
  #permissions = new Map<string, (request: PermissionRequest) => Promise<PermissionOutcome>>()
  #elicitations = new Map<string, (request: ElicitationRequest) => Promise<ElicitationResponse>>()
  #availableCommands: AvailableCommand[] = []
  #modelOptions: ModelOption[] = []
  #modelConfigId?: string
  #currentModel?: string
  #thoughtLevelOptions: ModelOption[] = []
  #thoughtLevelsByModel = new Map<string, ModelOption[]>()
  #thoughtLevelConfigId?: string
  #currentThoughtLevel?: string
  #modeOptions: ModelOption[] = []
  #modeConfigId?: string
  #currentMode?: string
  #usesLegacyModes = false
  #modelDiscovery?: Promise<ModelOption[]>

  constructor(
    config: AcpAgentConfig,
    timeout: number,
    log: (level: "info" | "warn" | "error", message: string) => void,
    options?: {
      maxTimeout?: number
      modelCacheTtlMs?: number
      maxSessions?: number
      sessionStore?: SessionStore
      skillsDir?: string
      advertiseElicitation?: boolean
      onAvailableCommands?: (commands: AvailableCommand[]) => void
      onUnsolicitedUpdate?: (sessionLabel: string) => void
    },
  ) {
    this.name = config.name
    this.#config = config
    this.#timeout = timeout
    this.#maxTimeout = options?.maxTimeout ?? 0
    this.#modelCacheTtlMs = options?.modelCacheTtlMs ?? 0
    this.#maxSessions = options?.maxSessions ?? 20
    this.#sessionStore = options?.sessionStore ?? new SessionStore({ ttlMs: 0 })
    this.#skillsDir = options?.skillsDir
    this.#advertiseElicitation = options?.advertiseElicitation ?? false
    this.#onAvailableCommands = options?.onAvailableCommands
    this.#onUnsolicitedUpdate = options?.onUnsolicitedUpdate
    this.#log = log
  }

  get permission(): string {
    return this.#config.permission
  }

  get args(): readonly string[] {
    return this.#config.args
  }

  sessionIdFor(label: string): string | undefined {
    return this.#sessions.get(label)?.sessionId
  }

  get disposed(): boolean {
    return this.#disposed
  }

  get draining(): boolean {
    return this.#draining && !this.#disposed
  }

  get models(): ModelOption[] {
    return [...this.#modelOptions]
  }

  get defaultModel(): string | undefined {
    return this.#config.model ?? this.#currentModel
  }

  get thoughtLevels(): ModelOption[] {
    return [...this.#thoughtLevelOptions]
  }

  get defaultThoughtLevel(): string | undefined {
    return this.#config.thoughtLevel ?? this.#currentThoughtLevel
  }

  get modes(): ModelOption[] {
    return [...this.#modeOptions]
  }

  get defaultMode(): string | undefined {
    return this.#config.mode ?? this.#currentMode
  }

  get availableCommands(): AvailableCommand[] {
    return this.#availableCommands.map((cmd) => ({ ...cmd }))
  }

  peekTerminalOutput(
    terminalId: string,
  ): { output: string; truncated: boolean; exitStatus?: { exitCode?: number | null; signal?: string | null } } | undefined {
    return this.#connection?.peekTerminalOutput(terminalId)
  }

  /** Whether this session has buffered or live unsolicited updates emitted while idle. */
  hasUnsolicited(label: string): boolean {
    const inbox = this.#unsolicited.get(label)
    return Boolean(inbox && (inbox.events.length > 0 || !inbox.settled))
  }

  /** Drain currently buffered unsolicited updates without waiting for more. */
  drainUnsolicited(label: string): { events: PromptEvent[]; usage?: PromptResult["usage"]; settled: boolean } {
    const inbox = this.#unsolicited.get(label)
    if (!inbox) return { events: [], settled: true }
    const events = inbox.events.splice(0)
    const usage = inbox.usage
    inbox.usage = undefined
    inbox.wakeNotified = false
    if (inbox.settled && inbox.listeners.size === 0) {
      this.#clearUnsolicited(label)
    }
    return { events, ...(usage ? { usage } : {}), settled: inbox.settled }
  }

  /**
   * Replays buffered unsolicited updates and tails live updates until the
   * background burst settles (`usage_update` or a quiet window) or is aborted.
   */
  async streamUnsolicited(
    label: string,
    onEvent: (event: PromptEvent) => void,
    options?: { signal?: AbortSignal; settleMs?: number },
  ): Promise<{ usage?: PromptResult["usage"]; eventCount: number }> {
    const inbox = this.#unsolicited.get(label)
    if (!inbox) return { eventCount: 0 }

    let eventCount = 0
    for (const event of inbox.events.splice(0)) {
      eventCount++
      onEvent(event)
    }

    if (inbox.settled || options?.signal?.aborted) {
      const usage = inbox.usage
      inbox.usage = undefined
      this.#clearUnsolicited(label)
      return { ...(usage ? { usage } : {}), eventCount }
    }

    const settleMs = options?.settleMs ?? 1_500
    return await new Promise<{ usage?: PromptResult["usage"]; eventCount: number }>((resolveWait) => {
      let done = false
      let quietTimer: ReturnType<typeof setTimeout> | undefined

      const finish = (usage?: PromptResult["usage"]) => {
        if (done) return
        done = true
        if (quietTimer) clearTimeout(quietTimer)
        options?.signal?.removeEventListener("abort", onAbort)
        inbox.listeners.delete(listener)
        if (inbox.events.length === 0 && inbox.listeners.size === 0) {
          this.#clearUnsolicited(label)
        }
        resolveWait({ ...(usage ?? inbox.usage ? { usage: usage ?? inbox.usage } : {}), eventCount })
      }

      const armQuiet = () => {
        if (quietTimer) clearTimeout(quietTimer)
        quietTimer = setTimeout(() => finish(inbox.usage), settleMs)
      }

      const onAbort = () => finish(inbox.usage)
      const listener = (item: PromptEvent | { type: "settled"; usage?: PromptResult["usage"] }) => {
        if (done) return
        if (item.type === "settled") {
          finish(item.usage)
          return
        }
        eventCount++
        onEvent(item)
        armQuiet()
      }

      inbox.listeners.add(listener)
      options?.signal?.addEventListener("abort", onAbort, { once: true })
      armQuiet()
    })
  }

  /**
   * Returns the thinking/effort levels supported by a specific model (if probed),
   * or the agent-level thinking levels when per-model options were not probed.
   */
  thoughtLevelsForModel(model?: string): ModelOption[] {
    const target = model?.trim() || this.defaultModel
    if (target && this.#thoughtLevelsByModel.has(target)) {
      return [...this.#thoughtLevelsByModel.get(target)!]
    }
    return [...this.#thoughtLevelOptions]
  }

  /** Whether per-model thinking levels were explicitly probed for this model. */
  hasProbedThoughtLevels(model?: string): boolean {
    const target = model?.trim() || this.defaultModel
    return Boolean(target && this.#thoughtLevelsByModel.has(target))
  }

  /** Ask the ACP agent which models and thinking levels it supports. Safe to call repeatedly. */
  async discoverModels(cwd: string): Promise<ModelOption[]> {
    if (this.#modelDiscovery) return this.#modelDiscovery
    this.#modelDiscovery = (async () => {
      if (this.#modelCacheTtlMs > 0) {
        const cached = await readModelCache(this.#cacheKey(), this.#modelCacheTtlMs)
        if (cached) {
          this.#applyCachedDiscovery(cached)
          this.#log("info", `[${this.name}] loaded ${this.#modelOptions.length} cached model(s)`)
          return this.models
        }
      }

      const connection = await this.#connect()
      const created = await connection.newSession({ cwd })
      try {
        const configOptions = asConfigOptions((created as { configOptions?: unknown }).configOptions)
        const modelOpt = modelConfigOption(configOptions)
        const thoughtOpt = thoughtLevelConfigOption(configOptions)
        this.#captureModelOptions(modelOpt)
        this.#captureThoughtLevelOptions(thoughtOpt, typeof modelOpt?.currentValue === "string" ? modelOpt.currentValue : undefined)
        this.#captureModeOptions(modeConfigOption(configOptions), (created as { modes?: unknown }).modes)

        const initialModel = this.#currentModel
        const initialThoughtLevel = this.#currentThoughtLevel
        const initialThoughtOptions = [...this.#thoughtLevelOptions]

        // Probe per-model thinking options for reasonably sized model catalogs
        // (e.g. agy exposes different levels per model and none for orchestrators).
        if (thoughtOpt && this.#modelOptions.length > 0 && this.#modelOptions.length <= 30) {
          const modelConfigId = this.#modelConfigId ?? "model"
          for (const candidate of this.#modelOptions) {
            if (candidate.value === initialModel) continue
            try {
              const res = await connection.setSessionConfigOption(created.sessionId, modelConfigId, candidate.value, "select")
              const nextThought = thoughtLevelConfigOption(asConfigOptions(res.configOptions))
              this.#thoughtLevelsByModel.set(candidate.value, flattenConfigOptions(nextThought))
              if (nextThought && !this.#thoughtLevelConfigId) this.#thoughtLevelConfigId = nextThought.id
            } catch {
              // Skip models that cannot be probed during discovery.
            }
          }
          // Restore default/initial agent-level values after probing.
          this.#currentModel = initialModel
          this.#currentThoughtLevel = initialThoughtLevel
          this.#thoughtLevelOptions = initialThoughtOptions
        }

        if (this.#modelCacheTtlMs > 0 && this.#modelOptions.length > 0) {
          await writeModelCache(this.#cacheKey(), this.#snapshotDiscovery())
        }
      } finally {
        await connection.closeSession(created.sessionId).catch(() => {})
      }
      return this.models
    })().catch(async (error) => {
      this.#modelDiscovery = undefined
      this.#log("warn", `[${this.name}] could not discover models: ${errorMessage(error)}`)
      return []
    })
    return this.#modelDiscovery
  }

  /** Change the ACP model (and optionally thinking level) for an existing or newly created session. */
  async setModel(label: string, model: string, cwd: string, thoughtLevel?: string): Promise<string> {
    const connection = await this.#connect()
    const { session } = await this.#ensureSession(connection, label, cwd, false, model, thoughtLevel)
    return session.model ?? model
  }

  /** Change the ACP thinking / effort level for an existing (or newly created) session. */
  async setThoughtLevel(label: string, thoughtLevel: string, cwd: string, model?: string): Promise<string> {
    const connection = await this.#connect()
    const { session } = await this.#ensureSession(connection, label, cwd, false, model, thoughtLevel)
    return session.thoughtLevel ?? thoughtLevel
  }

  /** Change the ACP interaction/runtime mode for an existing (or newly created) session. */
  async setMode(label: string, mode: string, cwd: string): Promise<string> {
    const connection = await this.#connect()
    const { session } = await this.#ensureSession(connection, label, cwd, false, undefined, undefined, true, mode)
    return session.mode ?? mode
  }

  summary(): AgentSummary {
    const connection = this.#connection
    return {
      name: this.name,
      command: [this.#config.command, ...this.#config.args].join(" "),
      status: this.#status,
      ...(connection?.init?.agentInfo ? { agentInfo: connection.init.agentInfo } : {}),
      ...(connection?.init?.authMethods?.length ? { authMethods: connection.init.authMethods } : {}),
      sessions: this.#sessions.size,
      permission: this.#config.permission,
      model: this.defaultModel,
      ...(this.defaultThoughtLevel ? { thoughtLevel: this.defaultThoughtLevel } : {}),
      ...(this.defaultMode ? { mode: this.defaultMode } : {}),
      modelCount: this.#modelOptions.length,
      thoughtLevelCount: this.#thoughtLevelOptions.length,
      modeCount: this.#modeOptions.length,
      ...(this.#lastError ? { lastError: this.#lastError } : {}),
    }
  }

  sessions(): SessionSummary[] {
    return [...this.#sessions.entries()].map(([label, state]) => ({
      agent: this.name,
      label,
      sessionId: state.sessionId,
      cwd: state.cwd,
      turns: state.turns,
      createdAt: state.createdAt,
      ...(state.model ? { model: state.model } : {}),
      ...(state.thoughtLevel ? { thoughtLevel: state.thoughtLevel } : {}),
      ...(state.mode ? { mode: state.mode } : {}),
    }))
  }

  hasSession(label: string): boolean {
    return this.#sessions.has(label)
  }

  /** Whether a persisted ACP session exists on disk for this label (and optional cwd). */
  async hasPersistedSession(label: string, cwd?: string): Promise<boolean> {
    const saved = await this.#sessionStore.getSession(this.#sessionKey(label))
    if (!saved) return false
    if (cwd && saved.cwd !== cwd) return false
    return true
  }

  async prompt(input: PromptInput): Promise<PromptOutcome> {
    if (this.#disposed || this.#draining) {
      throw new Error(`ACP agent "${this.name}" has been disposed`)
    }
    const key = input.session

    // Mid-turn steering: when a turn is already running on this session and
    // steering is enabled, send a concurrent `session/prompt` instead of
    // cancelling running subagents or waiting for the whole turn to finish.
    const wantSteer =
      !input.newSession &&
      ((input.steer === true && this.#config.steerMode !== "queue") || this.#config.steerMode === "steer")
    const activeSet = this.#activeTurns.get(key)
    const liveSession = this.#sessions.get(key)
    if (wantSteer && activeSet && activeSet.size > 0 && liveSession && this.#connection?.alive) {
      this.#inFlight++
      try {
        return await this.#runSteerPrompt(this.#connection, liveSession, input)
      } catch (error) {
        if (error instanceof AcpRpcError && !(error as { __acpEmittedOutput?: boolean })?.__acpEmittedOutput) {
          this.#log(
            "info",
            `[${this.name}] agent rejected concurrent steer prompt (${error.message}); falling back to session queue`,
          )
        } else {
          throw error
        }
      } finally {
        this.#inFlight = Math.max(0, this.#inFlight - 1)
        this.#maybeFinishDrain()
      }
    }

    let entry = this.#sessionQueues.get(key)
    if (!entry) {
      entry = { tail: Promise.resolve(), depth: 0 }
      this.#sessionQueues.set(key, entry)
    }
    const position = entry.depth
    this.#inFlight++
    const run = entry.tail.then(() => {
      if (input.signal?.aborted) {
        return {
          agent: this.name,
          session: input.session,
          sessionId: "",
          text: "",
          stopReason: "cancelled",
          toolCalls: [],
          durationMs: 0,
        } satisfies PromptOutcome
      }
      return this.#runPrompt(input)
    })
    entry.depth++
    if (position > 0) input.onEvent?.({ type: "queue", position })
    const settle = () => {
      entry!.depth--
      if (entry!.depth === 0 && this.#sessionQueues.get(key) === entry) {
        this.#sessionQueues.delete(key)
      }
      this.#inFlight = Math.max(0, this.#inFlight - 1)
      this.#maybeFinishDrain()
    }
    entry.tail = run.then(settle, settle)
    return run
  }

  async cancel(label?: string): Promise<boolean> {
    if (label) {
      const activeSet = this.#activeTurns.get(label)
      if (!activeSet || activeSet.size === 0) return false
      for (const active of activeSet) {
        this.#connection?.cancel(active.sessionId)
        active.controller.abort()
      }
      return true
    }
    if (this.#activeTurns.size === 0) return false
    let cancelledAny = false
    for (const activeSet of this.#activeTurns.values()) {
      for (const active of activeSet) {
        this.#connection?.cancel(active.sessionId)
        active.controller.abort()
        cancelledAny = true
      }
    }
    return cancelledAny
  }

  async reset(label: string): Promise<boolean> {
    await this.cancel(label)
    this.#clearUnsolicited(label)
    const existing = this.#sessions.get(label)
    const deleted = this.#sessions.delete(label)
    if (existing) this.#sessionIdToLabel.delete(existing.sessionId)
    const hadPersisted = await this.#sessionStore.getSession(this.#sessionKey(label))
    await this.#sessionStore.deleteSession(this.#sessionKey(label))
    if (existing && this.#connection?.alive) {
      await this.#connection.closeSession(existing.sessionId).catch(() => {})
    }
    return deleted || Boolean(hadPersisted)
  }

  /**
   * Dispose immediately if idle; otherwise mark draining so in-flight turns can
   * finish normally before the underlying ACP process is stopped.
   */
  async drain(): Promise<void> {
    if (this.#disposed) return
    this.#draining = true
    if (this.#inFlight === 0) {
      await this.dispose()
      return
    }
    this.#log("info", `[${this.name}] draining ${this.#inFlight} in-flight turn(s) before disposing ACP connection`)
    if (!this.#exitCleanup) {
      this.#exitCleanup = () => {
        void this.dispose()
      }
      process.once("exit", this.#exitCleanup)
    }
  }

  async dispose(): Promise<void> {
    if (this.#exitCleanup) {
      process.off("exit", this.#exitCleanup)
      this.#exitCleanup = undefined
    }
    this.#disposed = true
    this.#draining = false
    for (const label of [...this.#unsolicited.keys()]) this.#clearUnsolicited(label)
    await this.cancel()
    const connection = this.#connection
    this.#connection = undefined
    this.#connecting = undefined
    if (connection) await connection.dispose()
    this.#status = "idle"
  }

  #maybeFinishDrain(): void {
    if (!this.#draining || this.#disposed || this.#inFlight > 0) return
    this.#log("info", `[${this.name}] all in-flight turns finished; disposing drained ACP connection`)
    void this.dispose().catch(() => {})
  }

  async #runPrompt(input: PromptInput): Promise<PromptOutcome> {
    try {
      return await this.#runPromptAttempt(input)
    } catch (error) {
      if (
        !this.#disposed &&
        !this.#draining &&
        !input.signal?.aborted &&
        isRecoverableConnectionError(error) &&
        !(error as { __acpEmittedOutput?: boolean })?.__acpEmittedOutput
      ) {
        this.#log(
          "warn",
          `[${this.name}] ACP connection lost before output (${errorMessage(error)}); reconnecting and retrying once`,
        )
        return await this.#runPromptAttempt(input)
      }
      throw error
    }
  }

  async #runPromptAttempt(input: PromptInput): Promise<PromptOutcome> {
    const started = Date.now()
    const persist = input.persist !== false
    const connection = await this.#connect()
    let session: SessionState
    let fresh = false
    try {
      const ensured = await this.#ensureSession(
        connection,
        input.session,
        input.cwd,
        input.newSession,
        input.model,
        input.thoughtLevel,
        persist,
        input.mode,
      )
      session = ensured.session
      fresh = ensured.fresh
    } catch (error) {
      if (!connection.alive || isRecoverableConnectionError(error)) {
        this.#dropConnection(connection, error)
      } else if (error instanceof AcpRpcError || error instanceof AcpTimeoutError) {
        const dropped = this.#sessions.get(input.session)
        this.#sessions.delete(input.session)
        if (dropped) this.#sessionIdToLabel.delete(dropped.sessionId)
      }
      throw error
    }
    session.lastUsedAt = Date.now()
    const controller = new AbortController()
    const onAbort = () => controller.abort()
    input.signal?.addEventListener("abort", onAbort, { once: true })
    const turn = { label: input.session, sessionId: session.sessionId, controller, onEvent: input.onEvent }
    this.#addActiveTurn(input.session, turn)
    this.#permissions.set(session.sessionId, input.permission)
    if (input.elicitation) {
      this.#elicitations.set(session.sessionId, input.elicitation)
    }

    let emittedOutput = false
    const useFallback = fresh && !input.newSession && input.fallbackPrompt !== undefined
    const promptText = useFallback ? input.fallbackPrompt! : input.prompt
    const promptImages = useFallback ? input.fallbackImages : input.images
    const promptAudio = useFallback ? input.fallbackAudio : input.audio
    const promptDocuments = useFallback ? input.fallbackDocuments : input.documents

    try {
      const prompt = await buildPrompt(
        promptText,
        input.files,
        promptImages,
        promptAudio,
        promptDocuments,
        input.cwd,
        connection.init,
      )
      let lastMessageId: string | undefined
      let emittedText = false
      let lastThoughtMessageId: string | undefined
      let emittedThought = false
      const result = await connection.prompt({
        sessionId: session.sessionId,
        prompt,
        signal: controller.signal,
        timeout: input.timeout ?? this.#timeout,
        maxTimeout: this.#maxTimeout,
        onUpdate: (update) => {
          const childSession = extractChildSessionMeta(update)
          if (update?.sessionUpdate === "agent_message_chunk") {
            const text = textOf(update.content)
            if (text) {
              if (childSession) {
                emittedOutput = true
                input.onEvent?.({ type: "text", text, childSession })
                return
              }
              const msgId = update.messageId ?? undefined
              const prefix =
                msgId !== undefined && msgId !== lastMessageId && emittedText ? "\n\n" : ""
              lastMessageId = msgId
              emittedText = true
              emittedOutput = true
              input.onEvent?.({ type: "text", text: `${prefix}${text}` })
            }
            return
          }
          if (update?.sessionUpdate === "agent_thought_chunk") {
            const text = textOf(update.content)
            if (text) {
              if (childSession) {
                emittedOutput = true
                input.onEvent?.({ type: "thought", text, childSession })
                return
              }
              const msgId = update.messageId ?? undefined
              const prefix =
                msgId !== undefined && msgId !== lastThoughtMessageId && emittedThought ? "\n\n" : ""
              lastThoughtMessageId = msgId
              emittedThought = true
              emittedOutput = true
              input.onEvent?.({ type: "thought", text: `${prefix}${text}` })
            }
            return
          }
          if (
            update?.sessionUpdate === "tool_call" ||
            update?.sessionUpdate === "tool_call_update" ||
            update?.sessionUpdate === "plan" ||
            update?.sessionUpdate === "plan_update" ||
            update?.sessionUpdate === "subagent_update"
          ) {
            emittedOutput = true
          }
          this.#forward(update, input.onEvent, childSession)
        },
      })
      session.turns++
      session.lastUsedAt = Date.now()
      if (persist) await this.#persistSession(input.session, session)
      if (input.signal?.aborted) result.cancelled = true
      return {
        agent: this.name,
        session: input.session,
        sessionId: session.sessionId,
        text: result.text,
        ...(result.thought ? { thought: result.thought } : {}),
        stopReason: result.cancelled ? "cancelled" : result.stopReason,
        toolCalls: result.toolCalls,
        ...(result.usage ? { usage: result.usage } : {}),
        durationMs: Date.now() - started,
        ...(session.model ? { model: session.model } : {}),
        ...(session.thoughtLevel ? { thoughtLevel: session.thoughtLevel } : {}),
        ...(session.mode ? { mode: session.mode } : {}),
        ...(connection.init?.agentInfo ? { agentInfo: connection.init.agentInfo } : {}),
      }
    } catch (error) {
      if (error instanceof AcpTimeoutError) {
        const dropped = this.#sessions.get(input.session)
        this.#sessions.delete(input.session)
        if (dropped) this.#sessionIdToLabel.delete(dropped.sessionId)
        if (!connection.alive) this.#dropConnection(connection, error)
      } else if (!connection.alive || isRecoverableConnectionError(error)) {
        this.#dropConnection(connection, error)
      } else if (error instanceof AcpRpcError) {
        const dropped = this.#sessions.get(input.session)
        this.#sessions.delete(input.session)
        if (dropped) this.#sessionIdToLabel.delete(dropped.sessionId)
      }
      if (emittedOutput && error && typeof error === "object") {
        ;(error as { __acpEmittedOutput?: boolean }).__acpEmittedOutput = true
      }
      throw error
    } finally {
      input.signal?.removeEventListener("abort", onAbort)
      if (this.#permissions.get(session.sessionId) === input.permission) {
        this.#permissions.delete(session.sessionId)
      }
      if (input.elicitation && this.#elicitations.get(session.sessionId) === input.elicitation) {
        this.#elicitations.delete(session.sessionId)
      }
      this.#removeActiveTurn(input.session, turn)
    }
  }

  async #runSteerPrompt(
    connection: AcpConnection,
    session: SessionState,
    input: PromptInput,
  ): Promise<PromptOutcome> {
    const started = Date.now()
    const persist = input.persist !== false
    session.lastUsedAt = Date.now()
    const controller = new AbortController()
    const onAbort = () => controller.abort()
    input.signal?.addEventListener("abort", onAbort, { once: true })
    const turn = { label: input.session, sessionId: session.sessionId, controller, onEvent: input.onEvent }
    this.#addActiveTurn(input.session, turn)
    const prevPermission = this.#permissions.get(session.sessionId)
    const prevElicitation = this.#elicitations.get(session.sessionId)
    this.#permissions.set(session.sessionId, input.permission)
    if (input.elicitation) this.#elicitations.set(session.sessionId, input.elicitation)

    let emittedOutput = false
    try {
      const prompt = await buildPrompt(
        input.prompt,
        input.files,
        input.images,
        input.audio,
        input.documents,
        input.cwd,
        connection.init,
      )
      let lastMessageId: string | undefined
      let emittedText = false
      let lastThoughtMessageId: string | undefined
      let emittedThought = false
      const result = await connection.prompt({
        sessionId: session.sessionId,
        prompt,
        signal: controller.signal,
        timeout: input.timeout ?? this.#timeout,
        maxTimeout: this.#maxTimeout,
        onUpdate: (update) => {
          const childSession = extractChildSessionMeta(update)
          if (update?.sessionUpdate === "agent_message_chunk") {
            const text = textOf(update.content)
            if (text) {
              if (childSession) {
                emittedOutput = true
                input.onEvent?.({ type: "text", text, childSession })
                return
              }
              const msgId = update.messageId ?? undefined
              const prefix =
                msgId !== undefined && msgId !== lastMessageId && emittedText ? "\n\n" : ""
              lastMessageId = msgId
              emittedText = true
              emittedOutput = true
              input.onEvent?.({ type: "text", text: `${prefix}${text}` })
            }
            return
          }
          if (update?.sessionUpdate === "agent_thought_chunk") {
            const text = textOf(update.content)
            if (text) {
              if (childSession) {
                emittedOutput = true
                input.onEvent?.({ type: "thought", text, childSession })
                return
              }
              const msgId = update.messageId ?? undefined
              const prefix =
                msgId !== undefined && msgId !== lastThoughtMessageId && emittedThought ? "\n\n" : ""
              lastThoughtMessageId = msgId
              emittedThought = true
              emittedOutput = true
              input.onEvent?.({ type: "thought", text: `${prefix}${text}` })
            }
            return
          }
          if (
            update?.sessionUpdate === "tool_call" ||
            update?.sessionUpdate === "tool_call_update" ||
            update?.sessionUpdate === "plan" ||
            update?.sessionUpdate === "plan_update" ||
            update?.sessionUpdate === "subagent_update"
          ) {
            emittedOutput = true
          }
          this.#forward(update, input.onEvent, childSession)
        },
      })
      session.turns++
      session.lastUsedAt = Date.now()
      if (persist) await this.#persistSession(input.session, session)
      if (input.signal?.aborted) result.cancelled = true
      return {
        agent: this.name,
        session: input.session,
        sessionId: session.sessionId,
        text: result.text,
        ...(result.thought ? { thought: result.thought } : {}),
        stopReason: result.cancelled ? "cancelled" : result.stopReason,
        toolCalls: result.toolCalls,
        ...(result.usage ? { usage: result.usage } : {}),
        durationMs: Date.now() - started,
        ...(session.model ? { model: session.model } : {}),
        ...(session.thoughtLevel ? { thoughtLevel: session.thoughtLevel } : {}),
        ...(session.mode ? { mode: session.mode } : {}),
        ...(connection.init?.agentInfo ? { agentInfo: connection.init.agentInfo } : {}),
      }
    } catch (error) {
      if (emittedOutput && error && typeof error === "object") {
        ;(error as { __acpEmittedOutput?: boolean }).__acpEmittedOutput = true
      }
      throw error
    } finally {
      input.signal?.removeEventListener("abort", onAbort)
      if (this.#permissions.get(session.sessionId) === input.permission) {
        if (prevPermission) this.#permissions.set(session.sessionId, prevPermission)
        else this.#permissions.delete(session.sessionId)
      }
      if (input.elicitation && this.#elicitations.get(session.sessionId) === input.elicitation) {
        if (prevElicitation) this.#elicitations.set(session.sessionId, prevElicitation)
        else this.#elicitations.delete(session.sessionId)
      }
      this.#removeActiveTurn(input.session, turn)
    }
  }

  #addActiveTurn(
    label: string,
    turn: { label: string; sessionId: string; controller: AbortController; onEvent?: (event: PromptEvent) => void },
  ): void {
    let set = this.#activeTurns.get(label)
    if (!set) {
      set = new Set()
      this.#activeTurns.set(label, set)
    }
    set.add(turn)
  }

  #removeActiveTurn(
    label: string,
    turn: { label: string; sessionId: string; controller: AbortController; onEvent?: (event: PromptEvent) => void },
  ): void {
    const set = this.#activeTurns.get(label)
    if (!set) return
    set.delete(turn)
    if (set.size === 0) this.#activeTurns.delete(label)
  }

  #clearUnsolicited(label: string): void {
    const inbox = this.#unsolicited.get(label)
    if (!inbox) return
    if (inbox.wakeTimer) clearTimeout(inbox.wakeTimer)
    if (inbox.settleTimer) clearTimeout(inbox.settleTimer)
    this.#unsolicited.delete(label)
  }

  #handleConnectionSessionUpdate(sessionId: string, update: any): void {
    if (update?.sessionUpdate === "config_option_update") {
      const options = asConfigOptions(update.configOptions)
      const modelOpt = modelConfigOption(options)
      this.#captureModelOptions(modelOpt)
      this.#captureThoughtLevelOptions(
        thoughtLevelConfigOption(options),
        typeof modelOpt?.currentValue === "string" ? modelOpt.currentValue : undefined,
      )
      this.#captureModeOptions(modeConfigOption(options))
      return
    }
    if (update?.sessionUpdate === "current_mode_update" && typeof update.currentModeId === "string") {
      this.#currentMode = update.currentModeId
      const label = this.#sessionIdToLabel.get(sessionId)
      if (label) {
        const state = this.#sessions.get(label)
        if (state) state.mode = update.currentModeId
      }
      return
    }

    // ACP v2 subagent announcement on the parent session: register child -> parent mapping.
    if (update?.sessionUpdate === "subagent_update" && typeof update.sessionId === "string" && update.sessionId) {
      const childId = update.sessionId
      const existing = this.#childSessions.get(childId)
      const ref: ChildSessionRef = {
        id: childId,
        parentId: sessionId,
        ...(typeof update.title === "string" && update.title.trim()
          ? { title: update.title.trim() }
          : existing?.ref.title
            ? { title: existing.ref.title }
            : {}),
        ...(typeof update.description === "string" && update.description.trim()
          ? { description: update.description.trim() }
          : existing?.ref.description
            ? { description: existing.ref.description }
            : {}),
      }
      this.#childSessions.set(childId, { parentSessionId: sessionId, ref })
    }

    // ACP v2 child-session update emitted directly under the child's own sessionId.
    const childEntry = this.#childSessions.get(sessionId)
    if (childEntry) {
      const parentLabel = this.#sessionIdToLabel.get(childEntry.parentSessionId)
      if (!parentLabel) return
      const activeSet = this.#activeTurns.get(parentLabel)
      if (activeSet && activeSet.size > 0) {
        for (const active of activeSet) {
          this.#forward(update, active.onEvent, childEntry.ref)
        }
        return
      }
      // Parent is idle: deliver through unsolicited inbox so child updates still stream.
      this.#forwardUnsolicited(parentLabel, update, childEntry.ref)
      return
    }

    const label = this.#sessionIdToLabel.get(sessionId)
    if (!label) return
    const activeSet = this.#activeTurns.get(label)
    if (activeSet && activeSet.size > 0) return

    this.#forwardUnsolicited(label, update, extractChildSessionMeta(update))
  }

  #forwardUnsolicited(label: string, update: any, childSession?: ChildSessionRef): void {
    // Idle session received an unsolicited update (e.g. background subagent or scheduled wake).
    const kind = update?.sessionUpdate
    if (
      kind !== "agent_message_chunk" &&
      kind !== "agent_thought_chunk" &&
      kind !== "tool_call" &&
      kind !== "tool_call_update" &&
      kind !== "plan" &&
      kind !== "plan_update" &&
      kind !== "plan_removed" &&
      kind !== "subagent_update" &&
      kind !== "state_update" &&
      kind !== "usage_update"
    ) {
      return
    }

    let inbox = this.#unsolicited.get(label)
    if (!inbox) {
      inbox = {
        events: [],
        lastEventAt: Date.now(),
        settled: false,
        wakeNotified: false,
        listeners: new Set(),
        emittedText: false,
        emittedThought: false,
      }
      this.#unsolicited.set(label, inbox)
    }

    inbox.lastEventAt = Date.now()
    const notifyWake = () => {
      if (inbox!.wakeNotified || this.#disposed || this.#draining) return
      inbox!.wakeNotified = true
      if (inbox!.wakeTimer) {
        clearTimeout(inbox!.wakeTimer)
        inbox!.wakeTimer = undefined
      }
      try {
        this.#onUnsolicitedUpdate?.(label)
      } catch (error) {
        this.#log("warn", `[${this.name}] unsolicited wake callback failed: ${errorMessage(error)}`)
      }
    }

    const pushEvent = (event: PromptEvent) => {
      inbox!.settled = false
      if (inbox!.listeners.size > 0) {
        for (const listener of inbox!.listeners) {
          try {
            listener(event)
          } catch {
            // ignore
          }
        }
      } else {
        inbox!.events.push(event)
        if (inbox!.events.length > 500) inbox!.events.shift()
      }

      if (!inbox!.wakeNotified && !inbox!.wakeTimer) {
        inbox!.wakeTimer = setTimeout(notifyWake, 120)
        inbox!.wakeTimer.unref?.()
      }
      if (inbox!.settleTimer) clearTimeout(inbox!.settleTimer)
      inbox!.settleTimer = setTimeout(() => {
        if (!this.#unsolicited.has(label)) return
        inbox!.settled = true
        for (const listener of inbox!.listeners) {
          try {
            listener({ type: "settled", ...(inbox!.usage ? { usage: inbox!.usage } : {}) })
          } catch {
            // ignore
          }
        }
      }, 1_500)
      inbox!.settleTimer.unref?.()
    }

    if (kind === "usage_update") {
      inbox.usage = {
        ...(typeof update.used === "number" ? { used: update.used } : {}),
        ...(typeof update.size === "number" ? { size: update.size } : {}),
        ...(update.cost ? { cost: update.cost } : {}),
      }
      inbox.settled = true
      if (inbox.settleTimer) {
        clearTimeout(inbox.settleTimer)
        inbox.settleTimer = undefined
      }
      for (const listener of inbox.listeners) {
        try {
          listener({ type: "settled", usage: inbox.usage })
        } catch {
          // ignore
        }
      }
      if (inbox.events.length > 0) notifyWake()
      return
    }

    if (kind === "agent_message_chunk") {
      const text = textOf(update.content)
      if (!text) return
      if (childSession) {
        pushEvent({ type: "text", text, childSession })
        return
      }
      const msgId = update.messageId ?? undefined
      const prefix = msgId !== undefined && msgId !== inbox.lastMessageId && inbox.emittedText ? "\n\n" : ""
      inbox.lastMessageId = msgId
      inbox.emittedText = true
      pushEvent({ type: "text", text: `${prefix}${text}` })
      return
    }

    if (kind === "agent_thought_chunk") {
      const text = textOf(update.content)
      if (!text) return
      if (childSession) {
        pushEvent({ type: "thought", text, childSession })
        return
      }
      const msgId = update.messageId ?? undefined
      const prefix =
        msgId !== undefined && msgId !== inbox.lastThoughtMessageId && inbox.emittedThought ? "\n\n" : ""
      inbox.lastThoughtMessageId = msgId
      inbox.emittedThought = true
      pushEvent({ type: "thought", text: `${prefix}${text}` })
      return
    }

    this.#forward(update, pushEvent, childSession)
  }

  #forward(update: any, onEvent?: (event: PromptEvent) => void, childSession?: ChildSessionRef): void {
    if (update?.sessionUpdate === "config_option_update") {
      const options = asConfigOptions(update.configOptions)
      const modelOpt = modelConfigOption(options)
      this.#captureModelOptions(modelOpt)
      this.#captureThoughtLevelOptions(
        thoughtLevelConfigOption(options),
        typeof modelOpt?.currentValue === "string" ? modelOpt.currentValue : undefined,
      )
      this.#captureModeOptions(modeConfigOption(options))
      return
    }
    if (!onEvent) return
    const effectiveChild = childSession ?? extractChildSessionMeta(update)
    switch (update?.sessionUpdate) {
      case "agent_message_chunk": {
        const text = textOf(update.content)
        if (text) onEvent({ type: "text", text, ...(effectiveChild ? { childSession: effectiveChild } : {}) })
        return
      }
      case "agent_thought_chunk": {
        const text = textOf(update.content)
        if (text) onEvent({ type: "thought", text, ...(effectiveChild ? { childSession: effectiveChild } : {}) })
        return
      }
      case "tool_call":
      case "tool_call_update": {
        if (!update.toolCallId) return
        onEvent({
          type: "tool",
          id: update.toolCallId,
          title: update.title ?? update.toolCallId,
          status: update.status ?? "pending",
          ...(update.kind ? { kind: update.kind } : {}),
          ...(update.rawInput !== undefined ? { rawInput: update.rawInput } : {}),
          ...(update.rawOutput !== undefined ? { rawOutput: update.rawOutput } : {}),
          ...(update.content !== undefined ? { content: update.content } : {}),
          ...(Array.isArray(update.locations) && update.locations.length > 0 ? { locations: update.locations } : {}),
          ...(effectiveChild ? { childSession: effectiveChild } : {}),
        })
        return
      }
      case "plan": {
        if (!Array.isArray(update.entries)) return
        onEvent({
          type: "plan",
          planId: "default",
          entries: update.entries,
          ...(effectiveChild ? { childSession: effectiveChild } : {}),
        })
        return
      }
      case "plan_update": {
        const plan = update.plan
        if (!plan || typeof plan !== "object") return
        const planId = typeof plan.planId === "string" && plan.planId ? plan.planId : "default"
        if (plan.type === "items" && Array.isArray(plan.entries)) {
          onEvent({
            type: "plan",
            planId,
            entries: plan.entries,
            ...(effectiveChild ? { childSession: effectiveChild } : {}),
          })
        } else if (plan.type === "markdown" && typeof plan.content === "string") {
          onEvent({
            type: "plan",
            planId,
            markdown: plan.content,
            ...(effectiveChild ? { childSession: effectiveChild } : {}),
          })
        }
        return
      }
      case "plan_removed": {
        const planId = typeof update.planId === "string" && update.planId ? update.planId : "default"
        onEvent({ type: "plan", planId, removed: true, ...(effectiveChild ? { childSession: effectiveChild } : {}) })
        return
      }
      case "subagent_update": {
        if (typeof update.sessionId !== "string" || !update.sessionId) return
        const ref: ChildSessionRef = {
          id: update.sessionId,
          ...(typeof update.title === "string" && update.title.trim() ? { title: update.title.trim() } : {}),
          ...(typeof update.description === "string" && update.description.trim()
            ? { description: update.description.trim() }
            : {}),
        }
        const stateStatus = mapSubagentStateStatus(update.state)
        onEvent({
          type: "subagent_state",
          childSession: ref,
          status: stateStatus.status,
          ...(stateStatus.stopReason ? { stopReason: stateStatus.stopReason } : {}),
        })
        return
      }
      case "state_update": {
        if (!effectiveChild) return
        const stateStatus = mapSubagentStateStatus(update)
        onEvent({
          type: "subagent_state",
          childSession: effectiveChild,
          status: stateStatus.status,
          ...(stateStatus.stopReason ? { stopReason: stateStatus.stopReason } : {}),
        })
        return
      }
      default:
        return
    }
  }

  #dropConnection(connection: AcpConnection, reason?: unknown): void {
    if (this.#connection === connection) {
      this.#connection = undefined
      this.#sessions.clear()
      this.#sessionIdToLabel.clear()
      this.#childSessions.clear()
      for (const label of [...this.#unsolicited.keys()]) this.#clearUnsolicited(label)
      this.#status = "failed"
      if (reason !== undefined) this.#lastError = errorMessage(reason)
    }
    void connection.dispose().catch(() => {})
  }

  async #connect(): Promise<AcpConnection> {
    if (this.#disposed) throw new Error(`ACP agent "${this.name}" has been disposed`)
    if (this.#connection?.alive) return this.#connection
    if (this.#connecting) return this.#connecting
    if (this.#connection) {
      this.#dropConnection(this.#connection)
    } else {
      this.#sessions.clear()
      this.#sessionIdToLabel.clear()
    }
    this.#status = "starting"
    this.#lastError = undefined
    this.#connecting = (async () => {
      const connection = new AcpConnection({
        command: this.#config.command,
        args: this.#config.args,
        env: this.#config.env,
        ...(this.#config.cwd ? { cwd: this.#config.cwd } : {}),
        ...(this.#config.allowPathsOutsideCwd === false ? { allowPathsOutsideCwd: false } : {}),
        ...(this.#config.additionalDirectories?.length || this.#skillsDir
          ? {
              allowedRoots: [
                ...(this.#config.additionalDirectories ?? []),
                ...(this.#skillsDir ? [this.#skillsDir] : []),
              ],
            }
          : {}),
        clientInfo: { name: "opencode-pure-acp", title: "OpenCode Pure ACP", version: "0.3.1" },
        onPermission: async (request) => {
          const handler = this.#permissions.get(request.sessionId)
          if (handler) return handler(request)
          return this.#config.permission === "deny" ? "deny" : "allow"
        },
        ...(this.#advertiseElicitation
          ? {
              onElicitation: async (request: ElicitationRequest): Promise<ElicitationResponse> => {
                const sessionId =
                  "sessionId" in request && typeof request.sessionId === "string" ? request.sessionId : undefined
                const handler = sessionId ? this.#elicitations.get(sessionId) : undefined
                if (handler) return handler(request)
                return { action: "decline" }
              },
            }
          : {}),
        onAvailableCommands: (_sessionId, commands) => {
          this.#captureAvailableCommands(commands)
        },
        onSessionUpdate: (sessionId, update) => {
          this.#handleConnectionSessionUpdate(sessionId, update)
        },
        onLog: (level, message) => this.#log(level, `[${this.name}] ${message}`),
      })

      try {
        const init = await connection.initialize()
        if (this.#disposed) {
          await connection.dispose()
          throw new Error(`ACP agent "${this.name}" was disposed while connecting`)
        }
        if (this.#config.authMethod) await connection.authenticate(this.#config.authMethod)
        if (this.#disposed) {
          await connection.dispose()
          throw new Error(`ACP agent "${this.name}" was disposed while authenticating`)
        }
        this.#log(
          "info",
          `[${this.name}] connected to ${init.agentInfo?.name ?? "ACP agent"} ${init.agentInfo?.version ?? ""}`.trim(),
        )
        this.#connection = connection
        this.#status = "ready"
        void connection.exited.then((error) => {
          if (this.#connection !== connection) return
          this.#connection = undefined
          this.#connecting = undefined
          this.#sessions.clear()
          this.#sessionIdToLabel.clear()
          for (const label of [...this.#unsolicited.keys()]) this.#clearUnsolicited(label)
          this.#status = "failed"
          this.#lastError = error.message
        })
        return connection
      } catch (error) {
        this.#status = "failed"
        this.#lastError = errorMessage(error)
        await connection.dispose()
        throw new Error(`Could not start ACP agent "${this.name}" (${this.#config.command}): ${this.#lastError}`)
      } finally {
        this.#connecting = undefined
      }
    })()
    return this.#connecting
  }

  async #ensureSession(
    connection: AcpConnection,
    label: string,
    cwd: string,
    forceNew?: boolean,
    model?: string,
    thoughtLevel?: string,
    persist = true,
    mode?: string,
  ): Promise<{ session: SessionState; fresh: boolean }> {
    const existing = this.#sessions.get(label)
    if (existing && existing.cwd === cwd && !forceNew) {
      existing.lastUsedAt = Date.now()
      await this.#applyModel(connection, existing, model ?? this.#config.model)
      await this.#applyThoughtLevel(connection, existing, thoughtLevel ?? this.#config.thoughtLevel)
      await this.#applyMode(connection, existing, mode ?? this.#config.mode)
      if (persist) await this.#persistSession(label, existing)
      return { session: existing, fresh: false }
    }

    if (existing) {
      this.#sessionIdToLabel.delete(existing.sessionId)
      void connection.closeSession(existing.sessionId).catch(() => {})
    }

    const systemPrompt = this.#systemPrompt(connection)
    const additionalDirectories = this.#additionalDirectories(connection)

    if (!existing && !forceNew && persist) {
      const resumed = await this.#tryResumeSession(
        connection,
        label,
        cwd,
        systemPrompt,
        additionalDirectories,
        model,
        thoughtLevel,
        mode,
      )
      if (resumed) {
        await this.#evictIdleSessions(connection, label)
        return { session: resumed, fresh: false }
      }
    }

    const created = await connection.newSession({
      cwd,
      ...(systemPrompt ? { systemPrompt } : {}),
      ...(additionalDirectories?.length ? { additionalDirectories } : {}),
    })
    const configOptions = asConfigOptions((created as { configOptions?: unknown }).configOptions)
    const option = modelConfigOption(configOptions)
    const thoughtOpt = thoughtLevelConfigOption(configOptions)
    const modeOpt = modeConfigOption(configOptions)
    const legacyModes = (created as { modes?: unknown }).modes
    this.#captureModelOptions(option)
    this.#captureThoughtLevelOptions(thoughtOpt, typeof option?.currentValue === "string" ? option.currentValue : undefined)
    this.#captureModeOptions(modeOpt, legacyModes)
    const initialMode =
      typeof modeOpt?.currentValue === "string"
        ? modeOpt.currentValue
        : extractLegacyCurrentMode(legacyModes)
    const state: SessionState = {
      sessionId: created.sessionId,
      cwd,
      turns: 0,
      createdAt: new Date().toISOString(),
      lastUsedAt: Date.now(),
      ...(option && typeof option.currentValue === "string" ? { model: option.currentValue } : {}),
      ...(thoughtOpt && typeof thoughtOpt.currentValue === "string" ? { thoughtLevel: thoughtOpt.currentValue } : {}),
      ...(initialMode ? { mode: initialMode } : {}),
    }
    this.#sessions.set(label, state)
    this.#sessionIdToLabel.set(state.sessionId, label)
    await this.#applyModel(connection, state, model ?? this.#config.model)
    await this.#applyThoughtLevel(connection, state, thoughtLevel ?? this.#config.thoughtLevel)
    await this.#applyMode(connection, state, mode ?? this.#config.mode)
    if (persist) await this.#persistSession(label, state)
    await this.#evictIdleSessions(connection, label)
    return { session: state, fresh: true }
  }

  async #evictIdleSessions(connection: AcpConnection, keepLabel: string): Promise<void> {
    if (this.#maxSessions <= 0 || this.#sessions.size <= this.#maxSessions) return
    const candidates = [...this.#sessions.entries()]
      .filter(([label]) => {
        if (label === keepLabel) return false
        const active = this.#activeTurns.get(label)
        if (active && active.size > 0) return false
        const inbox = this.#unsolicited.get(label)
        if (inbox && !inbox.settled) return false
        return true
      })
      .sort(([, a], [, b]) => a.lastUsedAt - b.lastUsedAt)

    let excess = this.#sessions.size - this.#maxSessions
    for (const [label, state] of candidates) {
      if (excess <= 0) break
      this.#sessions.delete(label)
      this.#sessionIdToLabel.delete(state.sessionId)
      this.#clearUnsolicited(label)
      await connection.closeSession(state.sessionId).catch(() => {})
      excess--
    }
  }

  async #tryResumeSession(
    connection: AcpConnection,
    label: string,
    cwd: string,
    systemPrompt: { mode: "append"; content: ContentBlock[] } | undefined,
    additionalDirectories: string[] | undefined,
    model: string | undefined,
    thoughtLevel: string | undefined,
    mode: string | undefined,
  ): Promise<SessionState | undefined> {
    const saved = await this.#sessionStore.getSession(this.#sessionKey(label))
    if (!saved || saved.cwd !== cwd) return undefined

    const canResume = supportsSessionResume(connection.init)
    const canLoad = supportsSessionLoad(connection.init)
    if (!canResume && !canLoad) return undefined

    const sessionOptions = {
      cwd,
      ...(systemPrompt ? { systemPrompt } : {}),
      ...(additionalDirectories?.length ? { additionalDirectories } : {}),
    }
    let response: { configOptions?: SessionConfigOption[] | null; [key: string]: unknown } | undefined
    let methodUsed: "session/resume" | "session/load" = canResume ? "session/resume" : "session/load"

    try {
      if (canResume) {
        try {
          response = await connection.resumeSession(saved.sessionId, sessionOptions)
          methodUsed = "session/resume"
        } catch (resumeError) {
          if (!connection.alive || isRecoverableConnectionError(resumeError)) throw resumeError
          if (canLoad && resumeError instanceof AcpRpcError && resumeError.code === -32601) {
            response = await connection.loadSession(saved.sessionId, sessionOptions)
            methodUsed = "session/load"
          } else {
            throw resumeError
          }
        }
      } else {
        response = await connection.loadSession(saved.sessionId, sessionOptions)
        methodUsed = "session/load"
      }
    } catch (error) {
      if (!connection.alive || isRecoverableConnectionError(error)) throw error
      this.#log(
        "warn",
        `[${this.name}] could not resume session ${saved.sessionId} for "${label}" (${errorMessage(error)}); starting a new session`,
      )
      await this.#sessionStore.deleteSession(this.#sessionKey(label))
      return undefined
    }

    const configOptions = asConfigOptions(response?.configOptions)
    const option = modelConfigOption(configOptions)
    const thoughtOpt = thoughtLevelConfigOption(configOptions)
    const modeOpt = modeConfigOption(configOptions)
    const legacyModes = (response as { modes?: unknown } | undefined)?.modes
    this.#captureModelOptions(option)
    this.#captureThoughtLevelOptions(thoughtOpt, typeof option?.currentValue === "string" ? option.currentValue : undefined)
    this.#captureModeOptions(modeOpt, legacyModes)
    const resolvedModel = typeof option?.currentValue === "string" ? option.currentValue : saved.model
    const resolvedThought = typeof thoughtOpt?.currentValue === "string" ? thoughtOpt.currentValue : saved.thoughtLevel
    const resolvedMode =
      typeof modeOpt?.currentValue === "string"
        ? modeOpt.currentValue
        : extractLegacyCurrentMode(legacyModes) ?? saved.mode

    const state: SessionState = {
      sessionId: saved.sessionId,
      cwd,
      turns: saved.turns,
      createdAt: saved.createdAt,
      lastUsedAt: Date.now(),
      ...(resolvedModel ? { model: resolvedModel } : {}),
      ...(resolvedThought ? { thoughtLevel: resolvedThought } : {}),
      ...(resolvedMode ? { mode: resolvedMode } : {}),
    }
    this.#sessions.set(label, state)
    this.#sessionIdToLabel.set(state.sessionId, label)
    await this.#applyModel(connection, state, model ?? this.#config.model)
    await this.#applyThoughtLevel(connection, state, thoughtLevel ?? this.#config.thoughtLevel)
    await this.#applyMode(connection, state, mode ?? this.#config.mode)
    await this.#persistSession(label, state)
    this.#log("info", `[${this.name}] resumed session ${state.sessionId} for "${label}" via ${methodUsed}`)
    return state
  }

  #sessionKey(label: string): string {
    return JSON.stringify([this.name, this.#config.command, this.#config.args, label])
  }

  async #persistSession(label: string, state: SessionState): Promise<void> {
    await this.#sessionStore.setSession(this.#sessionKey(label), {
      sessionId: state.sessionId,
      cwd: state.cwd,
      turns: state.turns,
      createdAt: state.createdAt,
      ...(state.model ? { model: state.model } : {}),
      ...(state.thoughtLevel ? { thoughtLevel: state.thoughtLevel } : {}),
      ...(state.mode ? { mode: state.mode } : {}),
    })
  }

  #captureModelOptions(option: SessionConfigOption | undefined): void {
    if (!option) return
    this.#modelConfigId = option.id
    let options = flattenConfigOptions(option)
    if (this.#config.models) {
      const allowed = new Set(this.#config.models)
      options = options.filter((item) => allowed.has(item.value))
    }
    if (options.length > 0) this.#modelOptions = options
    if (typeof option.currentValue === "string") this.#currentModel = option.currentValue
  }

  #captureThoughtLevelOptions(option: SessionConfigOption | undefined, modelValue?: string): void {
    if (!option) {
      if (modelValue) this.#thoughtLevelsByModel.set(modelValue, [])
      return
    }
    this.#thoughtLevelConfigId = option.id
    const options = flattenConfigOptions(option)
    if (options.length > 0) this.#thoughtLevelOptions = options
    if (modelValue) this.#thoughtLevelsByModel.set(modelValue, options)
    if (typeof option.currentValue === "string") this.#currentThoughtLevel = option.currentValue
  }

  async #applyModel(connection: AcpConnection, session: SessionState, model: string | undefined): Promise<void> {
    if (!model || session.model === model) return
    if (this.#modelOptions.length > 0 && !this.#modelOptions.some((option) => option.value === model)) {
      const values = this.#modelOptions.map((option) => option.value).join(", ")
      throw new Error(`Unknown ACP model "${model}" for agent "${this.name}". Available: ${values}`)
    }
    const result = await connection.setSessionConfigOption(
      session.sessionId,
      this.#modelConfigId ?? "model",
      model,
      "select",
    )
    const configOptions = asConfigOptions(result.configOptions)
    this.#captureModelOptions(modelConfigOption(configOptions))
    const thoughtOpt = thoughtLevelConfigOption(configOptions)
    this.#captureThoughtLevelOptions(thoughtOpt, model)
    session.model = model
    // Switching models may reset or remove the agent's active thinking level.
    session.thoughtLevel = typeof thoughtOpt?.currentValue === "string" ? thoughtOpt.currentValue : undefined
  }

  async #applyThoughtLevel(
    connection: AcpConnection,
    session: SessionState,
    thoughtLevel: string | undefined,
  ): Promise<void> {
    if (!thoughtLevel || session.thoughtLevel === thoughtLevel) return
    const available = this.thoughtLevelsForModel(session.model)
    if (available.length > 0 && !available.some((option) => option.value === thoughtLevel)) {
      const values = available.map((option) => option.value).join(", ")
      throw new Error(
        `Unknown ACP thinking level "${thoughtLevel}" for agent "${this.name}"` +
          `${session.model ? ` (model ${session.model})` : ""}. Available: ${values}`,
      )
    }
    if (available.length === 0 && this.hasProbedThoughtLevels(session.model)) {
      throw new Error(
        `ACP model "${session.model ?? this.name}" on agent "${this.name}" does not support thinking levels.`,
      )
    }
    const result = await connection.setSessionConfigOption(
      session.sessionId,
      this.#thoughtLevelConfigId ?? "thought_level",
      thoughtLevel,
      "select",
    )
    const configOptions = asConfigOptions(result.configOptions)
    const thoughtOpt = thoughtLevelConfigOption(configOptions)
    this.#captureThoughtLevelOptions(thoughtOpt, session.model)
    session.thoughtLevel = typeof thoughtOpt?.currentValue === "string" ? thoughtOpt.currentValue : thoughtLevel
  }

  #captureModeOptions(option: SessionConfigOption | undefined, legacyModes?: unknown): void {
    if (option) {
      this.#modeConfigId = option.id
      this.#usesLegacyModes = false
      const options = flattenConfigOptions(option)
      if (options.length > 0) this.#modeOptions = options
      if (typeof option.currentValue === "string") this.#currentMode = option.currentValue
      return
    }
    const parsedLegacy = extractLegacyModes(legacyModes)
    if (!parsedLegacy) return
    if (!this.#modeConfigId) this.#usesLegacyModes = true
    if (parsedLegacy.options.length > 0) this.#modeOptions = parsedLegacy.options
    if (parsedLegacy.currentMode) this.#currentMode = parsedLegacy.currentMode
  }

  async #applyMode(
    connection: AcpConnection,
    session: SessionState,
    mode: string | undefined,
  ): Promise<void> {
    if (!mode || session.mode === mode) return
    if (this.#modeOptions.length > 0 && !this.#modeOptions.some((option) => option.value === mode)) {
      const values = this.#modeOptions.map((option) => option.value).join(", ")
      throw new Error(`Unknown ACP mode "${mode}" for agent "${this.name}". Available: ${values}`)
    }
    if (this.#usesLegacyModes && !this.#modeConfigId) {
      await connection.setSessionMode(session.sessionId, mode)
      session.mode = mode
      this.#currentMode = mode
      return
    }
    try {
      const result = await connection.setSessionConfigOption(
        session.sessionId,
        this.#modeConfigId ?? "mode",
        mode,
        "select",
      )
      const configOptions = asConfigOptions(result.configOptions)
      const modeOpt = modeConfigOption(configOptions)
      this.#captureModeOptions(modeOpt)
      session.mode = typeof modeOpt?.currentValue === "string" ? modeOpt.currentValue : mode
    } catch (error) {
      if (error instanceof AcpRpcError && !this.#modeConfigId) {
        await connection.setSessionMode(session.sessionId, mode)
        this.#usesLegacyModes = true
        session.mode = mode
        this.#currentMode = mode
        return
      }
      throw error
    }
  }

  #systemPrompt(connection: AcpConnection): { mode: "append"; content: ContentBlock[] } | undefined {
    const text = this.#config.systemPrompt
    if (!text) return undefined
    const capabilities = connection.init?.agentCapabilities?.sessionCapabilities?.systemPrompt
    if (!capabilities) return undefined
    return { mode: "append", content: [{ type: "text", text }] }
  }

  #additionalDirectories(connection: AcpConnection): string[] | undefined {
    if (!supportsAdditionalDirectories(connection.init)) return undefined
    const dirs: string[] = []
    for (const dir of this.#config.additionalDirectories ?? []) {
      const trimmed = dir.trim()
      if (trimmed && !dirs.includes(trimmed)) dirs.push(trimmed)
    }
    if (this.#skillsDir && !dirs.includes(this.#skillsDir)) {
      dirs.push(this.#skillsDir)
    }
    return dirs.length > 0 ? dirs : undefined
  }

  #captureAvailableCommands(commands: AvailableCommand[]): void {
    const normalized: AvailableCommand[] = []
    for (const cmd of commands) {
      const name = typeof cmd?.name === "string" ? cmd.name.trim().replace(/^\/+/, "") : ""
      if (!name) continue
      normalized.push({
        name,
        description: typeof cmd.description === "string" ? cmd.description : "",
        ...(cmd.input ? { input: cmd.input } : {}),
      })
    }
    const prevKey = JSON.stringify(this.#availableCommands)
    const nextKey = JSON.stringify(normalized)
    if (prevKey === nextKey) return
    this.#availableCommands = normalized
    this.#onAvailableCommands?.(this.availableCommands)
  }

  #cacheKey(): string {
    return JSON.stringify({
      command: this.#config.command,
      args: this.#config.args,
      models: this.#config.models ?? null,
    })
  }

  #snapshotDiscovery(): CachedModelDiscovery {
    const thoughtLevelsByModel: Record<string, ModelOption[]> = {}
    for (const [model, levels] of this.#thoughtLevelsByModel.entries()) {
      thoughtLevelsByModel[model] = levels
    }
    return {
      cachedAt: Date.now(),
      modelConfigId: this.#modelConfigId,
      currentModel: this.#currentModel,
      models: this.#modelOptions,
      thoughtLevelConfigId: this.#thoughtLevelConfigId,
      currentThoughtLevel: this.#currentThoughtLevel,
      thoughtLevels: this.#thoughtLevelOptions,
      thoughtLevelsByModel,
      ...(this.#modeConfigId ? { modeConfigId: this.#modeConfigId } : {}),
      ...(this.#currentMode ? { currentMode: this.#currentMode } : {}),
      ...(this.#modeOptions.length > 0 ? { modes: this.#modeOptions } : {}),
      ...(this.#usesLegacyModes ? { usesLegacyModes: true } : {}),
      ...(this.#availableCommands.length > 0 ? { availableCommands: this.#availableCommands } : {}),
    }
  }

  #applyCachedDiscovery(cached: CachedModelDiscovery): void {
    this.#modelConfigId = cached.modelConfigId
    this.#currentModel = cached.currentModel
    this.#modelOptions = cached.models.map((item) => ({ ...item }))
    this.#thoughtLevelConfigId = cached.thoughtLevelConfigId
    this.#currentThoughtLevel = cached.currentThoughtLevel
    this.#thoughtLevelOptions = cached.thoughtLevels.map((item) => ({ ...item }))
    this.#thoughtLevelsByModel.clear()
    for (const [model, levels] of Object.entries(cached.thoughtLevelsByModel)) {
      this.#thoughtLevelsByModel.set(model, levels.map((item) => ({ ...item })))
    }
    this.#modeConfigId = cached.modeConfigId
    this.#currentMode = cached.currentMode
    this.#modeOptions = (cached.modes ?? []).map((item) => ({ ...item }))
    this.#usesLegacyModes = cached.usesLegacyModes === true
    if (Array.isArray(cached.availableCommands) && cached.availableCommands.length > 0) {
      this.#captureAvailableCommands(cached.availableCommands)
    }
  }
}

interface CachedModelDiscovery {
  cachedAt: number
  modelConfigId?: string
  currentModel?: string
  models: ModelOption[]
  thoughtLevelConfigId?: string
  currentThoughtLevel?: string
  thoughtLevels: ModelOption[]
  thoughtLevelsByModel: Record<string, ModelOption[]>
  modeConfigId?: string
  currentMode?: string
  modes?: ModelOption[]
  usesLegacyModes?: boolean
  availableCommands?: AvailableCommand[]
}

const MODEL_CACHE_PATH = join(homedir(), ".cache", "opencode-pure-acp", "models.json")

async function readModelCache(key: string, ttlMs: number): Promise<CachedModelDiscovery | undefined> {
  try {
    const raw = await fs.readFile(MODEL_CACHE_PATH, "utf8")
    const parsed = JSON.parse(raw) as Record<string, CachedModelDiscovery>
    const entry = parsed?.[key]
    if (!entry || typeof entry.cachedAt !== "number" || !Array.isArray(entry.models)) return undefined
    if (Date.now() - entry.cachedAt > ttlMs) return undefined
    return entry
  } catch {
    return undefined
  }
}

async function writeModelCache(key: string, entry: CachedModelDiscovery): Promise<void> {
  try {
    let store: Record<string, CachedModelDiscovery> = {}
    try {
      const existing = JSON.parse(await fs.readFile(MODEL_CACHE_PATH, "utf8"))
      if (existing && typeof existing === "object" && !Array.isArray(existing)) {
        store = existing as Record<string, CachedModelDiscovery>
      }
    } catch {
      // Cache does not exist yet or is corrupt; overwrite cleanly.
    }
    store[key] = entry
    await fs.mkdir(dirname(MODEL_CACHE_PATH), { recursive: true })
    await fs.writeFile(MODEL_CACHE_PATH, JSON.stringify(store, null, 2), "utf8")
  } catch {
    // Best-effort cache write.
  }
}

async function buildPrompt(
  text: string,
  files: string[] | undefined,
  images: PromptImage[] | undefined,
  audio: PromptAudio[] | undefined,
  documents: PromptDocument[] | undefined,
  cwd: string,
  init: InitializeResult | undefined,
): Promise<ContentBlock[]> {
  const blocks: ContentBlock[] = [{ type: "text", text }]
  const embedded = init?.agentCapabilities?.promptCapabilities?.embeddedContext === true
  const imageSupported = init?.agentCapabilities?.promptCapabilities?.image === true
  const audioSupported = init?.agentCapabilities?.promptCapabilities?.audio === true

  for (const image of images ?? []) {
    if (imageSupported) {
      blocks.push({ type: "image", data: image.data, mimeType: image.mimeType })
    } else {
      blocks.push({ type: "text", text: `[attached image: ${image.mimeType}]` })
    }
  }

  for (const clip of audio ?? []) {
    if (audioSupported) {
      blocks.push({ type: "audio", data: clip.data, mimeType: clip.mimeType })
    } else {
      blocks.push({ type: "text", text: `[attached audio: ${clip.mimeType}]` })
    }
  }

  for (const doc of documents ?? []) {
    if (embedded && typeof doc.text === "string" && doc.text.length <= 512_000) {
      blocks.push({
        type: "resource",
        resource: {
          uri: doc.uri ?? `attachment://${encodeURIComponent(doc.name)}`,
          mimeType: doc.mimeType,
          text: doc.text,
        },
      })
    } else if (doc.uri) {
      blocks.push({ type: "resource_link", uri: doc.uri, name: doc.name, mimeType: doc.mimeType })
    } else {
      blocks.push({ type: "text", text: `[attached file: ${doc.name} (${doc.mimeType})]` })
    }
  }

  for (const file of files ?? []) {
    const path = isAbsolute(file) ? file : resolve(cwd, file)
    const info = await fs.stat(path).catch(() => undefined)
    if (!info?.isFile()) {
      blocks.push({ type: "resource_link", uri: pathToUri(path), name: basename(path) })
      continue
    }
    if (embedded && info.size <= 512_000) {
      const content = await fs.readFile(path, "utf8").catch(() => undefined)
      if (content !== undefined && !content.includes("\u0000")) {
        blocks.push({
          type: "resource",
          resource: { uri: pathToUri(path), mimeType: mimeType(path), text: content },
        })
        continue
      }
    }
    blocks.push({ type: "resource_link", uri: pathToUri(path), name: basename(path) })
  }

  return blocks
}

function pathToUri(path: string): string {
  const encoded = path.split("/").map(encodeURIComponent).join("/")
  return `file://${encoded}`
}

const MIME_TYPES: Record<string, string> = {
  ".ts": "text/typescript",
  ".tsx": "text/typescript",
  ".js": "text/javascript",
  ".jsx": "text/javascript",
  ".json": "application/json",
  ".md": "text/markdown",
  ".py": "text/x-python",
  ".go": "text/x-go",
  ".rs": "text/x-rust",
  ".java": "text/x-java",
  ".rb": "text/x-ruby",
  ".css": "text/css",
  ".html": "text/html",
  ".yml": "text/yaml",
  ".yaml": "text/yaml",
  ".toml": "application/toml",
  ".sh": "text/x-shellscript",
}

function mimeType(path: string): string {
  return MIME_TYPES[extname(path).toLowerCase()] ?? "text/plain"
}

function textOf(content: any): string {
  if (!content) return ""
  if (typeof content === "string") return content
  if (Array.isArray(content)) return content.map(textOf).filter(Boolean).join("")
  if (content.type === "text" && typeof content.text === "string") return content.text
  if (content.type === "thinking" && typeof content.thinking === "string") return content.thinking
  if (typeof content.text === "string") return content.text
  if (typeof content.thinking === "string") return content.thinking
  if (content.type === "resource" && typeof content.resource?.text === "string") return content.resource.text
  return ""
}

function supportsSessionResume(init: InitializeResult | undefined): boolean {
  const caps = init?.agentCapabilities?.sessionCapabilities as Record<string, unknown> | undefined
  return caps?.resume !== undefined && caps?.resume !== null
}

function supportsSessionLoad(init: InitializeResult | undefined): boolean {
  const agentCaps = init?.agentCapabilities as Record<string, unknown> | undefined
  if (agentCaps?.loadSession === true) return true
  const sessionCaps = agentCaps?.sessionCapabilities as Record<string, unknown> | undefined
  return sessionCaps?.load !== undefined && sessionCaps?.load !== null
}

function supportsAdditionalDirectories(init: InitializeResult | undefined): boolean {
  const agentCaps = init?.agentCapabilities as Record<string, unknown> | undefined
  const sessionCaps = agentCaps?.sessionCapabilities as Record<string, unknown> | undefined
  if (sessionCaps?.additionalDirectories !== undefined && sessionCaps?.additionalDirectories !== null) {
    return true
  }
  const snakeSessionCaps = agentCaps?.session_capabilities as Record<string, unknown> | undefined
  return snakeSessionCaps?.additionalDirectories !== undefined && snakeSessionCaps?.additionalDirectories !== null
}

function asConfigOptions(value: unknown): SessionConfigOption[] | undefined {
  return Array.isArray(value) ? (value as SessionConfigOption[]) : undefined
}

function extractLegacyCurrentMode(value: unknown): string | undefined {
  if (!value || typeof value !== "object") return undefined
  const current = (value as { currentModeId?: unknown }).currentModeId
  return typeof current === "string" && current.trim() ? current.trim() : undefined
}

function extractLegacyModes(value: unknown): { currentMode?: string; options: ModelOption[] } | undefined {
  if (!value || typeof value !== "object") return undefined
  const record = value as { currentModeId?: unknown; availableModes?: unknown }
  const currentMode = extractLegacyCurrentMode(record)
  const options: ModelOption[] = []
  if (Array.isArray(record.availableModes)) {
    for (const entry of record.availableModes) {
      if (!entry || typeof entry !== "object") continue
      const item = entry as { id?: unknown; name?: unknown; description?: unknown }
      if (typeof item.id !== "string" || !item.id.trim()) continue
      options.push({
        value: item.id.trim(),
        name: typeof item.name === "string" && item.name.trim() ? item.name.trim() : item.id.trim(),
        ...(typeof item.description === "string" && item.description.trim()
          ? { description: item.description.trim() }
          : {}),
      })
    }
  }
  if (!currentMode && options.length === 0) return undefined
  return { ...(currentMode ? { currentMode } : {}), options }
}

function isRecoverableConnectionError(error: unknown): boolean {
  if (error instanceof AcpAbortError) return true
  const msg = errorMessage(error)
  return (
    msg.includes("ACP agent exited") ||
    msg.includes("ACP connection is closed") ||
    msg.includes("ACP agent is not running") ||
    msg.includes("ACP agent stdout closed") ||
    msg.includes("EPIPE")
  )
}

function extractChildSessionMeta(update: any): ChildSessionRef | undefined {
  const meta = update?._meta
  if (!meta || typeof meta !== "object") return undefined
  const child = (meta as Record<string, unknown>)["opencode/child-session"]
  if (!child || typeof child !== "object") return undefined
  const rec = child as Record<string, unknown>
  if (typeof rec.id !== "string" || !rec.id.trim()) return undefined
  return {
    id: rec.id.trim(),
    ...(typeof rec.parentID === "string" && rec.parentID.trim() ? { parentId: rec.parentID.trim() } : {}),
    ...(typeof rec.depth === "number" && Number.isFinite(rec.depth) ? { depth: rec.depth } : {}),
    ...(typeof rec.title === "string" && rec.title.trim() ? { title: rec.title.trim() } : {}),
  }
}

function mapSubagentStateStatus(state: any): {
  status: "running" | "idle" | "error" | "cancelled"
  stopReason?: string
} {
  if (!state || typeof state !== "object") return { status: "running" }
  const raw = typeof state.status === "string" ? state.status.toLowerCase() : typeof state.state === "string" ? state.state.toLowerCase() : ""
  const stopReason = typeof state.stopReason === "string" && state.stopReason.trim() ? state.stopReason.trim() : undefined
  if (raw === "idle" || raw === "completed" || raw === "done") {
    if (stopReason === "cancelled" || stopReason === "canceled") return { status: "cancelled", stopReason }
    return { status: "idle", ...(stopReason ? { stopReason } : {}) }
  }
  if (raw === "error" || raw === "failed") return { status: "error", ...(stopReason ? { stopReason } : {}) }
  if (raw === "cancelled" || raw === "canceled") return { status: "cancelled", ...(stopReason ? { stopReason } : {}) }
  return { status: "running" }
}

function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message
  return String(error)
}
