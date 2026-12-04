import { promises as fs } from "node:fs"
import { homedir } from "node:os"
import { basename, dirname, extname, isAbsolute, join, resolve } from "node:path"
import { AcpConnection } from "./acp/connection"
import {
  AcpAbortError,
  AcpRpcError,
  AcpTimeoutError,
  flattenConfigOptions,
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

export interface PromptInput {
  prompt: string
  /** Full conversation replay prompt used automatically if session resume fails and a fresh session is created. */
  fallbackPrompt?: string
  session: string
  cwd: string
  files?: string[]
  images?: PromptImage[]
  /** Images matching `fallbackPrompt`, used if session resume falls back to a fresh session. */
  fallbackImages?: PromptImage[]
  timeout?: number
  newSession?: boolean
  /** Whether to persist this session ID on disk for resume across reloads (default true). */
  persist?: boolean
  /** ACP model value to select for this session before prompting. */
  model?: string
  /** ACP thinking / effort level value to select for this session before prompting. */
  thoughtLevel?: string
  signal?: AbortSignal
  permission: (request: PermissionRequest) => Promise<PermissionOutcome>
  elicitation?: (request: ElicitationRequest) => Promise<ElicitationResponse>
  onEvent?: (event: PromptEvent) => void
}

export type PromptEvent =
  | { type: "text"; text: string }
  | { type: "thought"; text: string }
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
    }
  | {
      type: "plan"
      planId: string
      entries?: PlanEntry[]
      markdown?: string
      removed?: boolean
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
  modelCount: number
  thoughtLevelCount: number
  lastError?: string
}

export type AgentStatus = "idle" | "starting" | "ready" | "failed"

interface SessionState {
  sessionId: string
  cwd: string
  turns: number
  createdAt: string
  model?: string
  thoughtLevel?: string
}

export interface AgentRegistryOptions {
  /** Mirrored OpenCode skills root passed via ACP `additionalDirectories` when supported. */
  skillsDir?: string
  /** Whether to advertise ACP `clientCapabilities.elicitation.form` on spawned connections. */
  advertiseElicitation?: boolean
  /** Invoked whenever an agent advertises an updated list of ACP slash commands. */
  onAvailableCommands?: (agent: string, commands: AvailableCommand[]) => void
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
          sessionStore: this.sessionStore,
          ...(skillsEnabled && options?.skillsDir ? { skillsDir: options.skillsDir } : {}),
          advertiseElicitation: options?.advertiseElicitation ?? config.elicitation ?? false,
          ...(options?.onAvailableCommands
            ? {
                onAvailableCommands: (commands: AvailableCommand[]) =>
                  options.onAvailableCommands!(agent.name, commands),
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
  readonly #sessionStore: SessionStore
  readonly #skillsDir?: string
  readonly #advertiseElicitation: boolean
  readonly #onAvailableCommands?: (commands: AvailableCommand[]) => void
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
  #sessionQueues = new Map<string, { tail: Promise<unknown>; depth: number }>()
  #activeTurns = new Map<string, { label: string; sessionId: string; controller: AbortController }>()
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
  #modelDiscovery?: Promise<ModelOption[]>

  constructor(
    config: AcpAgentConfig,
    timeout: number,
    log: (level: "info" | "warn" | "error", message: string) => void,
    options?: {
      maxTimeout?: number
      modelCacheTtlMs?: number
      sessionStore?: SessionStore
      skillsDir?: string
      advertiseElicitation?: boolean
      onAvailableCommands?: (commands: AvailableCommand[]) => void
    },
  ) {
    this.name = config.name
    this.#config = config
    this.#timeout = timeout
    this.#maxTimeout = options?.maxTimeout ?? 0
    this.#modelCacheTtlMs = options?.modelCacheTtlMs ?? 0
    this.#sessionStore = options?.sessionStore ?? new SessionStore({ ttlMs: 0 })
    this.#skillsDir = options?.skillsDir
    this.#advertiseElicitation = options?.advertiseElicitation ?? false
    this.#onAvailableCommands = options?.onAvailableCommands
    this.#log = log
  }

  get permission(): string {
    return this.#config.permission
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

  get availableCommands(): AvailableCommand[] {
    return this.#availableCommands.map((cmd) => ({ ...cmd }))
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
      modelCount: this.#modelOptions.length,
      thoughtLevelCount: this.#thoughtLevelOptions.length,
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
      const active = this.#activeTurns.get(label)
      if (!active) return false
      this.#connection?.cancel(active.sessionId)
      active.controller.abort()
      return true
    }
    if (this.#activeTurns.size === 0) return false
    for (const active of this.#activeTurns.values()) {
      this.#connection?.cancel(active.sessionId)
      active.controller.abort()
    }
    return true
  }

  async reset(label: string): Promise<boolean> {
    await this.cancel(label)
    const existing = this.#sessions.get(label)
    const deleted = this.#sessions.delete(label)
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
      )
      session = ensured.session
      fresh = ensured.fresh
    } catch (error) {
      if (!connection.alive || isRecoverableConnectionError(error)) {
        this.#dropConnection(connection, error)
      } else if (error instanceof AcpRpcError || error instanceof AcpTimeoutError) {
        this.#sessions.delete(input.session)
      }
      throw error
    }
    const controller = new AbortController()
    const onAbort = () => controller.abort()
    input.signal?.addEventListener("abort", onAbort, { once: true })
    const turn = { label: input.session, sessionId: session.sessionId, controller }
    this.#activeTurns.set(input.session, turn)
    this.#permissions.set(session.sessionId, input.permission)
    if (input.elicitation) {
      this.#elicitations.set(session.sessionId, input.elicitation)
    }

    let emittedOutput = false
    const useFallback = fresh && !input.newSession && input.fallbackPrompt !== undefined
    const promptText = useFallback ? input.fallbackPrompt! : input.prompt
    const promptImages = useFallback ? input.fallbackImages : input.images

    try {
      const prompt = await buildPrompt(promptText, input.files, promptImages, input.cwd, connection.init)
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
          if (update?.sessionUpdate === "agent_message_chunk") {
            const text = textOf(update.content)
            if (text) {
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
            update?.sessionUpdate === "plan_update"
          ) {
            emittedOutput = true
          }
          this.#forward(update, input.onEvent)
        },
      })
      session.turns++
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
        ...(connection.init?.agentInfo ? { agentInfo: connection.init.agentInfo } : {}),
      }
    } catch (error) {
      if (error instanceof AcpTimeoutError) {
        this.#sessions.delete(input.session)
        if (!connection.alive) this.#dropConnection(connection, error)
      } else if (!connection.alive || isRecoverableConnectionError(error)) {
        this.#dropConnection(connection, error)
      } else if (error instanceof AcpRpcError) {
        this.#sessions.delete(input.session)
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
      if (this.#activeTurns.get(input.session) === turn) {
        this.#activeTurns.delete(input.session)
      }
    }
  }

  #forward(update: any, onEvent?: (event: PromptEvent) => void): void {
    if (update?.sessionUpdate === "config_option_update") {
      const options = asConfigOptions(update.configOptions)
      const modelOpt = modelConfigOption(options)
      this.#captureModelOptions(modelOpt)
      this.#captureThoughtLevelOptions(
        thoughtLevelConfigOption(options),
        typeof modelOpt?.currentValue === "string" ? modelOpt.currentValue : undefined,
      )
      return
    }
    if (!onEvent) return
    switch (update?.sessionUpdate) {
      case "agent_message_chunk": {
        const text = textOf(update.content)
        if (text) onEvent({ type: "text", text })
        return
      }
      case "agent_thought_chunk": {
        const text = textOf(update.content)
        if (text) onEvent({ type: "thought", text })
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
        })
        return
      }
      case "plan": {
        if (!Array.isArray(update.entries)) return
        onEvent({
          type: "plan",
          planId: "default",
          entries: update.entries,
        })
        return
      }
      case "plan_update": {
        const plan = update.plan
        if (!plan || typeof plan !== "object") return
        const planId = typeof plan.planId === "string" && plan.planId ? plan.planId : "default"
        if (plan.type === "items" && Array.isArray(plan.entries)) {
          onEvent({ type: "plan", planId, entries: plan.entries })
        } else if (plan.type === "markdown" && typeof plan.content === "string") {
          onEvent({ type: "plan", planId, markdown: plan.content })
        }
        return
      }
      case "plan_removed": {
        const planId = typeof update.planId === "string" && update.planId ? update.planId : "default"
        onEvent({ type: "plan", planId, removed: true })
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
    }
    this.#status = "starting"
    this.#lastError = undefined
    this.#connecting = (async () => {
      const connection = new AcpConnection({
        command: this.#config.command,
        args: this.#config.args,
        env: this.#config.env,
        ...(this.#config.cwd ? { cwd: this.#config.cwd } : {}),
        clientInfo: { name: "opencode-pure-acp", title: "OpenCode Pure ACP", version: "0.1.0" },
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
  ): Promise<{ session: SessionState; fresh: boolean }> {
    const existing = this.#sessions.get(label)
    if (existing && existing.cwd === cwd && !forceNew) {
      await this.#applyModel(connection, existing, model ?? this.#config.model)
      await this.#applyThoughtLevel(connection, existing, thoughtLevel ?? this.#config.thoughtLevel)
      if (persist) await this.#persistSession(label, existing)
      return { session: existing, fresh: false }
    }

    if (existing) {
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
      )
      if (resumed) return { session: resumed, fresh: false }
    }

    const created = await connection.newSession({
      cwd,
      ...(systemPrompt ? { systemPrompt } : {}),
      ...(additionalDirectories?.length ? { additionalDirectories } : {}),
    })
    const configOptions = asConfigOptions((created as { configOptions?: unknown }).configOptions)
    const option = modelConfigOption(configOptions)
    const thoughtOpt = thoughtLevelConfigOption(configOptions)
    this.#captureModelOptions(option)
    this.#captureThoughtLevelOptions(thoughtOpt, typeof option?.currentValue === "string" ? option.currentValue : undefined)
    const state: SessionState = {
      sessionId: created.sessionId,
      cwd,
      turns: 0,
      createdAt: new Date().toISOString(),
      ...(option && typeof option.currentValue === "string" ? { model: option.currentValue } : {}),
      ...(thoughtOpt && typeof thoughtOpt.currentValue === "string" ? { thoughtLevel: thoughtOpt.currentValue } : {}),
    }
    this.#sessions.set(label, state)
    await this.#applyModel(connection, state, model ?? this.#config.model)
    await this.#applyThoughtLevel(connection, state, thoughtLevel ?? this.#config.thoughtLevel)
    if (persist) await this.#persistSession(label, state)
    return { session: state, fresh: true }
  }

  async #tryResumeSession(
    connection: AcpConnection,
    label: string,
    cwd: string,
    systemPrompt: { mode: "append"; content: ContentBlock[] } | undefined,
    additionalDirectories: string[] | undefined,
    model: string | undefined,
    thoughtLevel: string | undefined,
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
    this.#captureModelOptions(option)
    this.#captureThoughtLevelOptions(thoughtOpt, typeof option?.currentValue === "string" ? option.currentValue : undefined)
    const resolvedModel = typeof option?.currentValue === "string" ? option.currentValue : saved.model
    const resolvedThought = typeof thoughtOpt?.currentValue === "string" ? thoughtOpt.currentValue : saved.thoughtLevel

    const state: SessionState = {
      sessionId: saved.sessionId,
      cwd,
      turns: saved.turns,
      createdAt: saved.createdAt,
      ...(resolvedModel ? { model: resolvedModel } : {}),
      ...(resolvedThought ? { thoughtLevel: resolvedThought } : {}),
    }
    this.#sessions.set(label, state)
    await this.#applyModel(connection, state, model ?? this.#config.model)
    await this.#applyThoughtLevel(connection, state, thoughtLevel ?? this.#config.thoughtLevel)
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
  cwd: string,
  init: InitializeResult | undefined,
): Promise<ContentBlock[]> {
  const blocks: ContentBlock[] = [{ type: "text", text }]
  const embedded = init?.agentCapabilities?.promptCapabilities?.embeddedContext === true
  const imageSupported = init?.agentCapabilities?.promptCapabilities?.image === true

  for (const image of images ?? []) {
    if (imageSupported) {
      blocks.push({ type: "image", data: image.data, mimeType: image.mimeType })
    } else {
      blocks.push({ type: "text", text: `[attached image: ${image.mimeType}]` })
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

function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message
  return String(error)
}
