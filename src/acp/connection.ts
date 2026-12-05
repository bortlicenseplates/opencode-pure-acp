import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process"
import { promises as fs } from "node:fs"
import { dirname, isAbsolute, relative, resolve } from "node:path"
import {
  PROTOCOL_VERSION,
  RequestError,
  client as createAcpClient,
  methods,
  ndJsonStream,
  type ClientConnection,
  type RequestPermissionOutcome,
  type SessionUpdate,
  type SetSessionConfigOptionRequest,
} from "@agentclientprotocol/sdk/unstable"
import {
  AcpAbortError,
  AcpRpcError,
  AcpTimeoutError,
  type AvailableCommand,
  type ContentBlock,
  type ElicitationRequest,
  type ElicitationResponse,
  type InitializeResult,
  type PermissionOutcome,
  type PermissionRequest,
  type PromptResult,
  type SessionConfigOption,
  type SessionConfigResult,
  type SystemPrompt,
} from "./protocol"
import { TerminalManager } from "./terminals"

export interface AcpConnectionOptions {
  command: string
  args?: string[]
  cwd?: string
  env?: Record<string, string>
  clientInfo: { name: string; title?: string; version: string }
  /** Allow agent `fs/read_text_file` & `fs/write_text_file` outside session roots (default true). */
  allowPathsOutsideCwd?: boolean
  /** Initial allowed root directories when `allowPathsOutsideCwd` is false. */
  allowedRoots?: string[]
  onPermission?: (request: PermissionRequest) => Promise<PermissionOutcome> | PermissionOutcome
  onElicitation?: (request: ElicitationRequest) => Promise<ElicitationResponse> | ElicitationResponse
  onAvailableCommands?: (sessionId: string, commands: AvailableCommand[]) => void
  /** Connection-wide listener receiving all `session/update` notifications, including unsolicited ones. */
  onSessionUpdate?: (sessionId: string, update: SessionUpdate) => void
  onLog?: (level: "info" | "warn" | "error", message: string) => void
}

type UpdateListener = (update: SessionUpdate) => void

export interface IdleController {
  touch: () => void
  pause: () => void
  resume: () => void
}

export interface RequestOptions {
  /** Wall-clock timeout in milliseconds (0 disables). */
  timeout?: number
  /** Inactivity timeout in milliseconds (0 disables); reset via `onActivityHook`. */
  idleTimeout?: number
  /** Hard wall-clock cap in milliseconds when using `idleTimeout` (0 disables). */
  maxTimeout?: number
  /** Invoked before rejecting when a timeout fires. */
  onTimeout?: () => void
  /** Receives controls to touch, pause, or resume `idleTimeout`. */
  onActivityHook?: (controls: IdleController) => void
}

export interface NewSessionOptions {
  cwd: string
  mcpServers?: never[]
  systemPrompt?: SystemPrompt
  additionalDirectories?: string[]
}

/**
 * ACP client powered by the official `@agentclientprotocol/sdk`.
 * Speaks newline-delimited JSON-RPC 2.0 over the spawned agent's stdio and
 * handles client-side filesystem, terminal, permission, and session/update
 * callbacks.
 */
export class AcpConnection {
  readonly command: string
  #proc: ChildProcessWithoutNullStreams
  #sdk: ClientConnection
  #listeners = new Map<string, Set<UpdateListener>>()
  #idleControllers = new Map<string, Set<IdleController>>()
  #userWaitCounts = new Map<string, number>()
  #allowedRoots = new Set<string>()
  #cancelled = new Set<string>()
  #terminals = new TerminalManager()
  #options: AcpConnectionOptions
  #closed = false
  #closeReason?: Error
  #exitResolve!: (error: Error) => void
  readonly exited: Promise<Error>

  init?: InitializeResult

  constructor(options: AcpConnectionOptions) {
    this.#options = options
    if (options.cwd) this.#allowedRoots.add(resolve(options.cwd))
    for (const root of options.allowedRoots ?? []) {
      if (root.trim()) this.#allowedRoots.add(resolve(root.trim()))
    }
    this.command = [options.command, ...(options.args ?? [])].join(" ")
    this.#proc = spawn(options.command, options.args ?? [], {
      cwd: options.cwd,
      // Mark spawned agents so their plugin instances do not discover models
      // and spawn another ACP agent recursively.
      env: { ...process.env, ...options.env, OPENCODE_ACP_CLIENT: "1" },
      stdio: ["pipe", "pipe", "pipe"],
    })

    this.exited = new Promise<Error>((resolve) => {
      this.#exitResolve = resolve
    })

    this.#proc.stdin.on("error", (error) => this.#die(error, true))
    this.#proc.stdout.on("error", (error) => this.#die(error, true))
    this.#proc.stderr.on("error", () => {})
    this.#proc.stderr.on("data", (chunk: Buffer) => {
      const text = chunk.toString("utf8").trimEnd()
      if (text) this.#log("info", text)
    })

    this.#proc.on("error", (error) => this.#die(error))
    this.#proc.on("exit", (code, signal) => {
      this.#die(new Error(`ACP agent exited (code=${code ?? "null"}, signal=${signal ?? "null"})`))
    })

    const app = createAcpClient({ name: options.clientInfo.name })
      .onRequest(methods.client.fs.readTextFile, ({ params }) => this.#readTextFile(params))
      .onRequest(methods.client.fs.writeTextFile, async ({ params }) => {
        await this.#writeTextFile(params)
        return {}
      })
      .onRequest(methods.client.terminal.create, ({ params }) =>
        this.#terminals.create({
          command: params.command,
          ...(params.args ? { args: params.args } : {}),
          ...(params.env ? { env: params.env } : {}),
          ...(params.cwd ? { cwd: params.cwd } : {}),
          ...(typeof params.outputByteLimit === "number" ? { outputByteLimit: params.outputByteLimit } : {}),
        }),
      )
      .onRequest(methods.client.terminal.output, ({ params }) => this.#terminals.output(params.terminalId))
      .onRequest(methods.client.terminal.waitForExit, ({ params }) => this.#terminals.waitForExit(params.terminalId))
      .onRequest(methods.client.terminal.kill, ({ params }) => {
        this.#terminals.kill(params.terminalId)
        return {}
      })
      .onRequest(methods.client.terminal.release, ({ params }) => {
        this.#terminals.release(params.terminalId)
        return {}
      })
      .onRequest(methods.client.session.requestPermission, async ({ params }) => ({
        outcome: await this.#permissionOutcome(params),
      }))
      .onRequest(methods.client.elicitation.create, async ({ params }) => this.#elicitationOutcome(params))
      .onNotification(methods.client.session.update, ({ params }) => {
        if (params.update.sessionUpdate === "available_commands_update" && Array.isArray(params.update.availableCommands)) {
          try {
            this.#options.onAvailableCommands?.(params.sessionId, params.update.availableCommands)
          } catch (error) {
            this.#log("error", `available_commands_update listener failed: ${errorMessage(error)}`)
          }
        }
        try {
          this.#options.onSessionUpdate?.(params.sessionId, params.update)
        } catch (error) {
          this.#log("error", `global session update listener failed: ${errorMessage(error)}`)
        }
        const set = this.#listeners.get(params.sessionId)
        if (!set) return
        for (const listener of set) {
          try {
            listener(params.update)
          } catch (error) {
            this.#log("error", `session update listener failed: ${errorMessage(error)}`)
          }
        }
      })
      .onNotification(methods.client.elicitation.complete, () => {})
      .onNotification("*", () => {})

    const stream = ndJsonStream(nodeStdinToWeb(this.#proc), nodeStdoutToWeb(this.#proc))
    this.#sdk = app.connect(stream)

    void this.#sdk.closed.then(() => {
      this.#die(new Error("ACP agent stdout closed"), true)
    })
  }

  get closed(): boolean {
    return this.#closed
  }

  get alive(): boolean {
    return !this.#closed && this.#proc.exitCode === null
  }

  async initialize(options?: { timeout?: number }): Promise<InitializeResult> {
    const result = await this.#send<InitializeResult>(
      () =>
        this.#sdk.agent.request(methods.agent.initialize, {
          protocolVersion: PROTOCOL_VERSION,
          clientCapabilities: {
            fs: { readTextFile: true, writeTextFile: true },
            terminal: true,
            ...(this.#options.onElicitation ? { elicitation: { form: {} } } : {}),
          },
          clientInfo: {
            name: this.#options.clientInfo.name,
            version: this.#options.clientInfo.version,
            ...(this.#options.clientInfo.title ? { title: this.#options.clientInfo.title } : {}),
          },
        }),
      { timeout: options?.timeout ?? 60_000 },
      "initialize",
    )

    if (result.protocolVersion !== PROTOCOL_VERSION) {
      throw new Error(
        `ACP agent speaks protocol version ${result.protocolVersion}, this client speaks version ${PROTOCOL_VERSION}`,
      )
    }
    this.init = result
    return result
  }

  async authenticate(methodId: string): Promise<void> {
    await this.#send(
      () => this.#sdk.agent.request(methods.agent.authenticate, { methodId }),
      { timeout: 120_000 },
      "authenticate",
    )
  }

  addAllowedRoot(dir: string): void {
    if (dir.trim()) this.#allowedRoots.add(resolve(dir.trim()))
  }

  peekTerminalOutput(terminalId: string): { output: string; truncated: boolean; exitStatus?: { exitCode?: number | null; signal?: string | null } } | undefined {
    return this.#terminals.peek(terminalId)
  }

  async newSession(options: NewSessionOptions): Promise<{ sessionId: string; [key: string]: unknown }> {
    this.addAllowedRoot(options.cwd)
    for (const dir of options.additionalDirectories ?? []) this.addAllowedRoot(dir)
    const result = await this.#send(
      () =>
        this.#sdk.agent.request(methods.agent.session.new, {
          cwd: options.cwd,
          mcpServers: options.mcpServers ?? [],
          ...(options.additionalDirectories?.length ? { additionalDirectories: options.additionalDirectories } : {}),
          ...(options.systemPrompt ? { systemPrompt: options.systemPrompt } : {}),
        }),
      { timeout: 120_000 },
      "session/new",
    )
    if (!result?.sessionId) throw new Error("ACP agent returned no sessionId for session/new")
    return result
  }

  async setSessionMode(sessionId: string, modeId: string): Promise<void> {
    await this.#send(
      () => this.#sdk.agent.request(methods.agent.session.setMode, { sessionId, modeId }),
      { timeout: 120_000 },
      "session/set_mode",
    )
  }

  async setSessionConfigOption(
    sessionId: string,
    configId: string,
    value: string | boolean,
    type?: "select" | "boolean",
  ): Promise<SessionConfigResult> {
    const params: SetSessionConfigOptionRequest =
      type === "boolean" || typeof value === "boolean"
        ? { sessionId, configId, type: "boolean", value: Boolean(value) }
        : { sessionId, configId, value: String(value) }

    return this.#send(
      () => this.#sdk.agent.request(methods.agent.session.setConfigOption, params),
      { timeout: 120_000 },
      "session/set_config_option",
    )
  }

  async closeSession(sessionId: string): Promise<void> {
    await this.#send(
      () => this.#sdk.agent.request(methods.agent.session.close, { sessionId }),
      { timeout: 30_000 },
      "session/close",
    )
  }

  async resumeSession(
    sessionId: string,
    options: NewSessionOptions,
  ): Promise<{ configOptions?: SessionConfigOption[] | null; [key: string]: unknown }> {
    this.addAllowedRoot(options.cwd)
    for (const dir of options.additionalDirectories ?? []) this.addAllowedRoot(dir)
    const result = await this.#send(
      () =>
        this.#sdk.agent.request(methods.agent.session.resume, {
          sessionId,
          cwd: options.cwd,
          mcpServers: options.mcpServers ?? [],
          ...(options.additionalDirectories?.length ? { additionalDirectories: options.additionalDirectories } : {}),
          ...(options.systemPrompt ? { systemPrompt: options.systemPrompt } : {}),
        }),
      { timeout: 120_000 },
      "session/resume",
    )
    return (result ?? {}) as { configOptions?: SessionConfigOption[] | null; [key: string]: unknown }
  }

  async loadSession(
    sessionId: string,
    options: NewSessionOptions,
  ): Promise<{ configOptions?: SessionConfigOption[] | null; [key: string]: unknown }> {
    this.addAllowedRoot(options.cwd)
    for (const dir of options.additionalDirectories ?? []) this.addAllowedRoot(dir)
    const result = await this.#send(
      () =>
        this.#sdk.agent.request(methods.agent.session.load, {
          sessionId,
          cwd: options.cwd,
          mcpServers: options.mcpServers ?? [],
          ...(options.additionalDirectories?.length ? { additionalDirectories: options.additionalDirectories } : {}),
          ...(options.systemPrompt ? { systemPrompt: options.systemPrompt } : {}),
        }),
      { timeout: 120_000 },
      "session/load",
    )
    return (result ?? {}) as { configOptions?: SessionConfigOption[] | null; [key: string]: unknown }
  }

  async prompt(input: {
    sessionId: string
    prompt: ContentBlock[]
    signal?: AbortSignal
    timeout?: number
    maxTimeout?: number
    onUpdate?: (update: SessionUpdate) => void
  }): Promise<PromptResult> {
    const { sessionId, prompt } = input
    const stopListening = input.onUpdate ? this.onSessionUpdate(sessionId, input.onUpdate) : () => {}

    let text = ""
    let thought = ""
    let lastMessageId: string | undefined
    let lastThoughtMessageId: string | undefined
    let usage: PromptResult["usage"]
    let idleControl: IdleController | undefined
    let timedOut = false
    const toolCalls = new Map<string, { id: string; title: string; status: string; kind?: string }>()

    const collect = this.onSessionUpdate(sessionId, (update) => {
      idleControl?.touch()
      const meta = (update as { _meta?: Record<string, unknown> })._meta
      if (meta && typeof meta === "object" && meta["opencode/child-session"]) {
        // Child-session updates belong to the child transcript, not the parent's final text/tool summary.
        return
      }
      switch (update.sessionUpdate) {
        case "agent_message_chunk": {
          const chunk = contentToText(update.content)
          if (!chunk) return
          const msgId = update.messageId ?? undefined
          if (msgId !== undefined && msgId !== lastMessageId && text.length > 0) text += "\n\n"
          lastMessageId = msgId
          text += chunk
          return
        }
        case "agent_thought_chunk": {
          const chunk = contentToText(update.content)
          if (!chunk) return
          const msgId = update.messageId ?? undefined
          if (msgId !== undefined && msgId !== lastThoughtMessageId && thought.length > 0) thought += "\n\n"
          lastThoughtMessageId = msgId
          thought += chunk
          return
        }
        case "tool_call": {
          toolCalls.set(update.toolCallId, {
            id: update.toolCallId,
            title: update.title || update.toolCallId,
            status: update.status ?? "pending",
            ...(update.kind ? { kind: update.kind } : {}),
          })
          return
        }
        case "tool_call_update": {
          const existing = toolCalls.get(update.toolCallId)
          if (!existing) {
            toolCalls.set(update.toolCallId, {
              id: update.toolCallId,
              title: update.title || update.toolCallId,
              status: update.status ?? "pending",
              ...(update.kind ? { kind: update.kind } : {}),
            })
            return
          }
          if (update.title) existing.title = update.title
          if (update.status) existing.status = update.status
          if (update.kind) existing.kind = update.kind
          return
        }
        case "usage_update": {
          usage = {
            ...(typeof update.used === "number" ? { used: update.used } : {}),
            ...(typeof update.size === "number" ? { size: update.size } : {}),
            ...(update.cost ? { cost: update.cost } : {}),
          }
          return
        }
        default:
          return
      }
    })

    const onAbort = () => {
      this.#cancelled.add(sessionId)
      this.cancel(sessionId)
    }
    if (input.signal) {
      if (input.signal.aborted) {
        onAbort()
      } else {
        input.signal.addEventListener("abort", onAbort, { once: true })
      }
    }

    try {
      const idleTimeout = input.timeout ?? 10 * 60_000
      const maxTimeout = input.maxTimeout ?? 0
      const result = await this.#send(
        () => this.#sdk.agent.request(methods.agent.session.prompt, { sessionId, prompt }),
        {
          idleTimeout,
          maxTimeout,
          onActivityHook: (controls) => {
            idleControl = controls
            this.#registerIdleController(sessionId, controls)
          },
          onTimeout: () => {
            timedOut = true
            this.#cancelled.add(sessionId)
            this.cancel(sessionId)
          },
        },
        "session/prompt",
      )

      const cancelled = this.#cancelled.has(sessionId)
      const rawStopReason = typeof result?.stopReason === "string" ? result.stopReason.trim() : ""
      return {
        stopReason: rawStopReason || (cancelled ? "cancelled" : "end_turn"),
        text,
        ...(thought ? { thought } : {}),
        toolCalls: [...toolCalls.values()],
        ...(usage ? { usage } : {}),
        cancelled,
      }
    } catch (error) {
      if (!timedOut && (input.signal?.aborted || this.#cancelled.has(sessionId))) {
        return {
          stopReason: "cancelled",
          text,
          ...(thought ? { thought } : {}),
          toolCalls: [...toolCalls.values()],
          ...(usage ? { usage } : {}),
          cancelled: true,
        }
      }
      throw error
    } finally {
      if (idleControl) {
        this.#unregisterIdleController(sessionId, idleControl)
        idleControl = undefined
      }
      input.signal?.removeEventListener("abort", onAbort)
      this.#cancelled.delete(sessionId)
      stopListening()
      collect()
    }
  }

  cancel(sessionId: string): void {
    this.#cancelled.add(sessionId)
    if (!this.alive) return
    void this.#sdk.agent.notify(methods.agent.session.cancel, { sessionId }).catch(() => {})
  }

  onSessionUpdate(sessionId: string, listener: UpdateListener): () => void {
    let set = this.#listeners.get(sessionId)
    if (!set) {
      set = new Set()
      this.#listeners.set(sessionId, set)
    }
    set.add(listener)
    return () => {
      set!.delete(listener)
      if (set!.size === 0) this.#listeners.delete(sessionId)
    }
  }

  async dispose(): Promise<void> {
    if (this.#closed) return
    this.#terminals.dispose()
    this.#die(new Error("ACP connection disposed"))
    const proc = this.#proc
    if (proc.exitCode === null) {
      try {
        proc.stdin.end()
      } catch {
        // ignore
      }
      proc.kill("SIGTERM")
      const timer = setTimeout(() => {
        if (proc.exitCode === null) proc.kill("SIGKILL")
      }, 2_000)
      timer.unref?.()
    }
    await this.exited.catch(() => {})
  }

  #send<T>(call: () => Promise<T>, options: RequestOptions, method: string): Promise<T> {
    if (!this.alive) {
      return Promise.reject(
        new AcpAbortError(this.#closed ? "ACP connection is closed" : "ACP agent is not running"),
      )
    }

    return new Promise<T>((resolve, reject) => {
      let settled = false
      let timer: ReturnType<typeof setTimeout> | undefined
      let maxTimer: ReturnType<typeof setTimeout> | undefined

      const cleanup = () => {
        if (timer) clearTimeout(timer)
        if (maxTimer) clearTimeout(maxTimer)
      }

      const finish = (err?: unknown, value?: T) => {
        if (settled) return
        settled = true
        cleanup()
        if (err !== undefined) reject(this.#normalizeError(err))
        else resolve(value as T)
      }

      const fireTimeout = (message: string) => {
        if (settled) return
        options.onTimeout?.()
        finish(new AcpTimeoutError(message))
      }

      if (options.idleTimeout && options.idleTimeout > 0) {
        const idleMs = options.idleTimeout
        let paused = false
        const armIdle = () => {
          if (timer) clearTimeout(timer)
          timer = undefined
          if (paused || settled) return
          timer = setTimeout(() => {
            fireTimeout(`${method} timed out after ${idleMs}ms of inactivity`)
          }, idleMs)
        }
        armIdle()
        options.onActivityHook?.({
          touch: () => {
            if (!settled && !paused) armIdle()
          },
          pause: () => {
            paused = true
            if (timer) {
              clearTimeout(timer)
              timer = undefined
            }
          },
          resume: () => {
            if (!paused) return
            paused = false
            if (!settled) armIdle()
          },
        })
      } else if (options.timeout && options.timeout > 0) {
        const timeoutMs = options.timeout
        timer = setTimeout(() => {
          fireTimeout(`${method} timed out after ${timeoutMs}ms`)
        }, timeoutMs)
      }

      if (options.maxTimeout && options.maxTimeout > 0) {
        const maxMs = options.maxTimeout
        maxTimer = setTimeout(() => {
          fireTimeout(`${method} exceeded max timeout of ${maxMs}ms`)
        }, maxMs)
      }

      call().then(
        (value) => finish(undefined, value),
        (error) => finish(error),
      )
    })
  }

  #normalizeError(error: unknown): Error {
    if (error instanceof AcpTimeoutError || error instanceof AcpRpcError || error instanceof AcpAbortError) {
      return error
    }
    if (error instanceof RequestError) {
      return new AcpRpcError({ code: error.code, message: error.message, data: error.data })
    }
    if (this.#closed) {
      return new AcpAbortError(`ACP agent exited: ${this.#closeReason?.message ?? errorMessage(error)}`)
    }
    return error instanceof Error ? error : new Error(String(error))
  }

  #registerIdleController(sessionId: string, controller: IdleController): void {
    let set = this.#idleControllers.get(sessionId)
    if (!set) {
      set = new Set()
      this.#idleControllers.set(sessionId, set)
    }
    set.add(controller)
    if ((this.#userWaitCounts.get(sessionId) ?? 0) > 0) {
      controller.pause()
    }
  }

  #unregisterIdleController(sessionId: string, controller: IdleController): void {
    const set = this.#idleControllers.get(sessionId)
    if (!set) return
    set.delete(controller)
    if (set.size === 0) this.#idleControllers.delete(sessionId)
  }

  #beginUserWait(sessionId: string | undefined): void {
    if (!sessionId) return
    const next = (this.#userWaitCounts.get(sessionId) ?? 0) + 1
    this.#userWaitCounts.set(sessionId, next)
    if (next === 1) {
      for (const controller of this.#idleControllers.get(sessionId) ?? []) {
        controller.pause()
      }
    }
  }

  #endUserWait(sessionId: string | undefined): void {
    if (!sessionId) return
    const prev = this.#userWaitCounts.get(sessionId) ?? 0
    if (prev <= 1) {
      this.#userWaitCounts.delete(sessionId)
      for (const controller of this.#idleControllers.get(sessionId) ?? []) {
        controller.resume()
      }
    } else {
      this.#userWaitCounts.set(sessionId, prev - 1)
    }
  }

  async #readTextFile(params: { path: string; line?: number | null; limit?: number | null }): Promise<{ content: string }> {
    assertAbsolutePath(params.path)
    this.#assertAllowedPath(params.path)
    const stat = await fs.stat(params.path)
    if (stat.size > 5 * 1024 * 1024) {
      throw new Error(`Refusing to read file larger than 5 MiB: ${params.path}`)
    }
    let text = await fs.readFile(params.path, "utf8")
    if (typeof params.line === "number" || typeof params.limit === "number") {
      const lines = text.split("\n")
      const start = Math.max(0, (params.line ?? 1) - 1)
      const end = typeof params.limit === "number" ? start + params.limit : undefined
      text = lines.slice(start, end).join("\n")
    }
    return { content: text }
  }

  async #writeTextFile(params: { path: string; content: string }): Promise<void> {
    assertAbsolutePath(params.path)
    this.#assertAllowedPath(params.path)
    await fs.mkdir(dirname(params.path), { recursive: true })
    await fs.writeFile(params.path, params.content ?? "", "utf8")
  }

  #assertAllowedPath(path: string): void {
    if (this.#options.allowPathsOutsideCwd !== false) return
    if (this.#allowedRoots.size === 0) return
    const resolvedPath = resolve(path)
    for (const root of this.#allowedRoots) {
      const rel = relative(root, resolvedPath)
      if (rel === "" || (!rel.startsWith("..") && !isAbsolute(rel))) return
    }
    throw new Error(`ACP filesystem access denied outside allowed workspace roots: ${path}`)
  }

  async #permissionOutcome(params: PermissionRequest): Promise<RequestPermissionOutcome> {
    const sessionId = params.sessionId
    if (this.#cancelled.has(sessionId)) return { outcome: "cancelled" }
    const handler = this.#options.onPermission
    if (!handler) return { outcome: "cancelled" }

    let decision: PermissionOutcome
    this.#beginUserWait(sessionId)
    try {
      decision = await handler(params)
    } catch (error) {
      this.#log("warn", `permission handler failed: ${errorMessage(error)}`)
      decision = "deny"
    } finally {
      this.#endUserWait(sessionId)
    }
    if (this.#cancelled.has(sessionId) || decision === "cancelled") return { outcome: "cancelled" }

    if (typeof decision === "object" && decision !== null && typeof decision.optionId === "string") {
      const exact = params.options.find((candidate) => candidate.optionId === decision.optionId)
      return exact ? { outcome: "selected", optionId: exact.optionId } : { outcome: "cancelled" }
    }

    const kinds = decision === "allow" ? ["allow_once", "allow_always"] : ["reject_once", "reject_always"]
    const option = kinds.map((kind) => params.options.find((candidate) => candidate.kind === kind)).find(Boolean)
    if (!option) return { outcome: "cancelled" }
    return { outcome: "selected", optionId: option.optionId }
  }

  async #elicitationOutcome(params: ElicitationRequest): Promise<ElicitationResponse> {
    const sessionId = "sessionId" in params && typeof params.sessionId === "string" ? params.sessionId : undefined
    if (sessionId && this.#cancelled.has(sessionId)) return { action: "cancel" }
    const handler = this.#options.onElicitation
    if (!handler) return { action: "decline" }

    this.#beginUserWait(sessionId)
    try {
      const response = await handler(params)
      if (sessionId && this.#cancelled.has(sessionId)) return { action: "cancel" }
      return response
    } catch (error) {
      this.#log("warn", `elicitation handler failed: ${errorMessage(error)}`)
      return { action: "decline" }
    } finally {
      this.#endUserWait(sessionId)
    }
  }

  #die(error: Error, killProc = false): void {
    if (this.#closed) return
    this.#closed = true
    this.#closeReason = error
    this.#terminals.dispose()
    this.#cancelled.clear()
    this.#listeners.clear()
    this.#idleControllers.clear()
    this.#userWaitCounts.clear()
    this.#exitResolve(error)
    try {
      this.#sdk?.close(error)
    } catch {
      // already closed
    }
    if (killProc && this.#proc.exitCode === null) {
      try {
        this.#proc.kill("SIGTERM")
      } catch {
        // already exited
      }
    }
  }

  #log(level: "info" | "warn" | "error", message: string): void {
    this.#options.onLog?.(level, message)
  }
}

function nodeStdinToWeb(proc: ChildProcessWithoutNullStreams): WritableStream<Uint8Array> {
  return new WritableStream<Uint8Array>({
    write(chunk) {
      return new Promise<void>((resolve, reject) => {
        if (proc.stdin.destroyed || proc.stdin.writableEnded) {
          reject(new Error("ACP agent stdin is closed"))
          return
        }
        proc.stdin.write(chunk, (error) => {
          if (error) reject(error)
          else resolve()
        })
      })
    },
    close() {
      if (!proc.stdin.destroyed) proc.stdin.end()
    },
    abort() {
      if (!proc.stdin.destroyed) proc.stdin.destroy()
    },
  })
}

function nodeStdoutToWeb(proc: ChildProcessWithoutNullStreams): ReadableStream<Uint8Array> {
  let onData: ((chunk: Buffer) => void) | undefined
  let onEnd: (() => void) | undefined
  let onError: ((error: Error) => void) | undefined

  const detach = () => {
    if (onData) proc.stdout.off("data", onData)
    if (onEnd) proc.stdout.off("end", onEnd)
    if (onError) proc.stdout.off("error", onError)
  }

  return new ReadableStream<Uint8Array>({
    start(controller) {
      let done = false
      onData = (chunk: Buffer) => {
        if (done) return
        try {
          controller.enqueue(new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength))
        } catch {
          done = true
          detach()
        }
      }
      onEnd = () => {
        if (done) return
        done = true
        detach()
        try {
          controller.close()
        } catch {
          // already closed
        }
      }
      onError = (error: Error) => {
        if (done) return
        done = true
        detach()
        try {
          controller.error(error)
        } catch {
          // already closed
        }
      }
      proc.stdout.on("data", onData)
      proc.stdout.on("end", onEnd)
      proc.stdout.on("error", onError)
    },
    cancel() {
      detach()
    },
  })
}

function assertAbsolutePath(path: unknown): asserts path is string {
  if (typeof path !== "string" || !path) throw new Error("path is required")
  if (!isAbsolute(path)) throw new Error(`ACP paths must be absolute: ${path}`)
}

function contentToText(content: ContentBlock | null | undefined): string {
  if (!content) return ""
  switch (content.type) {
    case "text":
      return content.text
    case "resource":
      return "text" in content.resource ? content.resource.text : ""
    case "resource_link":
      return content.name || content.uri
    default:
      return ""
  }
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}
