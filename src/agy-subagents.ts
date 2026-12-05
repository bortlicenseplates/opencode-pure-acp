import { existsSync, promises as fs, watch, type FSWatcher } from "node:fs"
import { homedir } from "node:os"
import { dirname, isAbsolute, join, resolve } from "node:path"
import { fileURLToPath } from "node:url"
import type { PromptEvent } from "./agents"
import type { MirroredSubagent, SubagentMirrorHub } from "./subagents"

export interface AgyWatcherOptions {
  /** Override Antigravity brain root (defaults to ~/.gemini/antigravity-cli/brain). */
  brainRoot?: string
  /** Poll interval in milliseconds while watching active transcripts (default 350ms). */
  pollIntervalMs?: number
  /** Quiet window after a child sends its final response before marking the mirror turn done (default 200ms). */
  settleMs?: number
  /** Timeout before giving up waiting for an unmatched launch to appear in parent transcript (default 20000ms). */
  unmatchedLaunchTimeoutMs?: number
  /** Idle duration after all children settle before stopping parent/child watchers (default 5 minutes). */
  idleStopMs?: number
  log?: (level: "info" | "warn" | "error", message: string) => void
}

interface TranscriptRow {
  step_index?: number
  source?: string
  type?: string
  status?: string
  created_at?: string
  model?: string
  thinking?: string
  content?: string
  tool_calls?: Array<{ name?: string; args?: Record<string, unknown> }>
  truncated_fields?: string[]
}

interface PendingLaunch {
  subagent: MirroredSubagent
  createdAt: number
  matched: boolean
}

interface DiscoveredChild {
  conversationId: string
  logPath: string
  discoveredAt: number
}

interface TrackedToolCall {
  id: string
  name: string
  title: string
  kind?: string
  rawInput?: Record<string, unknown>
  locations?: Array<{ path: string; line?: number | null }>
  sendMessageToParent?: string
  matchedStepIndex?: number
}

/**
 * Resolves the Antigravity (`agy`) brain directory from optional CLI args,
 * defaulting to `~/.gemini/antigravity-cli/brain`.
 */
export function resolveAgyBrainRoot(args?: readonly string[]): string {
  let geminiDir = ".gemini"
  let appDataDir = "antigravity-cli"
  if (Array.isArray(args)) {
    for (let i = 0; i < args.length; i++) {
      const arg = args[i]
      if (!arg) continue
      const eq = arg.indexOf("=")
      const flag = eq >= 0 ? arg.slice(0, eq) : arg
      const value = eq >= 0 ? arg.slice(eq + 1) : args[i + 1]
      if (!value) continue
      if (flag === "--gemini-dir" || flag === "--gemini_dir") {
        geminiDir = value
        if (eq < 0) i++
      } else if (flag === "--app-data-dir" || flag === "--app_data_dir") {
        appDataDir = value
        if (eq < 0) i++
      }
    }
  }
  const baseGemini = isAbsolute(geminiDir) ? geminiDir : join(homedir(), geminiDir)
  const baseApp = isAbsolute(appDataDir) ? appDataDir : join(baseGemini, appDataDir)
  return join(baseApp, "brain")
}

export function agyTranscriptPath(brainRoot: string, conversationId: string): string {
  return join(brainRoot, conversationId, ".system_generated", "logs", "transcript.jsonl")
}

export function hasAgyTranscript(brainRoot: string, conversationId: string | undefined): boolean {
  if (!conversationId) return false
  return existsSync(agyTranscriptPath(brainRoot, conversationId))
}

/**
 * Tails Antigravity (`agy`) parent & child `transcript.jsonl` / `transcript_full.jsonl`
 * files and streams live subagent thoughts, tool calls, outputs, and final reports
 * into OpenCode child sessions owned by `SubagentMirrorHub`.
 *
 * Pure local filesystem tailing — zero MCP, completely inert for non-agy ACP agents.
 */
export class AgySubagentWatcher {
  readonly #hub: SubagentMirrorHub
  readonly #brainRoot?: string
  readonly #pollIntervalMs: number
  readonly #settleMs: number
  readonly #unmatchedLaunchTimeoutMs: number
  readonly #idleStopMs: number
  readonly #log: (level: "info" | "warn" | "error", message: string) => void
  #parents = new Map<string, AgyParentTracker>()
  #disposed = false

  constructor(hub: SubagentMirrorHub, options?: AgyWatcherOptions) {
    this.#hub = hub
    this.#brainRoot = options?.brainRoot
    this.#pollIntervalMs = options?.pollIntervalMs ?? 350
    this.#settleMs = options?.settleMs ?? 200
    this.#unmatchedLaunchTimeoutMs = options?.unmatchedLaunchTimeoutMs ?? 20_000
    this.#idleStopMs = options?.idleStopMs ?? 5 * 60_000
    this.#log = options?.log ?? (() => {})
  }

  brainRootFor(agentArgs?: readonly string[]): string {
    return this.#brainRoot ?? resolveAgyBrainRoot(agentArgs)
  }

  /**
   * Returns true if the given parent ACP session has an Antigravity brain
   * transcript on disk (or belongs to Antigravity ACP Server whose brain root exists).
   */
  canWatchParent(
    parentAcpSessionId: string | undefined,
    agentArgs?: readonly string[],
    agentInfoName?: string,
  ): boolean {
    if (!parentAcpSessionId) return false
    const brainRoot = this.brainRootFor(agentArgs)
    if (hasAgyTranscript(brainRoot, parentAcpSessionId)) return true
    if (agentInfoName && agentInfoName.toLowerCase().includes("antigravity") && existsSync(brainRoot)) {
      return true
    }
    return false
  }

  /**
   * Registers a freshly launched `invoke_subagent` / `swarm` OpenCode child
   * session so the parent transcript watcher can attach its `conversationId`
   * and tail its live transcript.
   */
  trackLaunch(input: {
    parentSessionID: string
    parentAcpSessionId: string
    agentName: string
    agentArgs?: readonly string[]
    subagent: MirroredSubagent
  }): void {
    if (this.#disposed) return
    const brainRoot = this.brainRootFor(input.agentArgs)
    const tracker = this.#ensureParentTracker({
      parentSessionID: input.parentSessionID,
      parentAcpSessionId: input.parentAcpSessionId,
      agentName: input.agentName,
      brainRoot,
    })
    tracker.addPendingLaunch(input.subagent)
  }

  /**
   * Ensures a parent transcript watcher is running for an `agy` session (for
   * example, when subagents might spawn via `swarm` or resumed sessions).
   */
  watchParent(input: {
    parentSessionID: string
    parentAcpSessionId: string
    agentName: string
    agentArgs?: readonly string[]
  }): void {
    if (this.#disposed) return
    const brainRoot = this.brainRootFor(input.agentArgs)
    if (!hasAgyTranscript(brainRoot, input.parentAcpSessionId)) return
    this.#ensureParentTracker({
      parentSessionID: input.parentSessionID,
      parentAcpSessionId: input.parentAcpSessionId,
      agentName: input.agentName,
      brainRoot,
    })
  }

  dispose(): void {
    if (this.#disposed) return
    this.#disposed = true
    for (const tracker of this.#parents.values()) {
      tracker.dispose()
    }
    this.#parents.clear()
  }

  #ensureParentTracker(input: {
    parentSessionID: string
    parentAcpSessionId: string
    agentName: string
    brainRoot: string
  }): AgyParentTracker {
    const key = `${input.parentSessionID}::${input.parentAcpSessionId}`
    let tracker = this.#parents.get(key)
    if (!tracker || tracker.disposed) {
      tracker = new AgyParentTracker({
        hub: this.#hub,
        parentSessionID: input.parentSessionID,
        parentAcpSessionId: input.parentAcpSessionId,
        agentName: input.agentName,
        brainRoot: input.brainRoot,
        pollIntervalMs: this.#pollIntervalMs,
        settleMs: this.#settleMs,
        unmatchedLaunchTimeoutMs: this.#unmatchedLaunchTimeoutMs,
        idleStopMs: this.#idleStopMs,
        log: this.#log,
        onStopped: () => {
          if (this.#parents.get(key) === tracker) {
            this.#parents.delete(key)
          }
        },
      })
      this.#parents.set(key, tracker)
    }
    return tracker
  }
}

class AgyParentTracker {
  readonly #hub: SubagentMirrorHub
  readonly #parentSessionID: string
  readonly #parentAcpSessionId: string
  readonly #agentName: string
  readonly #brainRoot: string
  readonly #parentLogPath: string
  readonly #pollIntervalMs: number
  readonly #settleMs: number
  readonly #unmatchedLaunchTimeoutMs: number
  readonly #idleStopMs: number
  readonly #log: (level: "info" | "warn" | "error", message: string) => void
  readonly #onStopped: () => void

  #pendingLaunches: PendingLaunch[] = []
  #unattachedChildren = new Map<string, DiscoveredChild>()
  #children = new Map<string, AgyChildTailer>()
  #seenChildIds = new Set<string>()
  #seenParentReplySteps = new Set<number>()
  #watcher?: FSWatcher
  #pollTimer?: ReturnType<typeof setInterval>
  #scanning = false
  #startedAt = Date.now()
  #lastActivityAt = Date.now()
  #disposed = false

  constructor(options: {
    hub: SubagentMirrorHub
    parentSessionID: string
    parentAcpSessionId: string
    agentName: string
    brainRoot: string
    pollIntervalMs: number
    settleMs: number
    unmatchedLaunchTimeoutMs: number
    idleStopMs: number
    log: (level: "info" | "warn" | "error", message: string) => void
    onStopped: () => void
  }) {
    this.#hub = options.hub
    this.#parentSessionID = options.parentSessionID
    this.#parentAcpSessionId = options.parentAcpSessionId
    this.#agentName = options.agentName
    this.#brainRoot = options.brainRoot
    this.#parentLogPath = agyTranscriptPath(options.brainRoot, options.parentAcpSessionId)
    this.#pollIntervalMs = options.pollIntervalMs
    this.#settleMs = options.settleMs
    this.#unmatchedLaunchTimeoutMs = options.unmatchedLaunchTimeoutMs
    this.#idleStopMs = options.idleStopMs
    this.#log = options.log
    this.#onStopped = options.onStopped

    this.#startWatching()
  }

  get disposed(): boolean {
    return this.#disposed
  }

  addPendingLaunch(subagent: MirroredSubagent): void {
    if (this.#disposed) return
    this.#lastActivityAt = Date.now()
    if (subagent.remoteSessionId && this.#children.has(subagent.remoteSessionId)) return
    if (this.#pendingLaunches.some((item) => item.subagent.childSessionID === subagent.childSessionID)) return
    this.#pendingLaunches.push({ subagent, createdAt: Date.now(), matched: false })
    void this.#scan()
  }

  dispose(): void {
    if (this.#disposed) return
    this.#disposed = true
    if (this.#pollTimer) {
      clearInterval(this.#pollTimer)
      this.#pollTimer = undefined
    }
    if (this.#watcher) {
      try {
        this.#watcher.close()
      } catch {
        // ignore
      }
      this.#watcher = undefined
    }
    for (const child of this.#children.values()) {
      child.dispose()
    }
    this.#children.clear()
    this.#onStopped()
  }

  #startWatching(): void {
    try {
      const dir = dirname(this.#parentLogPath)
      if (existsSync(dir)) {
        this.#watcher = watch(dir, (_event, filename) => {
          if (!filename || filename === "transcript.jsonl") {
            void this.#scan()
          }
        })
        this.#watcher.unref?.()
      }
    } catch {
      // Fall back cleanly to polling.
    }

    this.#pollTimer = setInterval(() => {
      void this.#scan()
    }, this.#pollIntervalMs)
    this.#pollTimer.unref?.()
    void this.#scan()
  }

  async #scan(): Promise<void> {
    if (this.#disposed || this.#scanning) return
    this.#scanning = true
    try {
      const rows = await readJsonlFile(this.#parentLogPath)
      if (rows.length > 0) {
        for (const row of rows) {
          if (row.type === "GENERIC" && typeof row.content === "string") {
            const spawned = parseSpawnedSubagents(row.content, this.#brainRoot)
            const rowMs = typeof row.created_at === "string" ? Date.parse(row.created_at) : Number.NaN
            const isHistorical = Number.isFinite(rowMs) && rowMs < this.#startedAt - 15_000
            for (const child of spawned) {
              if (!this.#seenChildIds.has(child.conversationId)) {
                this.#seenChildIds.add(child.conversationId)
                // Always skip pre-existing subagents created well before this tracker started
                // (e.g. from earlier turns on a resumed/reloaded session).
                if (isHistorical) {
                  continue
                }
                this.#unattachedChildren.set(child.conversationId, {
                  conversationId: child.conversationId,
                  logPath: child.logPath,
                  discoveredAt: Date.now(),
                })
                this.#lastActivityAt = Date.now()
              }
            }
          } else if (
            row.type === "SYSTEM_MESSAGE" &&
            typeof row.step_index === "number" &&
            !this.#seenParentReplySteps.has(row.step_index) &&
            typeof row.content === "string"
          ) {
            const sender = extractSystemMessageSender(row.content)
            if (sender && this.#children.has(sender)) {
              this.#seenParentReplySteps.add(row.step_index)
              this.#lastActivityAt = Date.now()
              this.#children.get(sender)?.notifyParentReceivedMessage()
            }
          }
        }
      }

      await this.#attachDiscoveredChildren()
      this.#expireStalePendingLaunches()

      // Poll each active child tailer in parallel so live output streams immediately.
      await Promise.all([...this.#children.values()].map((child) => child.scan()))

      // Stop watching once all launches are matched, all children have settled, and idle window has passed.
      const hasUnmatched = this.#pendingLaunches.some((p) => !p.matched)
      const hasActiveChild = [...this.#children.values()].some((child) => child.isRunning)
      if (hasActiveChild) this.#lastActivityAt = Date.now()
      if (!hasUnmatched && !hasActiveChild && Date.now() - this.#lastActivityAt > this.#idleStopMs) {
        this.dispose()
      }
    } catch (error) {
      this.#log("warn", `agy parent transcript scan failed: ${errorMessage(error)}`)
    } finally {
      this.#scanning = false
    }
  }

  async #attachDiscoveredChildren(): Promise<void> {
    if (this.#unattachedChildren.size === 0) return

    for (const [conversationId, discovered] of [...this.#unattachedChildren.entries()]) {
      const existingByRemote = this.#hub.getByRemoteSessionId(conversationId)
      if (existingByRemote) {
        this.#unattachedChildren.delete(conversationId)
        this.#startChildTailer(conversationId, discovered.logPath, existingByRemote)
        continue
      }

      const childPrompt = await readChildInitialPrompt(discovered.logPath)
      const unmatched = this.#pendingLaunches.filter((item) => !item.matched)

      let chosen: PendingLaunch | undefined
      if (unmatched.length === 1 && (childPrompt !== undefined || Date.now() - discovered.discoveredAt > 1_000)) {
        chosen = unmatched[0]
      } else if (unmatched.length > 1) {
        if (childPrompt) {
          chosen = matchLaunchByPrompt(unmatched, childPrompt)
        }
        if (!chosen && Date.now() - discovered.discoveredAt > 2_000) {
          chosen = unmatched[0]
        }
      } else if (unmatched.length === 0) {
        // Discovered a child subagent without a pending ACP launch (e.g. swarm helper or resumed session).
        const title = inferTitleFromPrompt(childPrompt) || `Subagent ${conversationId.slice(0, 8)}`
        const created = await this.#hub.ensureSubagent({
          parentSessionID: this.#parentSessionID,
          agentName: this.#agentName,
          descriptor: {
            key: `agy:${conversationId}`,
            title,
            prompt: childPrompt || title,
            remoteSessionId: conversationId,
          },
        })
        if (created) {
          this.#unattachedChildren.delete(conversationId)
          this.#startChildTailer(conversationId, discovered.logPath, created)
        }
        continue
      }

      if (!chosen) continue
      chosen.matched = true
      this.#unattachedChildren.delete(conversationId)
      this.#hub.bindRemoteSessionId(chosen.subagent, conversationId)
      this.#startChildTailer(conversationId, discovered.logPath, chosen.subagent)
    }
  }

  #expireStalePendingLaunches(): void {
    const now = Date.now()
    for (const item of this.#pendingLaunches) {
      if (item.matched) continue
      if (now - item.createdAt > this.#unmatchedLaunchTimeoutMs) {
        item.matched = true
        this.#hub.finishTurn(item.subagent, { stopReason: "end_turn" })
      }
    }
    this.#pendingLaunches = this.#pendingLaunches.filter((item) => !item.matched)
  }

  #startChildTailer(conversationId: string, logPath: string, subagent: MirroredSubagent): void {
    if (this.#children.has(conversationId)) return
    const tailer = new AgyChildTailer({
      hub: this.#hub,
      subagent,
      conversationId,
      parentAcpSessionId: this.#parentAcpSessionId,
      logPath,
      settleMs: this.#settleMs,
      log: this.#log,
    })
    this.#children.set(conversationId, tailer)
  }
}

class AgyChildTailer {
  readonly #hub: SubagentMirrorHub
  readonly #subagent: MirroredSubagent
  readonly #conversationId: string
  readonly #parentAcpSessionId: string
  readonly #logPath: string
  readonly #fullLogPath: string
  readonly #settleMs: number
  readonly #log: (level: "info" | "warn" | "error", message: string) => void

  #processedSteps = new Map<number, string>()
  #pendingTools: TrackedToolCall[] = []
  #stepToTool = new Map<number, TrackedToolCall>()
  #emittedReports = new Set<string>()
  #lastSendMessageReport?: string
  #toolSeq = 0
  #settleTimer?: ReturnType<typeof setTimeout>
  #turnActive = true
  #parentSawReply = false
  #watcher?: FSWatcher
  #scanning = false
  #disposed = false

  constructor(options: {
    hub: SubagentMirrorHub
    subagent: MirroredSubagent
    conversationId: string
    parentAcpSessionId: string
    logPath: string
    settleMs: number
    log: (level: "info" | "warn" | "error", message: string) => void
  }) {
    this.#hub = options.hub
    this.#subagent = options.subagent
    this.#conversationId = options.conversationId
    this.#parentAcpSessionId = options.parentAcpSessionId
    this.#logPath = options.logPath
    this.#fullLogPath = join(dirname(options.logPath), "transcript_full.jsonl")
    this.#settleMs = options.settleMs
    this.#log = options.log

    try {
      const dir = dirname(this.#logPath)
      if (existsSync(dir)) {
        this.#watcher = watch(dir, (_event, filename) => {
          if (!filename || filename === "transcript.jsonl" || filename === "transcript_full.jsonl") {
            void this.scan()
          }
        })
        this.#watcher.unref?.()
      }
    } catch {
      // Parent poll timer drives scans as fallback.
    }
  }

  get isRunning(): boolean {
    return !this.#disposed && this.#turnActive
  }

  notifyParentReceivedMessage(): void {
    this.#parentSawReply = true
    void this.scan()
  }

  dispose(): void {
    if (this.#disposed) return
    this.#disposed = true
    if (this.#settleTimer) {
      clearTimeout(this.#settleTimer)
      this.#settleTimer = undefined
    }
    if (this.#watcher) {
      try {
        this.#watcher.close()
      } catch {
        // ignore
      }
      this.#watcher = undefined
    }
  }

  async scan(): Promise<void> {
    if (this.#disposed || this.#scanning) return
    this.#scanning = true
    try {
      const rows = await readJsonlFile(this.#logPath)
      if (rows.length === 0) return

      let fullRows: Map<number, TranscriptRow> | undefined
      const loadFullRow = async (stepIndex: number): Promise<TranscriptRow | undefined> => {
        if (!fullRows) {
          fullRows = new Map()
          const parsed = await readJsonlFile(this.#fullLogPath)
          for (const item of parsed) {
            if (typeof item.step_index === "number") fullRows.set(item.step_index, item)
          }
        }
        return fullRows.get(stepIndex)
      }

      let sawProgress = false
      for (const compactRow of rows) {
        const stepIndex = typeof compactRow.step_index === "number" ? compactRow.step_index : -1
        if (stepIndex < 0) continue
        const status = typeof compactRow.status === "string" ? compactRow.status : "DONE"
        const prevStatus = this.#processedSteps.get(stepIndex)
        if (prevStatus === status) continue

        // Fetch untruncated step from transcript_full.jsonl when truncated or containing send_message.
        const needsFull =
          (Array.isArray(compactRow.truncated_fields) && compactRow.truncated_fields.length > 0) ||
          (Array.isArray(compactRow.tool_calls) && compactRow.tool_calls.some((tc) => tc.name === "send_message"))
        const row = needsFull ? (await loadFullRow(stepIndex)) ?? compactRow : compactRow

        if (stepIndex === 0 && (row.type === "SYSTEM_MESSAGE" || row.type === "USER_INPUT")) {
          this.#processedSteps.set(stepIndex, status)
          continue
        }

        sawProgress = true
        this.#clearSettleTimer()

        if (row.type === "SYSTEM_MESSAGE" || row.type === "USER_INPUT") {
          this.#processedSteps.set(stepIndex, status)
          // Follow-up message delivered to this subagent after a previous turn finished!
          if (!this.#turnActive) {
            const msg = extractSystemMessageBody(row.content) || row.content?.trim() || "Follow-up from coordinator"
            this.#turnActive = true
            this.#parentSawReply = false
            this.#lastSendMessageReport = undefined
            this.#hub.openFollowUpTurn(this.#subagent, msg, "Follow-up from coordinator")
          }
          continue
        }

        if (row.type === "PLANNER_RESPONSE") {
          if (!this.#turnActive) {
            this.#turnActive = true
            this.#parentSawReply = false
            this.#hub.openFollowUpTurn(this.#subagent, "Continued subagent activity")
          }
          this.#processedSteps.set(stepIndex, status)

          if (typeof row.thinking === "string" && row.thinking.trim()) {
            this.#hub.pushEvent(this.#subagent, { type: "thought", text: row.thinking.trim() })
          }

          const toolCalls = Array.isArray(row.tool_calls) ? row.tool_calls : []
          for (const tc of toolCalls) {
            const mapped = mapAgyToolCall(tc, `${this.#conversationId.slice(0, 8)}-t${++this.#toolSeq}`, this.#parentAcpSessionId)
            this.#pendingTools.push(mapped)
            if (mapped.sendMessageToParent) {
              this.#lastSendMessageReport = mapped.sendMessageToParent
            }
            this.#hub.pushEvent(this.#subagent, {
              type: "tool",
              id: mapped.id,
              title: mapped.title,
              status: "in_progress",
              ...(mapped.kind ? { kind: mapped.kind } : {}),
              ...(mapped.rawInput ? { rawInput: mapped.rawInput } : {}),
              ...(mapped.locations?.length ? { locations: mapped.locations } : {}),
            })
          }

          if (typeof row.content === "string" && row.content.trim()) {
            this.#hub.pushEvent(this.#subagent, { type: "text", text: row.content.trim() })
          }

          // No tool calls in a completed PLANNER_RESPONSE means the subagent finished this turn!
          if (status === "DONE" && toolCalls.length === 0) {
            this.#emitFinalSendMessageReportIfNeeded()
            this.#scheduleSettle("end_turn")
          }
          continue
        }

        if (row.type === "GENERIC") {
          this.#processedSteps.set(stepIndex, status)
          let tool = this.#stepToTool.get(stepIndex)
          if (!tool) {
            tool = this.#pendingTools.find((candidate) => candidate.matchedStepIndex === undefined)
            if (tool) {
              tool.matchedStepIndex = stepIndex
              this.#stepToTool.set(stepIndex, tool)
            }
          }
          const acpStatus = mapAgyStepStatus(status)
          const cleaned = stripStepTimestamps(typeof row.content === "string" ? row.content : "")
          if (tool) {
            this.#hub.pushEvent(this.#subagent, {
              type: "tool",
              id: tool.id,
              title: tool.title,
              status: acpStatus,
              ...(tool.kind ? { kind: tool.kind } : {}),
              ...(tool.rawInput ? { rawInput: tool.rawInput } : {}),
              ...(cleaned ? { rawOutput: cleaned } : {}),
              ...(tool.locations?.length ? { locations: tool.locations } : {}),
            })
            if (acpStatus !== "in_progress" && tool.sendMessageToParent) {
              this.#emitFinalSendMessageReportIfNeeded()
            }
          }
        }
      }

      // If parent already received the subagent's report and no tools remain in-progress, settle shortly.
      // Never reset an already-armed settle timer on a no-progress poll, or polling faster than
      // the settle delay would starve the timer indefinitely.
      if (this.#turnActive && this.#parentSawReply && !sawProgress && !this.#hasRunningSteps(rows)) {
        this.#emitFinalSendMessageReportIfNeeded()
        if (!this.#settleTimer) {
          this.#scheduleSettle("end_turn", Math.max(this.#settleMs, 600))
        }
      }
    } catch (error) {
      this.#log("warn", `agy child transcript scan failed for ${this.#conversationId}: ${errorMessage(error)}`)
    } finally {
      this.#scanning = false
    }
  }

  #hasRunningSteps(rows: TranscriptRow[]): boolean {
    return rows.some((row) => row.status === "RUNNING")
  }

  #emitFinalSendMessageReportIfNeeded(): void {
    const report = this.#lastSendMessageReport?.trim()
    if (!report || this.#emittedReports.has(report)) return
    this.#emittedReports.add(report)
    this.#hub.pushEvent(this.#subagent, { type: "text", text: `\n\n${report}\n` })
  }

  #clearSettleTimer(): void {
    if (this.#settleTimer) {
      clearTimeout(this.#settleTimer)
      this.#settleTimer = undefined
    }
  }

  #scheduleSettle(stopReason: string, delayMs = this.#settleMs): void {
    if (!this.#turnActive || this.#disposed) return
    this.#clearSettleTimer()
    this.#settleTimer = setTimeout(() => {
      this.#settleTimer = undefined
      if (!this.#turnActive || this.#disposed) return
      this.#turnActive = false
      this.#hub.finishTurn(this.#subagent, { stopReason })
    }, delayMs)
    this.#settleTimer.unref?.()
  }
}

export function parseSpawnedSubagents(
  content: string,
  brainRoot: string,
): Array<{ conversationId: string; logPath: string }> {
  if (!content.includes("conversationId")) return []
  const results: Array<{ conversationId: string; logPath: string }> = []
  const seen = new Set<string>()

  // Match JSON object blocks containing conversationId (handles both single and multi-object outputs).
  const regex = /\{[^{}]*"conversationId"\s*:\s*"([^"]+)"[^{}]*\}/g
  for (const match of content.matchAll(regex)) {
    const block = match[0]
    const conversationId = match[1]?.trim()
    if (!conversationId || seen.has(conversationId)) continue
    seen.add(conversationId)

    let logPath = agyTranscriptPath(brainRoot, conversationId)
    try {
      const parsed = JSON.parse(block) as { logAbsoluteUri?: unknown }
      if (typeof parsed.logAbsoluteUri === "string" && parsed.logAbsoluteUri.trim()) {
        const uri = parsed.logAbsoluteUri.trim()
        logPath = uri.startsWith("file://") ? fileURLToPath(uri) : resolve(uri)
      }
    } catch {
      // Fall back to default brain path.
    }
    results.push({ conversationId, logPath })
  }

  return results
}

function mapAgyToolCall(
  tc: { name?: string; args?: Record<string, unknown> },
  id: string,
  parentAcpSessionId: string,
): TrackedToolCall {
  const name = typeof tc.name === "string" && tc.name.trim() ? tc.name.trim() : "tool"
  const rawInput = unwrapAgyToolArgs(tc.args)

  switch (name) {
    case "read_file":
    case "view_file": {
      const path = firstString(rawInput, ["Path", "AbsolutePath", "path"])
      const line = typeof rawInput.StartLine === "number" ? rawInput.StartLine : undefined
      return {
        id,
        name,
        kind: "read",
        title: path ? `Read ${path}` : "Read file",
        rawInput,
        ...(path ? { locations: [{ path, ...(line !== undefined ? { line } : {}) }] } : {}),
      }
    }
    case "edit_file":
    case "write_file":
    case "replace_file_content":
    case "multi_replace_file_content": {
      const path = firstString(rawInput, ["Path", "TargetFile", "path"])
      return {
        id,
        name,
        kind: "edit",
        title: path ? `${name === "write_file" ? "Write" : "Edit"} ${path}` : "Edit file",
        rawInput,
        ...(path ? { locations: [{ path }] } : {}),
      }
    }
    case "run_command": {
      const cmd = firstString(rawInput, ["CommandLine", "command"])
      const summary = firstString(rawInput, ["toolSummary"])
      return {
        id,
        name,
        kind: "execute",
        title: cmd || summary || "Run command",
        rawInput,
      }
    }
    case "search_web": {
      const query = firstString(rawInput, ["query"])
      return {
        id,
        name,
        kind: "fetch",
        title: query ? `Search web: ${query}` : "Search web",
        rawInput,
      }
    }
    case "update_steps": {
      return {
        id,
        name,
        kind: "other",
        title: "update_steps",
        rawInput,
      }
    }
    case "send_message": {
      const recipient = firstString(rawInput, ["Recipient"])
      const message = firstString(rawInput, ["Message"])
      const isToParent = Boolean(message && (!recipient || recipient === parentAcpSessionId))
      return {
        id,
        name,
        kind: "other",
        title: recipient === parentAcpSessionId ? "Report to coordinator" : `Send message${recipient ? ` (${recipient.slice(0, 8)})` : ""}`,
        rawInput: {
          ...(recipient ? { recipient } : {}),
          ...(message ? { preview: message.slice(0, 160) } : {}),
        },
        ...(isToParent ? { sendMessageToParent: message } : {}),
      }
    }
    default:
      return {
        id,
        name,
        kind: "other",
        title: name,
        rawInput,
      }
  }
}

export function unwrapAgyToolArgs(args: Record<string, unknown> | undefined): Record<string, unknown> {
  if (!args || typeof args !== "object") return {}
  const out: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(args)) {
    if (typeof value === "string") {
      const trimmed = value.trim()
      if (
        (trimmed.startsWith('"') && trimmed.endsWith('"')) ||
        (trimmed.startsWith("[") && trimmed.endsWith("]")) ||
        (trimmed.startsWith("{") && trimmed.endsWith("}")) ||
        trimmed === "true" ||
        trimmed === "false" ||
        /^-?\d+(?:\.\d+)?$/.test(trimmed)
      ) {
        try {
          out[key] = JSON.parse(trimmed)
          continue
        } catch {
          // keep raw string
        }
      }
      out[key] = value
    } else {
      out[key] = value
    }
  }
  return out
}

function mapAgyStepStatus(status: string): string {
  switch (status.toUpperCase()) {
    case "RUNNING":
      return "in_progress"
    case "ERROR":
      return "failed"
    case "CANCELED":
    case "CANCELLED":
      return "cancelled"
    default:
      return "completed"
  }
}

function stripStepTimestamps(content: string): string {
  return content.replace(/^(?:Created At:[^\n]*\n)?(?:Completed At:[^\n]*\n)?/, "").trim()
}

function extractSystemMessageSender(content: string): string | undefined {
  const match = content.match(/\[Message\][^\n]*\bsender=([^\s\]]+)/)
  return match?.[1]?.trim() || undefined
}

function extractSystemMessageBody(content: string | undefined): string | undefined {
  if (!content) return undefined
  const match = content.match(/\[Message\][^\n]*?\bcontent=([\s\S]*?)(?:\n<\/SYSTEM_MESSAGE>|$)/)
  return match?.[1]?.trim() || undefined
}

async function readChildInitialPrompt(logPath: string): Promise<string | undefined> {
  const fullPath = join(dirname(logPath), "transcript_full.jsonl")
  const rows = (await readJsonlFile(fullPath, 2)).length > 0 ? await readJsonlFile(fullPath, 2) : await readJsonlFile(logPath, 2)
  const first = rows[0]
  if (!first || typeof first.content !== "string") return undefined
  return extractSystemMessageBody(first.content) ?? first.content.trim()
}

function matchLaunchByPrompt(unmatched: PendingLaunch[], childPrompt: string): PendingLaunch | undefined {
  const normalizedChild = normalizeForMatch(childPrompt)
  if (!normalizedChild) return undefined
  const childPrefix = normalizedChild.slice(0, 120)

  let best: PendingLaunch | undefined
  let bestScore = 0
  for (const candidate of unmatched) {
    const normalizedCandidate = normalizeForMatch(candidate.subagent.promptText)
    if (!normalizedCandidate) continue
    const candPrefix = normalizedCandidate.slice(0, 120)
    if (normalizedChild === normalizedCandidate) return candidate
    let score = 0
    if (normalizedChild.includes(candPrefix) || normalizedCandidate.includes(childPrefix)) {
      score = Math.min(candPrefix.length, childPrefix.length) + 100
    } else {
      let common = 0
      const limit = Math.min(normalizedChild.length, normalizedCandidate.length, 200)
      while (common < limit && normalizedChild[common] === normalizedCandidate[common]) common++
      score = common
    }
    if (score > bestScore && score >= 24) {
      bestScore = score
      best = candidate
    }
  }
  return best
}

function normalizeForMatch(text: string): string {
  return text.replace(/\s+/g, " ").trim().toLowerCase()
}

function inferTitleFromPrompt(prompt: string | undefined): string | undefined {
  if (!prompt) return undefined
  const firstLine = prompt
    .split("\n")
    .map((line) => line.trim())
    .find(Boolean)
  if (!firstLine) return undefined
  return firstLine.length > 60 ? `${firstLine.slice(0, 59)}…` : firstLine
}

async function readJsonlFile(filePath: string, maxLines?: number): Promise<TranscriptRow[]> {
  let raw: string
  try {
    raw = await fs.readFile(filePath, "utf8")
  } catch {
    return []
  }
  if (!raw.trim()) return []
  const lines = raw.split("\n")
  const rows: TranscriptRow[] = []
  for (const line of lines) {
    const trimmed = line.trim()
    if (!trimmed) continue
    try {
      const parsed = JSON.parse(trimmed)
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        rows.push(parsed as TranscriptRow)
        if (maxLines && rows.length >= maxLines) break
      }
    } catch {
      // Ignore partially written trailing line during concurrent append.
    }
  }
  return rows
}

function firstString(record: Record<string, unknown>, keys: string[]): string | undefined {
  for (const key of keys) {
    const value = record[key]
    if (typeof value === "string" && value.trim()) return value.trim()
  }
  return undefined
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}
