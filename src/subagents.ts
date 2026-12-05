import type { PromptEvent } from "./agents"

export interface SubagentSessionBridge {
  createChildSession(input: {
    parentID: string
    title: string
    model?: { providerID: string; id: string; variant?: string }
    metadata?: Record<string, unknown>
  }): Promise<{ id: string }>
  startMirrorTurn(input: {
    sessionID: string
    text: string
    description?: string
    metadata?: Record<string, unknown>
    isFollowUp?: boolean
  }): Promise<void>
  updateTitle?(sessionID: string, title: string): Promise<void>
}

export interface SubagentDescriptor {
  /** Stable key within the parent session (e.g. toolCallId, remote child session ID, or worker key). */
  key: string
  /** Display title for the OpenCode child session (shown in the `Down` subagent picker). */
  title: string
  /** Task prompt or brief shown as the user message inside the child session. */
  prompt: string
  /** Optional remote child session / conversation ID if already known. */
  remoteSessionId?: string
  /** Optional parent tool call ID that launched this subagent. */
  toolCallId?: string
  /** Optional subagent model label (informational). */
  remoteModel?: string
  /** Parent OpenCode session ID (defaults to root parent, or a nested child session ID). */
  parentSessionID?: string
}

export type MirrorTurnItem = PromptEvent | { type: "done"; stopReason?: string; error?: string }

export class MirrorTurnChannel {
  readonly promptText: string
  #events: PromptEvent[] = []
  #listeners = new Set<(item: MirrorTurnItem) => void>()
  #done = false
  #stopReason?: string
  #error?: string
  #consumed = false

  constructor(promptText: string) {
    this.promptText = promptText
  }

  get done(): boolean {
    return this.#done
  }

  get consumed(): boolean {
    return this.#consumed
  }

  get stopReason(): string | undefined {
    return this.#stopReason
  }

  get error(): string | undefined {
    return this.#error
  }

  push(event: PromptEvent): void {
    if (this.#done) return
    if (this.#listeners.size > 0) {
      for (const listener of this.#listeners) {
        try {
          listener(event)
        } catch {
          // ignore listener failure
        }
      }
      return
    }
    this.#events.push(event)
    if (this.#events.length > 2_000) this.#events.shift()
  }

  finish(options?: { stopReason?: string; error?: string }): void {
    if (this.#done) return
    this.#done = true
    this.#stopReason = options?.stopReason ?? "end_turn"
    this.#error = options?.error
    const doneItem: MirrorTurnItem = {
      type: "done",
      ...(this.#stopReason ? { stopReason: this.#stopReason } : {}),
      ...(this.#error ? { error: this.#error } : {}),
    }
    for (const listener of this.#listeners) {
      try {
        listener(doneItem)
      } catch {
        // ignore
      }
    }
    this.#listeners.clear()
  }

  /**
   * Attaches a consumer (typically `AcpLanguageModel.doStream`) to this turn.
   * Replays buffered events synchronously and streams live events until `done`.
   */
  subscribe(listener: (item: MirrorTurnItem) => void): () => void {
    this.#consumed = true
    const buffered = this.#events.splice(0)
    for (const event of buffered) {
      try {
        listener(event)
      } catch {
        // ignore
      }
    }
    if (this.#done) {
      try {
        listener({
          type: "done",
          ...(this.#stopReason ? { stopReason: this.#stopReason } : {}),
          ...(this.#error ? { error: this.#error } : {}),
        })
      } catch {
        // ignore
      }
      return () => {}
    }
    this.#listeners.add(listener)
    return () => {
      this.#listeners.delete(listener)
    }
  }
}

export interface MirroredSubagent {
  readonly key: string
  readonly parentSessionID: string
  readonly rootParentSessionID: string
  readonly agentName: string
  readonly childSessionID: string
  title: string
  readonly promptText: string
  remoteSessionId?: string
  toolCallId?: string
  readonly createdAt: number
  lastActivityAt: number
  activeTurn?: MirrorTurnChannel
  readonly pendingTurns: MirrorTurnChannel[]
}

const MIRRORED_CHILD_IDS_SYMBOL = Symbol.for("opencode-pure-acp.mirroredChildIds")

function sharedMirroredChildIds(): Set<string> {
  const host = globalThis as Record<PropertyKey, unknown>
  let set = host[MIRRORED_CHILD_IDS_SYMBOL] as Set<string> | undefined
  if (!set) {
    set = new Set<string>()
    host[MIRRORED_CHILD_IDS_SYMBOL] = set
  }
  return set
}

/**
 * Coordinates real OpenCode child sessions (`parentID`) that mirror external
 * ACP subagents so OpenCode's native `Down` (`session.child.first`), `Up`
 * (`session.parent`), and `Left`/`Right` navigation work without an MCP bridge.
 */
export class SubagentMirrorHub {
  readonly #bridge: SubagentSessionBridge
  readonly #providerID: string
  readonly #log: (level: "info" | "warn" | "error", message: string) => void
  #byChildId = new Map<string, MirroredSubagent>()
  #byParentKey = new Map<string, MirroredSubagent>()
  #byRemoteId = new Map<string, MirroredSubagent>()
  #creating = new Map<string, Promise<MirroredSubagent | undefined>>()
  #childIds = sharedMirroredChildIds()
  #disposed = false

  constructor(options: {
    bridge: SubagentSessionBridge
    providerID?: string
    log?: (level: "info" | "warn" | "error", message: string) => void
  }) {
    this.#bridge = options.bridge
    this.#providerID = options.providerID ?? "acp"
    this.#log = options.log ?? (() => {})
  }

  get disposed(): boolean {
    return this.#disposed
  }

  isMirroredChildSession(sessionID: string | undefined): boolean {
    if (!sessionID) return false
    return this.#byChildId.has(sessionID) || this.#childIds.has(sessionID)
  }

  getByChildSessionID(sessionID: string | undefined): MirroredSubagent | undefined {
    if (!sessionID) return undefined
    return this.#byChildId.get(sessionID)
  }

  getByParentAndKey(parentSessionID: string, key: string): MirroredSubagent | undefined {
    return this.#byParentKey.get(parentKey(parentSessionID, key))
  }

  getByRemoteSessionId(remoteSessionId: string): MirroredSubagent | undefined {
    return this.#byRemoteId.get(remoteSessionId)
  }

  listForParent(parentSessionID: string): MirroredSubagent[] {
    const out: MirroredSubagent[] = []
    for (const sub of this.#byChildId.values()) {
      if (sub.rootParentSessionID === parentSessionID || sub.parentSessionID === parentSessionID) {
        out.push(sub)
      }
    }
    return out
  }

  /**
   * Finds or creates a real OpenCode child session for an external ACP subagent
   * and starts its initial live-streaming mirror turn.
   */
  async ensureSubagent(input: {
    parentSessionID: string
    agentName: string
    descriptor: SubagentDescriptor
  }): Promise<MirroredSubagent | undefined> {
    if (this.#disposed) return undefined
    const rootParent = input.parentSessionID
    const effectiveParent = input.descriptor.parentSessionID || rootParent
    const lookupKey = parentKey(rootParent, input.descriptor.key)

    const existing =
      this.#byParentKey.get(lookupKey) ??
      (input.descriptor.remoteSessionId ? this.#byRemoteId.get(input.descriptor.remoteSessionId) : undefined)
    if (existing) {
      if (input.descriptor.remoteSessionId && !existing.remoteSessionId) {
        this.bindRemoteSessionId(existing, input.descriptor.remoteSessionId)
      }
      if (input.descriptor.title && input.descriptor.title !== existing.title && isGenericTitle(existing.title)) {
        await this.renameSubagent(existing, input.descriptor.title)
      }
      return existing
    }

    const inflight = this.#creating.get(lookupKey)
    if (inflight) return inflight

    const task = (async () => {
      try {
        const title = cleanTitle(input.descriptor.title) || "Subagent"
        const promptText = input.descriptor.prompt.trim() || title
        const created = await this.#bridge.createChildSession({
          parentID: effectiveParent,
          title,
          model: { providerID: this.#providerID, id: input.agentName },
          metadata: {
            acpSubagentMirror: true,
            acpAgent: input.agentName,
            acpKey: input.descriptor.key,
            ...(input.descriptor.remoteSessionId ? { acpRemoteSessionId: input.descriptor.remoteSessionId } : {}),
            ...(input.descriptor.toolCallId ? { acpToolCallId: input.descriptor.toolCallId } : {}),
          },
        })
        if (this.#disposed || !created?.id) return undefined

        const turn = new MirrorTurnChannel(promptText)
        const record: MirroredSubagent = {
          key: input.descriptor.key,
          parentSessionID: effectiveParent,
          rootParentSessionID: rootParent,
          agentName: input.agentName,
          childSessionID: created.id,
          title,
          promptText,
          ...(input.descriptor.remoteSessionId ? { remoteSessionId: input.descriptor.remoteSessionId } : {}),
          ...(input.descriptor.toolCallId ? { toolCallId: input.descriptor.toolCallId } : {}),
          createdAt: Date.now(),
          lastActivityAt: Date.now(),
          activeTurn: turn,
          pendingTurns: [turn],
        }

        this.#childIds.add(created.id)
        this.#byChildId.set(created.id, record)
        this.#byParentKey.set(lookupKey, record)
        if (record.remoteSessionId) {
          this.#byRemoteId.set(record.remoteSessionId, record)
        }

        void this.#bridge
          .startMirrorTurn({
            sessionID: created.id,
            text: promptText,
            metadata: { acpSubagentMirror: true, acpAgent: input.agentName },
            isFollowUp: false,
          })
          .catch((error) => {
            this.#log(
              "warn",
              `could not start mirrored subagent turn for ${created.id}: ${errorMessage(error)}`,
            )
          })

        return record
      } catch (error) {
        this.#log("warn", `could not create OpenCode child session for subagent: ${errorMessage(error)}`)
        return undefined
      } finally {
        this.#creating.delete(lookupKey)
      }
    })()

    this.#creating.set(lookupKey, task)
    return task
  }

  bindRemoteSessionId(subagent: MirroredSubagent, remoteSessionId: string): void {
    if (!remoteSessionId) return
    subagent.remoteSessionId = remoteSessionId
    this.#byRemoteId.set(remoteSessionId, subagent)
  }

  async renameSubagent(subagent: MirroredSubagent, title: string): Promise<void> {
    const cleaned = cleanTitle(title)
    if (!cleaned || cleaned === subagent.title) return
    subagent.title = cleaned
    if (this.#bridge.updateTitle) {
      await this.#bridge.updateTitle(subagent.childSessionID, cleaned).catch(() => {})
    }
  }

  /**
   * Pushes a live `PromptEvent` into the mirrored child session.
   * If the previous turn already settled, opens a follow-up mirror turn on the
   * same OpenCode child session automatically.
   */
  pushEvent(subagent: MirroredSubagent, event: PromptEvent, followUpPrompt?: string): void {
    if (this.#disposed) return
    subagent.lastActivityAt = Date.now()
    if (!subagent.activeTurn || subagent.activeTurn.done) {
      this.openFollowUpTurn(subagent, followUpPrompt || "Continuation from coordinator")
    }
    subagent.activeTurn?.push(event)
  }

  openFollowUpTurn(subagent: MirroredSubagent, text: string, description?: string): MirrorTurnChannel {
    if (subagent.activeTurn && !subagent.activeTurn.done) {
      return subagent.activeTurn
    }
    const cleanText = text.trim() || "Follow-up update"
    const turn = new MirrorTurnChannel(cleanText)
    subagent.activeTurn = turn
    subagent.pendingTurns.push(turn)
    subagent.lastActivityAt = Date.now()
    void this.#bridge
      .startMirrorTurn({
        sessionID: subagent.childSessionID,
        text: cleanText,
        description: description ?? "Follow-up from coordinator",
        metadata: { acpSubagentMirror: true, acpAgent: subagent.agentName, acpFollowUp: true },
        isFollowUp: true,
      })
      .catch((error) => {
        this.#log(
          "warn",
          `could not start follow-up mirror turn for ${subagent.childSessionID}: ${errorMessage(error)}`,
        )
      })
    return turn
  }

  finishTurn(subagent: MirroredSubagent, options?: { stopReason?: string; error?: string }): void {
    subagent.lastActivityAt = Date.now()
    if (subagent.activeTurn && !subagent.activeTurn.done) {
      subagent.activeTurn.finish(options)
    }
  }

  /**
   * Finishes all active child mirror turns owned by a parent session that do not
   * have an external background watcher keeping them alive.
   */
  finishMatchingForParent(
    parentSessionID: string,
    predicate: (sub: MirroredSubagent) => boolean,
    options?: { stopReason?: string; error?: string },
  ): void {
    for (const sub of this.listForParent(parentSessionID)) {
      if (predicate(sub)) {
        this.finishTurn(sub, options)
      }
    }
  }

  /**
   * Called by `AcpLanguageModel.doStream()` when OpenCode executes a mirrored
   * child session turn. Returns the next queued `MirrorTurnChannel` for that child.
   */
  consumeTurn(childSessionID: string): MirrorTurnChannel | undefined {
    const record = this.#byChildId.get(childSessionID)
    if (!record) return undefined
    const next = record.pendingTurns.shift()
    if (next) return next
    if (record.activeTurn && !record.activeTurn.consumed) {
      return record.activeTurn
    }
    return undefined
  }

  dispose(): void {
    if (this.#disposed) return
    this.#disposed = true
    for (const sub of this.#byChildId.values()) {
      for (const turn of sub.pendingTurns) {
        if (!turn.done) turn.finish({ stopReason: "cancelled" })
      }
      if (sub.activeTurn && !sub.activeTurn.done) {
        sub.activeTurn.finish({ stopReason: "cancelled" })
      }
    }
    this.#byChildId.clear()
    this.#byParentKey.clear()
    this.#byRemoteId.clear()
    this.#creating.clear()
  }
}

/**
 * Detects whether a synthetic/user message in the parent session is OpenCode's
 * automatic `<background-result kind="subagent">` or `<subagent>` completion
 * notice for one of our mirrored ACP child sessions.
 */
export function isMirroredChildCompletionMessage(
  input: { metadata?: Record<string, unknown>; text: string },
  isMirroredChild: (sessionID: string) => boolean,
): boolean {
  const meta = input.metadata
  if (meta && typeof meta === "object") {
    if (meta.acpSubagentMirror === true) return true
    for (const key of ["childID", "childSessionID", "sessionID"]) {
      const val = meta[key]
      if (typeof val === "string" && isMirroredChild(val)) return true
    }
  }

  const trimmed = input.text.trim()
  if (!trimmed) return false
  if (
    !trimmed.startsWith("<background-result") &&
    !trimmed.startsWith("<subagent") &&
    !trimmed.includes("<background-result") &&
    !trimmed.includes("<subagent ")
  ) {
    return false
  }

  // Match XML attributes like sessionID="ses_...", childID="ses_...", id="ses_...", or bare ses_... IDs inside the tag.
  const idMatches = trimmed.matchAll(/\b(?:sessionID|childID|childSessionID|id)=["']([^"']+)["']/g)
  for (const match of idMatches) {
    const id = match[1]
    if (id && isMirroredChild(id)) return true
  }
  const bareMatches = trimmed.matchAll(/\bses_[A-Za-z0-9_-]+\b/g)
  for (const match of bareMatches) {
    if (isMirroredChild(match[0])) return true
  }
  return false
}

/**
 * Extracts one or more subagent descriptors from a classified ACP subagent tool call.
 */
export function extractSubagentDescriptors(
  toolCallId: string,
  title: string,
  kind: string | undefined,
  rawInput: Record<string, unknown> | undefined,
): SubagentDescriptor[] | undefined {
  if (kind && kind !== "other" && kind !== "think") return undefined
  const lower = title.toLowerCase()

  if (rawInput) {
    // 1. Batched invoke_subagent
    if (Array.isArray(rawInput.Subagents) && rawInput.Subagents.length > 0) {
      const descriptors: SubagentDescriptor[] = []
      for (let i = 0; i < rawInput.Subagents.length; i++) {
        const item = rawInput.Subagents[i]
        if (!isRecord(item)) continue
        const role =
          (typeof item.Role === "string" && item.Role.trim()) ||
          (typeof item.TypeName === "string" && item.TypeName.trim()) ||
          `Subagent ${i + 1}`
        const prompt = typeof item.Prompt === "string" && item.Prompt.trim() ? item.Prompt.trim() : role
        const remoteModel = typeof item.Model === "string" && item.Model.trim() ? item.Model.trim() : undefined
        descriptors.push({
          key: `${toolCallId}:${i}`,
          title: role,
          prompt,
          toolCallId,
          ...(remoteModel ? { remoteModel } : {}),
        })
      }
      if (descriptors.length > 0) return descriptors
    }

    // 2. Single invoke_subagent (agy / generic ACP)
    if (typeof rawInput.Role === "string" && typeof rawInput.Prompt === "string") {
      const role = rawInput.Role.trim() || "Subagent"
      const prompt = rawInput.Prompt.trim() || role
      const remoteModel = typeof rawInput.Model === "string" && rawInput.Model.trim() ? rawInput.Model.trim() : undefined
      return [
        {
          key: toolCallId,
          title: role,
          prompt,
          toolCallId,
          ...(remoteModel ? { remoteModel } : {}),
        },
      ]
    }

    // 3. Native swarm worker spawn (`action: "add"`)
    if (
      typeof rawInput.action === "string" &&
      rawInput.action.trim().toLowerCase() === "add" &&
      (lower.includes("swarm") || typeof rawInput.brief === "string" || typeof rawInput.name === "string")
    ) {
      const baseName =
        typeof rawInput.name === "string" && rawInput.name.trim()
          ? rawInput.name.trim().replace(/^@/, "")
          : "worker"
      const brief = typeof rawInput.brief === "string" && rawInput.brief.trim() ? rawInput.brief.trim() : `@${baseName}`
      const remoteModel = typeof rawInput.model === "string" && rawInput.model.trim() ? rawInput.model.trim() : undefined

      if (Array.isArray(rawInput.tasks) && rawInput.tasks.length > 0) {
        return rawInput.tasks.map((task, idx) => ({
          key: `${toolCallId}:${idx}`,
          title: `@${baseName}-${idx + 1}`,
          prompt: typeof task === "string" && task.trim() ? `${brief}\n\nTarget: ${task.trim()}` : brief,
          toolCallId,
          ...(remoteModel ? { remoteModel } : {}),
        }))
      }
      if (typeof rawInput.n === "number" && rawInput.n > 1 && rawInput.n <= 20) {
        return Array.from({ length: rawInput.n }, (_, idx) => ({
          key: `${toolCallId}:${idx}`,
          title: `@${baseName}-${idx + 1}`,
          prompt: brief,
          toolCallId,
          ...(remoteModel ? { remoteModel } : {}),
        }))
      }
      return [
        {
          key: toolCallId,
          title: `@${baseName}`,
          prompt: brief,
          toolCallId,
          ...(remoteModel ? { remoteModel } : {}),
        },
      ]
    }

    // 4. Claude / Codex / OpenCode ACP `Agent` or `Task` subagent calls
    if (
      (lower === "agent" ||
        lower === "task" ||
        lower === "subagent" ||
        lower.includes("invoke_subagent") ||
        lower.includes("subagent")) &&
      (typeof rawInput.description === "string" || typeof rawInput.prompt === "string")
    ) {
      const desc =
        firstString(rawInput, ["description", "subagent_type", "agent", "role"]) ||
        cleanTitle(title) ||
        "Subagent"
      const prompt = typeof rawInput.prompt === "string" && rawInput.prompt.trim() ? rawInput.prompt.trim() : desc
      return [
        {
          key: toolCallId,
          title: desc,
          prompt,
          toolCallId,
        },
      ]
    }
  }

  if (kind === "think" && title.trim()) {
    return [
      {
        key: toolCallId,
        title: cleanTitle(title) || "Subagent",
        prompt: title.trim(),
        toolCallId,
      },
    ]
  }

  return undefined
}

function parentKey(parentSessionID: string, key: string): string {
  return `${parentSessionID}::${key}`
}

function cleanTitle(value: string | undefined): string {
  if (!value) return ""
  const collapsed = value.replace(/\s+/g, " ").trim()
  return collapsed.length > 80 ? `${collapsed.slice(0, 79)}…` : collapsed
}

function isGenericTitle(title: string): boolean {
  const lower = title.trim().toLowerCase()
  return !lower || lower === "subagent" || lower.startsWith("subagent ")
}

function firstString(record: Record<string, unknown>, keys: string[]): string | undefined {
  for (const key of keys) {
    const val = record[key]
    if (typeof val === "string" && val.trim()) return val.trim()
  }
  return undefined
}

function isRecord(value: unknown): value is Record<string, any> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}
