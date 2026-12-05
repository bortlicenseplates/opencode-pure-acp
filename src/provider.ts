import { promises as fs } from "node:fs"
import { fileURLToPath } from "node:url"
import type {
  JSONValue,
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3Content,
  LanguageModelV3FinishReason,
  LanguageModelV3GenerateResult,
  LanguageModelV3Message,
  LanguageModelV3Prompt,
  LanguageModelV3StreamPart,
  LanguageModelV3StreamResult,
  LanguageModelV3Usage,
} from "@ai-sdk/provider"
import type {
  AgentRegistry,
  AgentRuntime,
  ChildSessionRef,
  PromptAudio,
  PromptDocument,
  PromptEvent,
  PromptImage,
} from "./agents"
import type { AgySubagentWatcher } from "./agy-subagents"
import {
  AcpAbortError,
  AcpRpcError,
  AcpTimeoutError,
  type ElicitationRequest,
  type ElicitationResponse,
  type PermissionOutcome,
  type PermissionRequest,
  type PlanEntry,
} from "./acp/protocol"
import { isUserInputPermissionRequest } from "./elicitation"
import {
  extractSubagentDescriptors,
  isMirroredChildCompletionMessage,
  type MirrorTurnChannel,
  type MirrorTurnItem,
  type MirroredSubagent,
  type SubagentMirrorHub,
} from "./subagents"

export const ACP_UNSOLICITED_WAKE_TEXT = "[ACP background update]"

export interface ProviderElicitationInput {
  sessionID?: string
  agent: string
  request: ElicitationRequest
  signal?: AbortSignal
}

export interface ProviderPermissionQuestionInput {
  sessionID?: string
  agent: string
  request: PermissionRequest
  signal?: AbortSignal
}

export interface AcpProviderSdkOptions {
  /** Working directory used for ACP sessions that do not configure their own cwd. */
  cwd: string
  /** Optional handler routing ACP `elicitation/create` requests to OpenCode's native question UI. */
  onElicitation?: (input: ProviderElicitationInput) => Promise<ElicitationResponse>
  /** Optional handler routing permission-based user questions (e.g. `interaction_*`) to OpenCode's question UI. */
  onPermissionQuestion?: (input: ProviderPermissionQuestionInput) => Promise<PermissionOutcome>
  /** Optional hub creating and streaming native OpenCode child sessions for ACP subagents. */
  subagentHub?: SubagentMirrorHub
  /** Optional Antigravity (`agy`) transcript watcher for live subagent streaming. */
  agyWatcher?: AgySubagentWatcher
}

export interface AcpProviderSdk {
  languageModel(modelId: string): LanguageModelV3
  chat(modelId: string): LanguageModelV3
}

interface ConversationState {
  count: number
  prefix: string
}

interface MappedToolCall {
  toolName: string
  title: string
  input: Record<string, unknown>
}

interface TrackedTool {
  id: string
  toolName: string
  title: string
  kind?: string
  inputJson: string
  started: boolean
  called: boolean
  finished: boolean
  rawInput?: unknown
  rawOutput?: unknown
  content?: unknown
  locations?: Array<{ path: string; line?: number | null }>
}

const MAX_TOOL_OUTPUT_CHARS = 32_000
const TERMINAL_TOOL_STATUSES = new Set(["completed", "failed", "error", "cancelled", "canceled"])
const ERROR_TOOL_STATUSES = new Set(["failed", "error", "cancelled", "canceled"])

const ACTIVE_REGISTRIES_SYMBOL = Symbol.for("opencode-pure-acp.activeRegistries")

interface ActiveRegistryStore {
  byCwd: Map<string, AgentRegistry>
  latest?: AgentRegistry
}

function activeRegistryStore(): ActiveRegistryStore {
  const host = globalThis as Record<PropertyKey, unknown>
  let store = host[ACTIVE_REGISTRIES_SYMBOL] as ActiveRegistryStore | undefined
  if (!store) {
    store = { byCwd: new Map() }
    host[ACTIVE_REGISTRIES_SYMBOL] = store
  }
  return store
}

export function registerActiveRegistry(cwd: string, registry: AgentRegistry): void {
  const store = activeRegistryStore()
  store.byCwd.set(cwd, registry)
  store.latest = registry
}

function isRegistryLive(registry: AgentRegistry | undefined): registry is AgentRegistry {
  return Boolean(registry && !registry.disposed && !registry.draining)
}

export function unregisterActiveRegistry(cwd: string, registry: AgentRegistry): void {
  const store = activeRegistryStore()
  if (store.byCwd.get(cwd) === registry) {
    store.byCwd.delete(cwd)
  }
  if (store.latest === registry) {
    store.latest = [...store.byCwd.values()].find((candidate) => isRegistryLive(candidate))
  }
}

function resolveLiveRegistry(preferred: AgentRegistry, cwd: string): AgentRegistry | undefined {
  if (isRegistryLive(preferred)) return preferred
  const store = activeRegistryStore()
  const forCwd = store.byCwd.get(cwd)
  if (isRegistryLive(forCwd)) return forCwd
  if (isRegistryLive(store.latest)) return store.latest
  return undefined
}

/**
 * Exposes configured ACP agents directly to OpenCode as an in-process AI SDK v3
 * provider (`aisdk:opencode-pure-acp`). Emits native reasoning, text, and
 * provider-executed tool-call / tool-result stream parts without an HTTP proxy.
 */
export function createAcpProviderSdk(registry: AgentRegistry, options: AcpProviderSdkOptions): AcpProviderSdk {
  const conversations = new Map<string, ConversationState>()
  const makeModel = (modelId: string): LanguageModelV3 =>
    new AcpLanguageModel(
      modelId,
      registry,
      options.cwd,
      conversations,
      options.onElicitation,
      options.onPermissionQuestion,
      options.subagentHub,
      options.agyWatcher,
    )
  return {
    languageModel: makeModel,
    chat: makeModel,
  }
}

export class AcpLanguageModel implements LanguageModelV3 {
  readonly specificationVersion = "v3" as const
  readonly provider = "acp"
  readonly modelId: string
  readonly supportedUrls: Record<string, RegExp[]> = {}

  readonly #registry: AgentRegistry
  readonly #cwd: string
  readonly #conversations: Map<string, ConversationState>
  readonly #onElicitation?: (input: ProviderElicitationInput) => Promise<ElicitationResponse>
  readonly #onPermissionQuestion?: (input: ProviderPermissionQuestionInput) => Promise<PermissionOutcome>
  readonly #subagentHub?: SubagentMirrorHub
  readonly #agyWatcher?: AgySubagentWatcher

  constructor(
    modelId: string,
    registry: AgentRegistry,
    cwd: string,
    conversations: Map<string, ConversationState>,
    onElicitation?: (input: ProviderElicitationInput) => Promise<ElicitationResponse>,
    onPermissionQuestion?: (input: ProviderPermissionQuestionInput) => Promise<PermissionOutcome>,
    subagentHub?: SubagentMirrorHub,
    agyWatcher?: AgySubagentWatcher,
  ) {
    this.modelId = modelId
    this.#registry = registry
    this.#cwd = cwd
    this.#conversations = conversations
    this.#onElicitation = onElicitation
    this.#onPermissionQuestion = onPermissionQuestion
    this.#subagentHub = subagentHub
    this.#agyWatcher = agyWatcher
  }

  async doGenerate(options: LanguageModelV3CallOptions): Promise<LanguageModelV3GenerateResult> {
    const completionId = makeCompletionId()
    const timestamp = new Date()
    const headerSessionId = getHeader(options.headers, "x-acp-session")
    const requestKind = getHeader(options.headers, "x-acp-kind") || "primary"
    const isMirrorChild =
      getHeader(options.headers, "x-acp-mirror-child") === "1" ||
      Boolean(this.#subagentHub?.isMirroredChildSession(headerSessionId))
    if (isMirrorChild) {
      return this.#generateMirrorChild(options, completionId, timestamp, headerSessionId, requestKind !== "primary")
    }

    const registry = resolveLiveRegistry(this.#registry, this.#cwd)
    if (!registry) {
      const notice = "[ACP session interrupted: plugin was reloaded or disposed]"
      return {
        content: [{ type: "text", text: notice }],
        finishReason: { unified: "stop", raw: "disposed" },
        usage: estimateUsage("", notice),
        warnings: [],
        response: { id: completionId, timestamp, modelId: this.modelId },
      }
    }

    let activeRegistry = registry
    let resolved = await this.#resolveTurn(activeRegistry, options)
    if (!resolved.isAuxiliary && resolved.isMirroredSubagentWake) {
      const nextConversation = {
        count: options.prompt.length,
        prefix: resolved.prefix,
      }
      this.#conversations.set(resolved.conversationKey, nextConversation)
      await activeRegistry.sessionStore.setConversation(resolved.conversationKey, nextConversation)
      return {
        content: [],
        finishReason: { unified: "stop", raw: "subagent_mirror_complete" },
        usage: estimateUsage("", ""),
        warnings: [],
        response: { id: completionId, timestamp, modelId: this.modelId },
      }
    }
    const tools = new Map<string, TrackedTool>()
    const plans = new Map<string, Extract<PromptEvent, { type: "plan" }>>()
    const content: LanguageModelV3Content[] = []

    const runGenerate = async () =>
      resolved.runtime.prompt({
        prompt: resolved.prompt,
        ...(resolved.fallbackPrompt ? { fallbackPrompt: resolved.fallbackPrompt } : {}),
        ...(resolved.images.length > 0 ? { images: resolved.images } : {}),
        ...(resolved.audio.length > 0 ? { audio: resolved.audio } : {}),
        ...(resolved.documents.length > 0 ? { documents: resolved.documents } : {}),
        ...(resolved.fallbackImages && resolved.fallbackImages.length > 0
          ? { fallbackImages: resolved.fallbackImages }
          : {}),
        ...(resolved.fallbackAudio && resolved.fallbackAudio.length > 0
          ? { fallbackAudio: resolved.fallbackAudio }
          : {}),
        ...(resolved.fallbackDocuments && resolved.fallbackDocuments.length > 0
          ? { fallbackDocuments: resolved.fallbackDocuments }
          : {}),
        session: resolved.sessionLabel,
        cwd: resolved.acpCwd,
        newSession: resolved.newSession,
        persist: !resolved.isAuxiliary,
        model: resolved.acpModel,
        thoughtLevel: resolved.effectiveThoughtLevel,
        ...(resolved.acpMode ? { mode: resolved.acpMode } : {}),
        ...(resolved.steer ? { steer: true } : {}),
        signal: options.abortSignal,
        permission: resolved.permission,
        ...(resolved.elicitation ? { elicitation: resolved.elicitation } : {}),
        onEvent: (event) => {
          if (event.type === "tool") {
            updateTrackedTool(tools, event)
          } else if (event.type === "plan") {
            if (event.removed) {
              plans.delete(event.planId)
            } else {
              plans.set(event.planId, event)
            }
          }
        },
      })

    try {
      let outcome
      try {
        outcome = await runGenerate()
      } catch (firstError) {
        if (isDisposedError(firstError)) {
          const replacement = resolveLiveRegistry(this.#registry, this.#cwd)
          if (replacement && replacement !== activeRegistry) {
            activeRegistry = replacement
            resolved = await this.#resolveTurn(activeRegistry, options)
            tools.clear()
            outcome = await runGenerate()
          } else {
            throw firstError
          }
        } else {
          throw firstError
        }
      }

      if (!resolved.isAuxiliary) {
        const nextConversation = {
          count: options.prompt.length,
          prefix: resolved.prefix,
        }
        this.#conversations.set(resolved.conversationKey, nextConversation)
        await activeRegistry.sessionStore.setConversation(resolved.conversationKey, nextConversation)
      }

      if (outcome.thought) {
        content.push({ type: "reasoning", text: outcome.thought })
      }

      for (const tracked of tools.values()) {
        const finalCall = outcome.toolCalls.find((call) => call.id === tracked.id)
        const finalStatus = (finalCall?.status ?? "completed").toLowerCase()
        content.push({
          type: "tool-call",
          toolCallId: tracked.id,
          toolName: tracked.toolName,
          input: tracked.inputJson,
          providerExecuted: true,
          dynamic: true,
        })
        content.push({
          type: "tool-result",
          toolCallId: tracked.id,
          toolName: tracked.toolName,
          result: formatToolResult(tracked, finalStatus, resolved.runtime),
          ...(ERROR_TOOL_STATUSES.has(finalStatus) ? { isError: true } : {}),
          dynamic: true,
        })
      }

      for (const plan of plans.values()) {
        const rendered = renderPlanToolCall(plan)
        if (!rendered) continue
        const planCallId = `acp-plan-${plan.planId}`
        content.push({
          type: "tool-call",
          toolCallId: planCallId,
          toolName: rendered.toolName,
          input: rendered.inputJson,
          providerExecuted: true,
          dynamic: true,
        })
        content.push({
          type: "tool-result",
          toolCallId: planCallId,
          toolName: rendered.toolName,
          result: rendered.result,
          dynamic: true,
        })
      }

      if (outcome.text) {
        content.push({ type: "text", text: outcome.text })
      }

      return {
        content,
        finishReason: mapFinishReason(outcome.stopReason),
        usage: estimateUsage(resolved.prompt, outcome.text, outcome.thought),
        warnings: [],
        response: { id: completionId, timestamp, modelId: this.modelId },
      }
    } catch (error) {
      const label = errorLabel(error)
      const notice = `[ACP ${label}: ${errorMessage(error)}]`
      console.error(`[opencode-pure-acp/provider] ${errorMessage(error)}`)
      return {
        content: [{ type: "text", text: notice }],
        finishReason: { unified: "stop", raw: label },
        usage: estimateUsage(resolved.prompt, notice),
        warnings: [],
        response: { id: completionId, timestamp, modelId: this.modelId },
      }
    } finally {
      if (resolved.isAuxiliary) void resolved.runtime.reset(resolved.sessionLabel).catch(() => {})
    }
  }

  async doStream(options: LanguageModelV3CallOptions): Promise<LanguageModelV3StreamResult> {
    const completionId = makeCompletionId()
    const timestamp = new Date()
    const modelId = this.modelId
    const conversations = this.#conversations
    const headerSessionId = getHeader(options.headers, "x-acp-session")
    const requestKind = getHeader(options.headers, "x-acp-kind") || "primary"
    const isMirrorChild =
      getHeader(options.headers, "x-acp-mirror-child") === "1" ||
      Boolean(this.#subagentHub?.isMirroredChildSession(headerSessionId))
    if (isMirrorChild) {
      return this.#streamMirrorChild(options, completionId, timestamp, headerSessionId, requestKind !== "primary")
    }

    const registry = resolveLiveRegistry(this.#registry, this.#cwd)
    if (!registry) {
      const notice = "[ACP session interrupted: plugin was reloaded or disposed]"
      const stream = new ReadableStream<LanguageModelV3StreamPart>({
        start(streamController) {
          streamController.enqueue({ type: "stream-start", warnings: [] })
          streamController.enqueue({ type: "response-metadata", id: completionId, timestamp, modelId })
          streamController.enqueue({ type: "text-start", id: "text-1" })
          streamController.enqueue({ type: "text-delta", id: "text-1", delta: notice })
          streamController.enqueue({ type: "text-end", id: "text-1" })
          streamController.enqueue({
            type: "finish",
            finishReason: { unified: "stop", raw: "disposed" },
            usage: estimateUsage("", notice),
          })
          streamController.close()
        },
      })
      return { stream }
    }

    const resolved = await this.#resolveTurn(registry, options)
    const resolveForRegistry = (nextRegistry: AgentRegistry) => this.#resolveTurn(nextRegistry, options)
    const preferredRegistry = this.#registry
    const modelCwd = this.#cwd
    const subagentHub = this.#subagentHub
    const agyWatcher = this.#agyWatcher

    const controller = new AbortController()
    const onClientAbort = () => controller.abort()
    if (options.abortSignal?.aborted) {
      controller.abort()
    } else {
      options.abortSignal?.addEventListener("abort", onClientAbort, { once: true })
    }

    let closed = false

    const stream = new ReadableStream<LanguageModelV3StreamPart>({
      start(streamController) {
        const emit = (part: LanguageModelV3StreamPart) => {
          if (closed) return
          try {
            streamController.enqueue(part)
          } catch {
            closed = true
          }
        }

        let partSeq = 0
        let activeTextId: string | undefined
        let activeReasoningId: string | undefined
        let streamedText = ""
        let streamedThought = ""
        let emittedAny = false
        let emittedFinish = false
        let planSeq = 0
        const tools = new Map<string, TrackedTool>()

        const closeText = () => {
          if (!activeTextId) return
          emit({ type: "text-end", id: activeTextId })
          activeTextId = undefined
        }

        const closeReasoning = () => {
          if (!activeReasoningId) return
          emit({ type: "reasoning-end", id: activeReasoningId })
          activeReasoningId = undefined
        }

        const closeContentBlocks = () => {
          closeReasoning()
          closeText()
        }

        const emitFinish = (finishReason: LanguageModelV3FinishReason, usage: LanguageModelV3Usage) => {
          if (emittedFinish || closed) return
          emittedFinish = true
          emit({ type: "finish", finishReason, usage })
        }

        const emitText = (delta: string) => {
          if (!delta) return
          emittedAny = true
          closeReasoning()
          if (!activeTextId) {
            activeTextId = `text-${++partSeq}`
            emit({ type: "text-start", id: activeTextId })
          }
          streamedText += delta
          emit({ type: "text-delta", id: activeTextId, delta })
        }

        const emitReasoning = (delta: string) => {
          if (!delta) return
          emittedAny = true
          closeText()
          if (!activeReasoningId) {
            activeReasoningId = `reasoning-${++partSeq}`
            emit({ type: "reasoning-start", id: activeReasoningId })
          }
          streamedThought += delta
          emit({ type: "reasoning-delta", id: activeReasoningId, delta })
        }

        const emitToolCallIfNeeded = (tracked: TrackedTool) => {
          if (!tracked.started) {
            emittedAny = true
            closeContentBlocks()
            tracked.started = true
            emit({
              type: "tool-input-start",
              id: tracked.id,
              toolName: tracked.toolName,
              title: tracked.title,
              providerExecuted: true,
              dynamic: true,
            })
          }
          if (!tracked.called) {
            tracked.called = true
            emit({ type: "tool-input-end", id: tracked.id })
            emit({
              type: "tool-call",
              toolCallId: tracked.id,
              toolName: tracked.toolName,
              input: tracked.inputJson,
              providerExecuted: true,
              dynamic: true,
            })
          }
        }

        const emitToolResult = (tracked: TrackedTool, status: string, runtimeForTools?: AgentRuntime) => {
          if (tracked.finished) return
          emitToolCallIfNeeded(tracked)
          tracked.finished = true
          emit({
            type: "tool-result",
            toolCallId: tracked.id,
            toolName: tracked.toolName,
            result: formatToolResult(tracked, status, runtimeForTools),
            ...(ERROR_TOOL_STATUSES.has(status) ? { isError: true } : {}),
            dynamic: true,
          })
        }

        emit({ type: "stream-start", warnings: [] })
        emit({ type: "response-metadata", id: completionId, timestamp, modelId })

        void (async () => {
          let activeRegistry = registry
          let activeResolved = resolved
          let parentWatcherStarted = false
          const childEventQueues = new Map<string, Promise<void>>()
          const activeRemoteChildren = new Set<string>()
          const mirroredToolSubagents = new Map<
            string,
            {
              entriesPromise: Promise<MirroredSubagent[]>
              resolvedChildIds: string[]
              isAgyAsync: boolean
              settled: boolean
            }
          >()

          const ensureParentAgyWatcher = () => {
            if (parentWatcherStarted || !agyWatcher || activeResolved.isAuxiliary || !activeResolved.headerSessionId) {
              return
            }
            const acpSid = activeResolved.runtime.sessionIdFor?.(activeResolved.sessionLabel)
            if (!acpSid) return
            parentWatcherStarted = true
            agyWatcher.watchParent({
              parentSessionID: activeResolved.headerSessionId,
              parentAcpSessionId: acpSid,
              agentName: activeResolved.runtime.name,
              agentArgs: activeResolved.runtime.args,
            })
          }

          const enqueueRemoteChild = (remoteId: string, work: () => Promise<void>) => {
            const prev = childEventQueues.get(remoteId) ?? Promise.resolve()
            const next = prev.then(work, work).catch(() => {})
            childEventQueues.set(remoteId, next)
          }

          const mirrorRemoteChildEvent = (childRef: ChildSessionRef, event: PromptEvent) => {
            if (!subagentHub || activeResolved.isAuxiliary || !activeResolved.headerSessionId) return false
            const parentSessionID = activeResolved.headerSessionId
            const agentName = activeResolved.runtime.name
            activeRemoteChildren.add(childRef.id)
            enqueueRemoteChild(childRef.id, async () => {
              const nestedParent = childRef.parentId ? subagentHub.getByRemoteSessionId(childRef.parentId) : undefined
              const subagent = await subagentHub.ensureSubagent({
                parentSessionID,
                agentName,
                descriptor: {
                  key: `remote:${childRef.id}`,
                  title: childRef.title || `Subagent ${childRef.id.slice(0, 8)}`,
                  prompt: childRef.description || childRef.title || "Delegated ACP subagent task",
                  remoteSessionId: childRef.id,
                  ...(nestedParent ? { parentSessionID: nestedParent.childSessionID } : {}),
                },
              })
              if (!subagent) return
              if (event.type === "subagent_state") {
                if (event.status === "idle" || event.status === "error" || event.status === "cancelled") {
                  subagentHub.finishTurn(subagent, {
                    stopReason: event.stopReason ?? event.status,
                    ...(event.status === "error" ? { error: "Subagent failed" } : {}),
                  })
                  activeRemoteChildren.delete(childRef.id)
                }
                return
              }
              const stripped = stripChildEventMetadata(event, childRef.title)
              subagentHub.pushEvent(subagent, stripped)
            })
            return true
          }

          const mirrorToolSubagent = (tracked: TrackedTool, status: string, isTerminal: boolean) => {
            if (!subagentHub || activeResolved.isAuxiliary || !activeResolved.headerSessionId) return
            const parentSessionID = activeResolved.headerSessionId
            const agentName = activeResolved.runtime.name
            const rawInput = isRecord(tracked.rawInput) ? tracked.rawInput : undefined

            let entry = mirroredToolSubagents.get(tracked.id)
            if (!entry) {
              const descriptors = extractSubagentDescriptors(tracked.id, tracked.title, tracked.kind, rawInput)
              if (!descriptors || descriptors.length === 0) return
              const acpSid = activeResolved.runtime.sessionIdFor?.(activeResolved.sessionLabel)
              const agentInfoName = activeResolved.runtime.summary?.().agentInfo?.name
              const isAgyAsync = Boolean(
                agyWatcher &&
                  acpSid &&
                  agyWatcher.canWatchParent(acpSid, activeResolved.runtime.args, agentInfoName) &&
                  isAsyncSubagentLaunch(tracked.title, rawInput),
              )
              const resolvedChildIds: string[] = []
              const entriesPromise = (async () => {
                const created: MirroredSubagent[] = []
                for (const descriptor of descriptors) {
                  const sub = await subagentHub.ensureSubagent({
                    parentSessionID,
                    agentName,
                    descriptor,
                  })
                  if (sub) {
                    created.push(sub)
                    resolvedChildIds.push(sub.childSessionID)
                    if (isAgyAsync && agyWatcher && acpSid) {
                      agyWatcher.trackLaunch({
                        parentSessionID,
                        parentAcpSessionId: acpSid,
                        agentName,
                        agentArgs: activeResolved.runtime.args,
                        subagent: sub,
                      })
                    }
                  }
                }
                return created
              })()
              entry = { entriesPromise, resolvedChildIds, isAgyAsync, settled: false }
              mirroredToolSubagents.set(tracked.id, entry)
            }

            // Link ACP v2 session reference content blocks if present.
            const linkedSessionId = extractSessionRefFromContent(tracked.content)
            if (linkedSessionId) {
              void entry.entriesPromise.then((subs) => {
                if (subs[0]) subagentHub.bindRemoteSessionId(subs[0], linkedSessionId)
              })
            }

            if (isTerminal && !entry.settled) {
              // For async agy subagents, a successful `invoke_subagent` tool completion only means
              // the subagent was launched — keep the child mirror open while `agyWatcher` tails it!
              if (entry.isAgyAsync && !ERROR_TOOL_STATUSES.has(status)) {
                return
              }
              entry.settled = true
              const resultText = formatToolResultAsText(tracked, status, activeResolved.runtime)
              void entry.entriesPromise.then((subs) => {
                for (const sub of subs) {
                  // Do not close if a remote ACP stream or agy watcher already bound & drives this child.
                  if (sub.remoteSessionId && activeRemoteChildren.has(sub.remoteSessionId)) continue
                  if (resultText) {
                    subagentHub.pushEvent(sub, { type: "text", text: resultText })
                  }
                  subagentHub.finishTurn(sub, {
                    stopReason: ERROR_TOOL_STATUSES.has(status) ? status : "end_turn",
                    ...(ERROR_TOOL_STATUSES.has(status) ? { error: resultText || status } : {}),
                  })
                }
              })
            }
          }

          const handlePromptEvent = (event: PromptEvent) => {
            if (closed) return
            ensureParentAgyWatcher()

            if (event.type === "subagent_state") {
              mirrorRemoteChildEvent(event.childSession, event)
              return
            }
            if ("childSession" in event && event.childSession) {
              if (mirrorRemoteChildEvent(event.childSession, event)) return
            }

            if (event.type === "text" && event.text) {
              emitText(event.text)
            } else if (event.type === "thought" && event.text) {
              emitReasoning(event.text)
            } else if (event.type === "plan") {
              if (event.removed) return
              const rendered = renderPlanToolCall(event)
              if (!rendered) return
              closeContentBlocks()
              const planCallId = `acp-plan-${event.planId}-${++planSeq}`
              emittedAny = true
              emit({
                type: "tool-call",
                toolCallId: planCallId,
                toolName: rendered.toolName,
                input: rendered.inputJson,
                providerExecuted: true,
                dynamic: true,
              })
              emit({
                type: "tool-result",
                toolCallId: planCallId,
                toolName: rendered.toolName,
                result: rendered.result,
                dynamic: true,
              })
            } else if (event.type === "tool") {
              const tracked = updateTrackedTool(tools, event)
              const status = event.status.toLowerCase()
              const isTerminal = TERMINAL_TOOL_STATUSES.has(status)
              const hasMetadata =
                tracked.rawInput !== undefined ||
                (tracked.locations !== undefined && tracked.locations.length > 0) ||
                (tracked.kind !== undefined && Boolean(tracked.title && tracked.title !== tracked.id))

              if (!tracked.called && (hasMetadata || isTerminal)) {
                emitToolCallIfNeeded(tracked)
              }

              if (hasMetadata || isTerminal) {
                mirrorToolSubagent(tracked, status, isTerminal)
              }

              if (isTerminal) {
                const mirrored = mirroredToolSubagents.get(tracked.id)
                if (
                  mirrored &&
                  mirrored.resolvedChildIds.length > 0 &&
                  tracked.content === undefined &&
                  tracked.rawOutput === undefined &&
                  !ERROR_TOOL_STATUSES.has(status)
                ) {
                  tracked.rawOutput = `Subagent session: ${mirrored.resolvedChildIds.join(", ")} (press Down to inspect)`
                }
                emitToolResult(tracked, status, activeResolved.runtime)
              }
            }
          }

          const runStreamPrompt = () =>
            activeResolved.runtime.prompt({
              prompt: activeResolved.prompt,
              ...(activeResolved.fallbackPrompt ? { fallbackPrompt: activeResolved.fallbackPrompt } : {}),
              ...(activeResolved.images.length > 0 ? { images: activeResolved.images } : {}),
              ...(activeResolved.audio.length > 0 ? { audio: activeResolved.audio } : {}),
              ...(activeResolved.documents.length > 0 ? { documents: activeResolved.documents } : {}),
              ...(activeResolved.fallbackImages && activeResolved.fallbackImages.length > 0
                ? { fallbackImages: activeResolved.fallbackImages }
                : {}),
              ...(activeResolved.fallbackAudio && activeResolved.fallbackAudio.length > 0
                ? { fallbackAudio: activeResolved.fallbackAudio }
                : {}),
              ...(activeResolved.fallbackDocuments && activeResolved.fallbackDocuments.length > 0
                ? { fallbackDocuments: activeResolved.fallbackDocuments }
                : {}),
              session: activeResolved.sessionLabel,
              cwd: activeResolved.acpCwd,
              newSession: activeResolved.newSession,
              persist: !activeResolved.isAuxiliary,
              model: activeResolved.acpModel,
              thoughtLevel: activeResolved.effectiveThoughtLevel,
              ...(activeResolved.acpMode ? { mode: activeResolved.acpMode } : {}),
              ...(activeResolved.steer ? { steer: true } : {}),
              signal: controller.signal,
              permission: activeResolved.permission,
              ...(activeResolved.elicitation ? { elicitation: activeResolved.elicitation } : {}),
              onEvent: handlePromptEvent,
            })

          try {
            // If OpenCode woke the parent solely because one of our mirrored ACP
            // child sessions finished, avoid sending a redundant prompt back to
            // the ACP agent (which already handles subagent completion internally).
            if (!activeResolved.isAuxiliary && activeResolved.isMirroredSubagentWake) {
              if (
                typeof activeResolved.runtime.hasUnsolicited === "function" &&
                activeResolved.runtime.hasUnsolicited(activeResolved.sessionLabel)
              ) {
                await activeResolved.runtime.streamUnsolicited(
                  activeResolved.sessionLabel,
                  handlePromptEvent,
                  { signal: controller.signal },
                )
              }
              const nextConversation = {
                count: options.prompt.length,
                prefix: activeResolved.prefix,
              }
              conversations.set(activeResolved.conversationKey, nextConversation)
              await activeRegistry.sessionStore.setConversation(activeResolved.conversationKey, nextConversation)

              for (const tracked of tools.values()) {
                if (!tracked.finished) {
                  emitToolResult(tracked, "completed", activeResolved.runtime)
                }
              }
              closeContentBlocks()
              emitFinish(
                { unified: "stop", raw: "subagent_mirror_complete" },
                estimateUsage("", streamedText, streamedThought),
              )
              return
            }

            // If woken by our synthetic background-update marker, stream the
            // buffered/live unsolicited ACP updates directly without sending a
            // redundant prompt to the ACP server.
            if (
              !activeResolved.isAuxiliary &&
              activeResolved.isUnsolicitedWake &&
              typeof activeResolved.runtime.hasUnsolicited === "function" &&
              activeResolved.runtime.hasUnsolicited(activeResolved.sessionLabel)
            ) {
              await activeResolved.runtime.streamUnsolicited(
                activeResolved.sessionLabel,
                handlePromptEvent,
                { signal: controller.signal },
              )
              const nextConversation = {
                count: options.prompt.length,
                prefix: activeResolved.prefix,
              }
              conversations.set(activeResolved.conversationKey, nextConversation)
              await activeRegistry.sessionStore.setConversation(activeResolved.conversationKey, nextConversation)

              for (const tracked of tools.values()) {
                if (!tracked.finished) {
                  emitToolResult(tracked, "completed", activeResolved.runtime)
                }
              }
              closeContentBlocks()
              emitFinish(
                { unified: "stop", raw: "unsolicited_update" },
                estimateUsage(activeResolved.prompt, streamedText, streamedThought),
              )
              return
            }

            // Flush any unsolicited background output that arrived before a real user prompt.
            if (
              !activeResolved.isAuxiliary &&
              typeof activeResolved.runtime.hasUnsolicited === "function" &&
              activeResolved.runtime.hasUnsolicited(activeResolved.sessionLabel)
            ) {
              const buffered = activeResolved.runtime.drainUnsolicited(activeResolved.sessionLabel)
              for (const event of buffered.events) {
                handlePromptEvent(event)
              }
              if (streamedText) emitText("\n\n")
            }

            let outcome
            try {
              outcome = await runStreamPrompt()
            } catch (firstError) {
              if (!emittedAny && !closed && !controller.signal.aborted && isDisposedError(firstError)) {
                const replacement = resolveLiveRegistry(preferredRegistry, modelCwd)
                if (replacement && replacement !== activeRegistry) {
                  activeRegistry = replacement
                  activeResolved = await resolveForRegistry(replacement)
                  outcome = await runStreamPrompt()
                } else {
                  throw firstError
                }
              } else {
                throw firstError
              }
            }

            if (!activeResolved.isAuxiliary) {
              const nextConversation = {
                count: options.prompt.length,
                prefix: activeResolved.prefix,
              }
              conversations.set(activeResolved.conversationKey, nextConversation)
              await activeRegistry.sessionStore.setConversation(activeResolved.conversationKey, nextConversation)
            }

            // Flush any tools that never emitted a terminal status update.
            for (const tracked of tools.values()) {
              if (!tracked.finished) {
                const finalCall = outcome.toolCalls.find((call) => call.id === tracked.id)
                emitToolResult(tracked, (finalCall?.status ?? "completed").toLowerCase(), activeResolved.runtime)
              }
            }

            // Settle synchronous remote child streams (e.g. `opencode acp` stops sending
            // child-session updates once the parent prompt turn completes).
            if (subagentHub && activeRemoteChildren.size > 0) {
              for (const remoteId of [...activeRemoteChildren]) {
                enqueueRemoteChild(remoteId, async () => {
                  const sub = subagentHub.getByRemoteSessionId(remoteId)
                  if (sub) subagentHub.finishTurn(sub, { stopReason: outcome.stopReason })
                })
              }
              activeRemoteChildren.clear()
            }

            // Settle synchronous tool-backed subagents that never sent a terminal tool_call_update.
            if (subagentHub && mirroredToolSubagents.size > 0) {
              for (const [toolId, entry] of mirroredToolSubagents.entries()) {
                if (entry.settled || entry.isAgyAsync) continue
                entry.settled = true
                const tracked = tools.get(toolId)
                const finalCall = outcome.toolCalls.find((call) => call.id === toolId)
                const status = (finalCall?.status ?? "completed").toLowerCase()
                const resultText = tracked ? formatToolResultAsText(tracked, status, activeResolved.runtime) : ""
                void entry.entriesPromise.then((subs) => {
                  for (const sub of subs) {
                    if (resultText) subagentHub.pushEvent(sub, { type: "text", text: resultText })
                    subagentHub.finishTurn(sub, { stopReason: status })
                  }
                })
              }
            }

            if (outcome.thought) {
              const thoughtRemainder = outcome.thought.startsWith(streamedThought)
                ? outcome.thought.slice(streamedThought.length)
                : ""
              if (thoughtRemainder) emitReasoning(thoughtRemainder)
            }
            const textRemainder = outcome.text.startsWith(streamedText)
              ? outcome.text.slice(streamedText.length)
              : ""
            if (textRemainder) emitText(textRemainder)

            closeContentBlocks()
            emitFinish(
              mapFinishReason(outcome.stopReason),
              estimateUsage(activeResolved.prompt, outcome.text, outcome.thought ?? streamedThought),
            )
          } catch (error) {
            const message = errorMessage(error)
            console.error(`[opencode-pure-acp/provider] ${message}`)

            for (const tracked of tools.values()) {
              if (!tracked.finished) {
                emitToolResult(tracked, error instanceof AcpTimeoutError ? "cancelled" : "failed", activeResolved.runtime)
              }
            }

            // Finish cleanly with unified "stop" so OpenCode never crashes on an
            // unknown finish reason or loops retrying a dead/reset ACP session.
            const label = errorLabel(error)
            const notice = `${streamedText ? "\n\n" : ""}[ACP ${label}: ${message}]`
            if (!closed && !controller.signal.aborted) {
              emitText(notice)
              closeContentBlocks()
              emitFinish(
                { unified: "stop", raw: label },
                estimateUsage(activeResolved.prompt, streamedText + notice, streamedThought),
              )
            }
          } finally {
            options.abortSignal?.removeEventListener("abort", onClientAbort)
            if (activeResolved.isAuxiliary) void activeResolved.runtime.reset(activeResolved.sessionLabel).catch(() => {})
            if (!closed && !emittedFinish && !controller.signal.aborted) {
              closeContentBlocks()
              emitFinish(
                { unified: "stop", raw: "stop" },
                estimateUsage(activeResolved.prompt, streamedText, streamedThought),
              )
            }
            if (!closed) {
              closed = true
              try {
                streamController.close()
              } catch {
                // stream already closed or cancelled
              }
            }
          }
        })()
      },
      cancel() {
        closed = true
        controller.abort()
      },
    })

    return { stream }
  }

  async #resolveTurn(registry: AgentRegistry, options: LanguageModelV3CallOptions) {
    const rawModel = this.modelId.trim() || registry.defaultAgent
    const parsed = parseRequestedModel(rawModel)
    if (!registry.names.includes(parsed.agent)) {
      throw new Error(`Unknown ACP agent "${parsed.agent}". Configured agents: ${registry.names.join(", ")}`)
    }

    const runtime = registry.resolve(parsed.agent)
    const acpModel = getHeader(options.headers, "x-acp-model") || parsed.model
    if (acpModel && runtime.models.length > 0 && !runtime.models.some((option) => option.value === acpModel)) {
      const values = runtime.models.map((option) => option.value).join(", ")
      throw new Error(`Unknown ACP model "${acpModel}" for agent "${runtime.name}". Available: ${values}`)
    }

    const acpThoughtLevel = getHeader(options.headers, "x-acp-thought-level")
    if (acpThoughtLevel) {
      const availableLevels = runtime.thoughtLevelsForModel(acpModel)
      if (availableLevels.length > 0 && !availableLevels.some((option) => option.value === acpThoughtLevel)) {
        const values = availableLevels.map((option) => option.value).join(", ")
        throw new Error(
          `Unknown ACP thinking level "${acpThoughtLevel}" for agent "${runtime.name}"` +
            `${acpModel ? ` (model ${acpModel})` : ""}. Available: ${values}`,
        )
      }
      if (availableLevels.length === 0 && runtime.hasProbedThoughtLevels(acpModel)) {
        throw new Error(
          `ACP model "${acpModel ?? runtime.defaultModel ?? runtime.name}" on agent "${runtime.name}" does not support thinking levels.`,
        )
      }
    }

    const acpMode = getHeader(options.headers, "x-acp-mode")
    const steer = getHeader(options.headers, "x-acp-steer") === "1"
    const maxReplayChars = registry.config.maxReplayChars ?? 48_000
    const agent = registry.config.agents.find((item) => item.name === runtime.name)
    const baseSessionLabel = getHeader(options.headers, "x-acp-session") || `provider:${runtime.name}`
    const requestKind = getHeader(options.headers, "x-acp-kind") || "primary"
    const isAuxiliary = requestKind !== "primary"
    const turnId = makeCompletionId()
    const sessionLabel = isAuxiliary ? `${baseSessionLabel}:${requestKind}:${turnId}` : baseSessionLabel
    const conversationKey = `${runtime.name}:${baseSessionLabel}`

    const acpCwd = agent?.cwd ?? this.#cwd
    const messages = options.prompt
    const prefix = conversationPrefix(messages)
    let previous = isAuxiliary ? undefined : this.#conversations.get(conversationKey)
    if (!isAuxiliary && !previous) {
      const persisted = await registry.sessionStore.getConversation(conversationKey)
      if (persisted) {
        previous = { count: persisted.count, prefix: persisted.prefix }
        this.#conversations.set(conversationKey, previous)
      }
    }
    const hasLiveSession = runtime.hasSession(sessionLabel)
    const hasPersistedSession =
      !isAuxiliary && !hasLiveSession && typeof runtime.hasPersistedSession === "function"
        ? await runtime.hasPersistedSession(sessionLabel, acpCwd)
        : false
    const canContinue =
      !isAuxiliary &&
      previous !== undefined &&
      (hasLiveSession || hasPersistedSession) &&
      previous.prefix === prefix &&
      messages.length > previous.count
    const newSession = !canContinue
    const pending = canContinue && previous ? stripLeadingAssistant(messages.slice(previous.count)) : messages
    const rawTurnMessages = pending.length > 0 ? pending : messages.slice(-1)
    const mirrorWakeHeader = !isAuxiliary && getHeader(options.headers, "x-acp-mirror-wake") === "1"
    const isMirrorNotice = (msg: LanguageModelV3Message) =>
      msg.role === "user" &&
      Boolean(this.#subagentHub) &&
      isMirroredChildCompletionMessage(
        { text: messageText(msg) },
        (id) => Boolean(this.#subagentHub?.isMirroredChildSession(id)),
      )
    const hadMirrorNotice = !isAuxiliary && rawTurnMessages.some(isMirrorNotice)
    const filteredTurnMessages = !isAuxiliary ? rawTurnMessages.filter((msg) => !isMirrorNotice(msg)) : rawTurnMessages
    const isMirroredSubagentWake =
      !isAuxiliary && (mirrorWakeHeader || (hadMirrorNotice && filteredTurnMessages.length === 0))
    const turnMessages = filteredTurnMessages.length > 0 ? filteredTurnMessages : rawTurnMessages

    const lastUserMessage = [...messages].reverse().find((msg) => msg.role === "user")
    const isUnsolicitedWake =
      !isAuxiliary &&
      !isMirroredSubagentWake &&
      lastUserMessage !== undefined &&
      messageText(lastUserMessage).trim() === ACP_UNSOLICITED_WAKE_TEXT

    const { images, audio, documents } = isMirroredSubagentWake
      ? { images: [], audio: [], documents: [] }
      : await extractAttachments(turnMessages)
    const prompt = isMirroredSubagentWake ? "" : composePrompt(turnMessages, canContinue ? 0 : maxReplayChars)
    if (!isMirroredSubagentWake && !prompt.trim() && images.length === 0 && audio.length === 0 && documents.length === 0) {
      throw new Error("Empty prompt")
    }

    let fallbackPrompt: string | undefined
    let fallbackImages: PromptImage[] | undefined
    let fallbackAudio: PromptAudio[] | undefined
    let fallbackDocuments: PromptDocument[] | undefined
    if (canContinue) {
      const fullPrompt = composePrompt(messages, maxReplayChars).trim()
      if (fullPrompt) {
        fallbackPrompt = fullPrompt
        const fullAttachments = await extractAttachments(messages)
        fallbackImages = fullAttachments.images
        fallbackAudio = fullAttachments.audio
        fallbackDocuments = fullAttachments.documents
      }
    }

    const headerSessionId = getHeader(options.headers, "x-acp-session")
    const permission = async (permissionRequest: PermissionRequest): Promise<PermissionOutcome> => {
      if (
        !isAuxiliary &&
        this.#onPermissionQuestion &&
        isUserInputPermissionRequest(permissionRequest)
      ) {
        return this.#onPermissionQuestion({
          sessionID: headerSessionId,
          agent: runtime.name,
          request: permissionRequest,
          signal: options.abortSignal,
        })
      }
      return runtime.permission === "deny" ? "deny" : "allow"
    }
    const elicitation =
      !isAuxiliary && this.#onElicitation
        ? (request: ElicitationRequest) =>
            this.#onElicitation!({
              sessionID: headerSessionId,
              agent: runtime.name,
              request,
              signal: options.abortSignal,
            })
        : undefined
    const effectiveThoughtLevel = isAuxiliary ? undefined : acpThoughtLevel

    return {
      runtime,
      acpModel,
      acpMode: isAuxiliary ? undefined : acpMode,
      steer: !isAuxiliary && steer,
      isUnsolicitedWake,
      isMirroredSubagentWake,
      headerSessionId,
      acpCwd,
      sessionLabel,
      conversationKey,
      isAuxiliary,
      prefix,
      newSession,
      prompt: prompt.trim() || "See attached file(s).",
      fallbackPrompt,
      images,
      audio,
      documents,
      fallbackImages,
      fallbackAudio,
      fallbackDocuments,
      permission,
      elicitation,
      effectiveThoughtLevel,
    }
  }

  async #generateMirrorChild(
    options: LanguageModelV3CallOptions,
    completionId: string,
    timestamp: Date,
    childSessionID: string | undefined,
    isAuxiliary: boolean,
  ): Promise<LanguageModelV3GenerateResult> {
    const subagent = this.#subagentHub?.getByChildSessionID(childSessionID)
    if (isAuxiliary) {
      const title = subagent?.title || "Subagent"
      return {
        content: [{ type: "text", text: title }],
        finishReason: { unified: "stop", raw: "mirror_title" },
        usage: estimateUsage("", title),
        warnings: [],
        response: { id: completionId, timestamp, modelId: this.modelId },
      }
    }
    const channel = childSessionID ? this.#subagentHub?.consumeTurn(childSessionID) : undefined
    if (!channel) {
      const notice =
        "[ACP subagent mirror: this is a read-only view of an external ACP subagent. Send follow-ups from the parent session.]"
      return {
        content: [{ type: "text", text: notice }],
        finishReason: { unified: "stop", raw: "mirror_readonly" },
        usage: estimateUsage("", notice),
        warnings: [],
        response: { id: completionId, timestamp, modelId: this.modelId },
      }
    }

    const content: LanguageModelV3Content[] = []
    const tools = new Map<string, TrackedTool>()
    let text = ""
    let thought = ""
    let stopReason = "end_turn"

    await new Promise<void>((resolveWait) => {
      let settled = false
      const done = () => {
        if (settled) return
        settled = true
        options.abortSignal?.removeEventListener("abort", onAbort)
        unsub()
        resolveWait()
      }
      const onAbort = () => {
        stopReason = "cancelled"
        done()
      }
      const unsub = channel.subscribe((item: MirrorTurnItem) => {
        if (item.type === "done") {
          stopReason = item.stopReason ?? "end_turn"
          if (item.error && !text.trim()) text = `[Subagent error: ${item.error}]`
          done()
          return
        }
        if (item.type === "text" && item.text) text += item.text
        else if (item.type === "thought" && item.text) thought += item.text
        else if (item.type === "tool") updateTrackedTool(tools, item)
      })
      if (options.abortSignal?.aborted) onAbort()
      else options.abortSignal?.addEventListener("abort", onAbort, { once: true })
    })

    if (thought) content.push({ type: "reasoning", text: thought })
    for (const tracked of tools.values()) {
      content.push({
        type: "tool-call",
        toolCallId: tracked.id,
        toolName: tracked.toolName,
        input: tracked.inputJson,
        providerExecuted: true,
        dynamic: true,
      })
      content.push({
        type: "tool-result",
        toolCallId: tracked.id,
        toolName: tracked.toolName,
        result: formatToolResult(tracked, "completed"),
        dynamic: true,
      })
    }
    if (text) content.push({ type: "text", text })

    return {
      content,
      finishReason: mapFinishReason(stopReason),
      usage: estimateUsage(channel.promptText, text, thought),
      warnings: [],
      response: { id: completionId, timestamp, modelId: this.modelId },
    }
  }

  async #streamMirrorChild(
    options: LanguageModelV3CallOptions,
    completionId: string,
    timestamp: Date,
    childSessionID: string | undefined,
    isAuxiliary: boolean,
  ): Promise<LanguageModelV3StreamResult> {
    const modelId = this.modelId
    const subagent = this.#subagentHub?.getByChildSessionID(childSessionID)
    if (isAuxiliary) {
      const title = subagent?.title || "Subagent"
      const stream = new ReadableStream<LanguageModelV3StreamPart>({
        start(streamController) {
          streamController.enqueue({ type: "stream-start", warnings: [] })
          streamController.enqueue({ type: "response-metadata", id: completionId, timestamp, modelId })
          streamController.enqueue({ type: "text-start", id: "text-1" })
          streamController.enqueue({ type: "text-delta", id: "text-1", delta: title })
          streamController.enqueue({ type: "text-end", id: "text-1" })
          streamController.enqueue({
            type: "finish",
            finishReason: { unified: "stop", raw: "mirror_title" },
            usage: estimateUsage("", title),
          })
          streamController.close()
        },
      })
      return { stream }
    }

    const channel = childSessionID ? this.#subagentHub?.consumeTurn(childSessionID) : undefined
    if (!channel) {
      const notice =
        "[ACP subagent mirror: this is a read-only view of an external ACP subagent. Send follow-ups from the parent session.]"
      const stream = new ReadableStream<LanguageModelV3StreamPart>({
        start(streamController) {
          streamController.enqueue({ type: "stream-start", warnings: [] })
          streamController.enqueue({ type: "response-metadata", id: completionId, timestamp, modelId })
          streamController.enqueue({ type: "text-start", id: "text-1" })
          streamController.enqueue({ type: "text-delta", id: "text-1", delta: notice })
          streamController.enqueue({ type: "text-end", id: "text-1" })
          streamController.enqueue({
            type: "finish",
            finishReason: { unified: "stop", raw: "mirror_readonly" },
            usage: estimateUsage("", notice),
          })
          streamController.close()
        },
      })
      return { stream }
    }

    let closed = false
    let unsub: (() => void) | undefined
    const onAbort = () => {
      if (closed) return
      finishStream("cancelled")
    }

    let finishStream!: (stopReason?: string, error?: string) => void

    const stream = new ReadableStream<LanguageModelV3StreamPart>({
      start(streamController) {
        const emit = (part: LanguageModelV3StreamPart) => {
          if (closed) return
          try {
            streamController.enqueue(part)
          } catch {
            closed = true
          }
        }

        let partSeq = 0
        let activeTextId: string | undefined
        let activeReasoningId: string | undefined
        let streamedText = ""
        let streamedThought = ""
        let planSeq = 0
        const tools = new Map<string, TrackedTool>()

        const closeText = () => {
          if (!activeTextId) return
          emit({ type: "text-end", id: activeTextId })
          activeTextId = undefined
        }

        const closeReasoning = () => {
          if (!activeReasoningId) return
          emit({ type: "reasoning-end", id: activeReasoningId })
          activeReasoningId = undefined
        }

        const closeContentBlocks = () => {
          closeReasoning()
          closeText()
        }

        const emitText = (delta: string) => {
          if (!delta) return
          closeReasoning()
          if (!activeTextId) {
            activeTextId = `text-${++partSeq}`
            emit({ type: "text-start", id: activeTextId })
          }
          streamedText += delta
          emit({ type: "text-delta", id: activeTextId, delta })
        }

        const emitReasoning = (delta: string) => {
          if (!delta) return
          closeText()
          if (!activeReasoningId) {
            activeReasoningId = `reasoning-${++partSeq}`
            emit({ type: "reasoning-start", id: activeReasoningId })
          }
          streamedThought += delta
          emit({ type: "reasoning-delta", id: activeReasoningId, delta })
        }

        const emitToolCallIfNeeded = (tracked: TrackedTool) => {
          if (!tracked.started) {
            closeContentBlocks()
            tracked.started = true
            emit({
              type: "tool-input-start",
              id: tracked.id,
              toolName: tracked.toolName,
              title: tracked.title,
              providerExecuted: true,
              dynamic: true,
            })
          }
          if (!tracked.called) {
            tracked.called = true
            emit({ type: "tool-input-end", id: tracked.id })
            emit({
              type: "tool-call",
              toolCallId: tracked.id,
              toolName: tracked.toolName,
              input: tracked.inputJson,
              providerExecuted: true,
              dynamic: true,
            })
          }
        }

        const emitToolResult = (tracked: TrackedTool, status: string) => {
          if (tracked.finished) return
          emitToolCallIfNeeded(tracked)
          tracked.finished = true
          emit({
            type: "tool-result",
            toolCallId: tracked.id,
            toolName: tracked.toolName,
            result: formatToolResult(tracked, status),
            ...(ERROR_TOOL_STATUSES.has(status) ? { isError: true } : {}),
            dynamic: true,
          })
        }

        finishStream = (stopReason = "end_turn", error?: string) => {
          if (closed) return
          options.abortSignal?.removeEventListener("abort", onAbort)
          unsub?.()
          unsub = undefined
          for (const tracked of tools.values()) {
            if (!tracked.finished) emitToolResult(tracked, error ? "failed" : "completed")
          }
          if (error && !streamedText.trim()) {
            emitText(`[Subagent error: ${error}]`)
          }
          closeContentBlocks()
          emit({
            type: "finish",
            finishReason: mapFinishReason(stopReason),
            usage: estimateUsage(channel.promptText, streamedText, streamedThought),
          })
          closed = true
          try {
            streamController.close()
          } catch {
            // already closed
          }
        }

        emit({ type: "stream-start", warnings: [] })
        emit({ type: "response-metadata", id: completionId, timestamp, modelId })

        if (options.abortSignal?.aborted) {
          finishStream("cancelled")
          return
        }
        options.abortSignal?.addEventListener("abort", onAbort, { once: true })

        unsub = channel.subscribe((item: MirrorTurnItem) => {
          if (closed) return
          if (item.type === "done") {
            finishStream(item.stopReason, item.error)
            return
          }
          if (item.type === "text" && item.text) {
            emitText(item.text)
          } else if (item.type === "thought" && item.text) {
            emitReasoning(item.text)
          } else if (item.type === "plan") {
            if (item.removed) return
            const rendered = renderPlanToolCall(item)
            if (!rendered) return
            closeContentBlocks()
            const planCallId = `acp-plan-${item.planId}-${++planSeq}`
            emit({
              type: "tool-call",
              toolCallId: planCallId,
              toolName: rendered.toolName,
              input: rendered.inputJson,
              providerExecuted: true,
              dynamic: true,
            })
            emit({
              type: "tool-result",
              toolCallId: planCallId,
              toolName: rendered.toolName,
              result: rendered.result,
              dynamic: true,
            })
          } else if (item.type === "tool") {
            const tracked = updateTrackedTool(tools, item)
            const status = item.status.toLowerCase()
            const isTerminal = TERMINAL_TOOL_STATUSES.has(status)
            const hasMetadata =
              tracked.rawInput !== undefined ||
              (tracked.locations !== undefined && tracked.locations.length > 0) ||
              (tracked.kind !== undefined && Boolean(tracked.title && tracked.title !== tracked.id))
            if (!tracked.called && (hasMetadata || isTerminal)) {
              emitToolCallIfNeeded(tracked)
            }
            if (isTerminal) {
              emitToolResult(tracked, status)
            }
          }
        })
      },
      cancel() {
        closed = true
        options.abortSignal?.removeEventListener("abort", onAbort)
        unsub?.()
        unsub = undefined
      },
    })

    return { stream }
  }
}

function renderPlanToolCall(
  event: Extract<PromptEvent, { type: "plan" }>,
): { toolName: string; inputJson: string; result: string } | undefined {
  if (Array.isArray(event.entries)) {
    const todos = event.entries.map((entry: PlanEntry, index: number) => ({
      id: `${event.planId}-${index + 1}`,
      content: entry.content,
      status: entry.status,
      priority: entry.priority,
    }))
    const lines = event.entries.map((entry: PlanEntry) => {
      const box = entry.status === "completed" ? "[x]" : entry.status === "in_progress" ? "[~]" : "[ ]"
      return `${box} ${entry.content}`
    })
    return {
      toolName: "todowrite",
      inputJson: safeJsonStringify({ todos }),
      result: lines.length > 0 ? lines.join("\n") : "Plan cleared.",
    }
  }
  if (typeof event.markdown === "string" && event.markdown.trim()) {
    const markdown = event.markdown.trim()
    return {
      toolName: "plan",
      inputJson: safeJsonStringify({ planId: event.planId }),
      result: markdown.length > MAX_TOOL_OUTPUT_CHARS ? `${markdown.slice(0, MAX_TOOL_OUTPUT_CHARS)}\n…` : markdown,
    }
  }
  return undefined
}

function updateTrackedTool(
  tools: Map<string, TrackedTool>,
  event: Extract<PromptEvent, { type: "tool" }>,
): TrackedTool {
  let tracked = tools.get(event.id)
  if (!tracked) {
    tracked = {
      id: event.id,
      toolName: "acp_tool",
      title: event.title || event.kind || event.id,
      ...(event.kind ? { kind: event.kind } : {}),
      inputJson: "{}",
      started: false,
      called: false,
      finished: false,
    }
    tools.set(event.id, tracked)
  }

  if (event.title && event.title !== event.id) tracked.title = event.title
  if (event.kind) tracked.kind = event.kind
  if (event.rawInput !== undefined) tracked.rawInput = event.rawInput
  if (event.rawOutput !== undefined) tracked.rawOutput = event.rawOutput
  if (event.content !== undefined) tracked.content = event.content
  if (event.locations !== undefined) tracked.locations = event.locations

  if (!tracked.started) {
    const mapped = mapToolForTui(tracked)
    tracked.toolName = mapped.toolName
    tracked.title = mapped.title
    tracked.inputJson = safeJsonStringify(mapped.input)
  } else if (!tracked.called) {
    const mapped = mapToolForTui(tracked)
    tracked.inputJson = safeJsonStringify(mapped.input)
  }

  return tracked
}

/**
 * Maps standard ACP ToolCall metadata (`kind`, `title`, `locations`, `content`)
 * onto OpenCode's native TUI tool widgets without relying on vendor-specific
 * `rawInput` schemas.
 */
function mapToolForTui(tracked: TrackedTool): MappedToolCall {
  const kind = tracked.kind?.toLowerCase()
  const title = tracked.title?.trim() || ""
  const location = tracked.locations?.[0]
  const path = location?.path ?? extractDiffPath(tracked.content)
  const rawInput = isRecord(tracked.rawInput) ? tracked.rawInput : undefined

  // Project step-tracking tool calls (e.g. agy's `update_steps`) into native `todowrite`.
  const updateSteps = extractUpdateStepsTool(title, rawInput)
  if (updateSteps) {
    return {
      toolName: "todowrite",
      title: "Update checklist",
      input: { todos: updateSteps.todos },
    }
  }

  // Classify native ACP subagent / swarm launches into OpenCode's `subagent` widget.
  const subagent = classifySubagentTool(title, kind, rawInput)
  if (subagent) {
    return subagent
  }

  switch (kind) {
    case "execute":
      return {
        toolName: "shell",
        title: oneLine(title, 80) || "shell",
        input: { command: title || "shell" },
      }
    case "read":
      return {
        toolName: "read",
        title: title || (path ? `Read ${path}` : "Read"),
        input: {
          ...(path ? { path } : {}),
          ...(typeof location?.line === "number" ? { offset: location.line } : {}),
        },
      }
    case "edit":
    case "delete":
    case "move":
      return {
        toolName: "edit",
        title: title || (path ? `Edit ${path}` : "Edit"),
        input: { ...(path ? { path } : {}) },
      }
    case "fetch": {
      const url = extractUrl(title) ?? title
      return {
        toolName: "webfetch",
        title: oneLine(title, 80) || "WebFetch",
        input: { ...(url ? { url } : {}) },
      }
    }
    case "search":
      return {
        toolName: "grep",
        title: oneLine(title, 80) || "Search",
        input: {
          ...(title ? { pattern: oneLine(title, 120) } : {}),
          ...(path ? { path } : {}),
        },
      }
    case "think":
      return {
        toolName: "subagent",
        title: oneLine(title, 80) || "Subagent",
        input: { ...(title ? { description: oneLine(title, 120) } : {}) },
      }
    default: {
      const fallbackName = compactToolName(kind, title)
      return {
        toolName: fallbackName,
        title: oneLine(title || fallbackName, 80),
        input: sanitizeFallbackInput(rawInput, tracked.locations),
      }
    }
  }
}

function extractDiffPath(content: unknown): string | undefined {
  if (!Array.isArray(content)) return undefined
  for (const item of content) {
    if (isRecord(item) && item.type === "diff" && typeof item.path === "string" && item.path.trim()) {
      return item.path.trim()
    }
  }
  return undefined
}

function extractUrl(text: string): string | undefined {
  const match = text.match(/https?:\/\/\S+/)
  return match?.[0]
}

function compactToolName(kind: string | undefined, title: string): string {
  const cleanTitle = oneLine(title, 48)
  if (cleanTitle && !cleanTitle.includes("/") && cleanTitle.length <= 32) return cleanTitle
  if (kind && kind !== "other") return kind
  if (cleanTitle) return cleanTitle.slice(0, 32)
  return "acp_tool"
}

function sanitizeFallbackInput(
  rawInput: Record<string, unknown> | undefined,
  locations: Array<{ path: string; line?: number | null }> | undefined,
): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  if (rawInput) {
    let count = 0
    for (const [key, value] of Object.entries(rawInput)) {
      if (value === undefined || value === null) continue
      if (key === "kind" || key === "title") continue
      if (++count > 6) break
      if (typeof value === "string") {
        out[key] = oneLine(value, 100)
      } else if (typeof value === "number" || typeof value === "boolean") {
        out[key] = value
      } else if (Array.isArray(value)) {
        out[key] = `[${value.length} items]`
      } else {
        out[key] = oneLine(safeJsonStringify(value), 100)
      }
    }
  }
  if (locations?.length && out.path === undefined && out.locations === undefined) {
    out.locations = locations.slice(0, 3).map((loc) =>
      typeof loc.line === "number" ? `${loc.path}:${loc.line}` : loc.path,
    )
  }
  return out
}

function formatToolResult(tracked: TrackedTool, status: string, runtime?: AgentRuntime): NonNullable<JSONValue> {
  const rawInput = isRecord(tracked.rawInput) ? tracked.rawInput : undefined
  const updateSteps = extractUpdateStepsTool(tracked.title, rawInput)
  if (updateSteps && status === "completed") {
    return updateSteps.summary
  }
  if (tracked.content !== undefined && tracked.content !== null) {
    const extracted = extractToolContentText(tracked.content, runtime)
    if (extracted) return truncateString(extracted)
    const normalized = toJsonValue(tracked.content)
    if (normalized !== null) return truncateJsonValue(normalized)
  }
  if (tracked.rawOutput !== undefined && tracked.rawOutput !== null) {
    const cleanText = extractOutputText(tracked.rawOutput)
    if (cleanText !== undefined) return truncateString(cleanText)
    const normalized = toJsonValue(tracked.rawOutput)
    if (normalized !== null) return truncateJsonValue(normalized)
  }
  return status === "completed" ? "" : `${tracked.title}: ${status}`
}

function extractOutputText(rawOutput: unknown): string | undefined {
  if (typeof rawOutput === "string") return rawOutput
  if (!isRecord(rawOutput)) return undefined
  return firstString(rawOutput, ["output", "stdout", "content", "text", "result", "message"])
}

function extractToolContentText(content: unknown, runtime?: AgentRuntime): string {
  if (typeof content === "string") return content
  if (Array.isArray(content)) {
    return content.map((item) => extractToolContentText(item, runtime)).filter(Boolean).join("\n")
  }
  if (!isRecord(content)) return ""
  if (content.type === "content" && content.content !== undefined) {
    return extractToolContentText(content.content, runtime)
  }
  if (content.type === "diff" && typeof content.path === "string") {
    return formatDiffPreview(content.path, content.oldText, content.newText)
  }
  if (content.type === "terminal" && typeof content.terminalId === "string") {
    const snapshot = runtime?.peekTerminalOutput?.(content.terminalId)
    if (snapshot) {
      const output = snapshot.output.trimEnd()
      const exitSuffix =
        snapshot.exitStatus && typeof snapshot.exitStatus.exitCode === "number"
          ? `\n[exit code ${snapshot.exitStatus.exitCode}]`
          : snapshot.exitStatus?.signal
            ? `\n[signal ${snapshot.exitStatus.signal}]`
            : ""
      if (output || exitSuffix) return `${output}${exitSuffix}`.trim()
    }
    return `[terminal ${content.terminalId}]`
  }
  if (typeof content.text === "string") return content.text
  return ""
}

function formatDiffPreview(path: string, oldText: unknown, newText: unknown): string {
  const before = typeof oldText === "string" ? oldText : undefined
  const after = typeof newText === "string" ? newText : undefined
  if (before === undefined && after === undefined) return `Edited ${path}`
  if (before === undefined && after !== undefined) {
    const lines = after.split("\n")
    const preview = lines.slice(0, 30).map((line) => `+ ${line}`).join("\n")
    const more = lines.length > 30 ? `\n… (${lines.length - 30} more line(s))` : ""
    return `Created ${path}\n${preview}${more}`
  }
  if (before !== undefined && after !== undefined) {
    const oldLines = before.split("\n")
    const newLines = after.split("\n")
    let start = 0
    while (start < oldLines.length && start < newLines.length && oldLines[start] === newLines[start]) {
      start++
    }
    let oldEnd = oldLines.length - 1
    let newEnd = newLines.length - 1
    while (oldEnd >= start && newEnd >= start && oldLines[oldEnd] === newLines[newEnd]) {
      oldEnd--
      newEnd--
    }
    const removed = oldLines.slice(start, oldEnd + 1)
    const added = newLines.slice(start, newEnd + 1)
    if (removed.length === 0 && added.length === 0) return `Edited ${path} (no changes)`
    const diffLines: string[] = [`--- ${path}`, `+++ ${path}`, `@@ line ${start + 1} @@`]
    for (const line of removed.slice(0, 20)) diffLines.push(`- ${line}`)
    if (removed.length > 20) diffLines.push(`- … (${removed.length - 20} more removed)`)
    for (const line of added.slice(0, 20)) diffLines.push(`+ ${line}`)
    if (added.length > 20) diffLines.push(`+ … (${added.length - 20} more added)`)
    return diffLines.join("\n")
  }
  return `Edited ${path}`
}

function extractUpdateStepsTool(
  title: string,
  rawInput: Record<string, unknown> | undefined,
): { todos: Array<{ id: string; content: string; status: string }>; summary: string } | undefined {
  if (!rawInput || !Array.isArray(rawInput.steps)) return undefined
  const lowerTitle = title.toLowerCase()
  const looksLikeSteps =
    lowerTitle.includes("update_steps") ||
    lowerTitle.includes("update steps") ||
    rawInput.steps.every(
      (item) =>
        isRecord(item) &&
        typeof item.title === "string" &&
        typeof item.status === "string",
    )
  if (!looksLikeSteps) return undefined

  const todos: Array<{ id: string; content: string; status: string }> = []
  const lines: string[] = []
  for (let i = 0; i < rawInput.steps.length; i++) {
    const item = rawInput.steps[i]
    if (!isRecord(item) || typeof item.title !== "string") continue
    const status = typeof item.status === "string" ? item.status : "pending"
    todos.push({ id: `step-${i + 1}`, content: item.title, status })
    const box =
      status === "done" || status === "completed"
        ? "[x]"
        : status === "in_progress"
          ? "[~]"
          : status === "failed"
            ? "[!]"
            : status === "skipped"
              ? "[-]"
              : "[ ]"
    lines.push(`${box} ${item.title}`)
  }
  if (todos.length === 0) return undefined
  return { todos, summary: lines.join("\n") }
}

function classifySubagentTool(
  title: string,
  kind: string | undefined,
  rawInput: Record<string, unknown> | undefined,
): MappedToolCall | undefined {
  if (kind && kind !== "other" && kind !== "think") return undefined
  const lower = title.toLowerCase()

  // 1. Batched or single `invoke_subagent` (agy / generic ACP subagent tools).
  if (rawInput) {
    if (Array.isArray(rawInput.Subagents) && rawInput.Subagents.length > 0) {
      const roles = rawInput.Subagents
        .map((item) => (isRecord(item) && typeof item.Role === "string" ? item.Role.trim() : ""))
        .filter(Boolean)
      const label = roles.length > 0 ? roles.join(", ") : "Subagent batch"
      return {
        toolName: "subagent",
        title: oneLine(`Subagent: ${label}`, 80),
        input: {
          description: oneLine(label, 120),
          count: rawInput.Subagents.length,
        },
      }
    }
    if (typeof rawInput.Role === "string" && typeof rawInput.Prompt === "string") {
      const role = rawInput.Role.trim() || "Subagent"
      const model = typeof rawInput.Model === "string" && rawInput.Model.trim() ? rawInput.Model.trim() : undefined
      return {
        toolName: "subagent",
        title: oneLine(`Subagent: ${role}`, 80),
        input: {
          description: oneLine(role, 120),
          prompt: oneLine(rawInput.Prompt, 200),
          ...(model ? { model } : {}),
        },
      }
    }
    // 2. Native `swarm` worker spawn (`action: "add"`).
    if (
      typeof rawInput.action === "string" &&
      rawInput.action.trim().toLowerCase() === "add" &&
      (lower.includes("swarm") || typeof rawInput.brief === "string" || typeof rawInput.name === "string")
    ) {
      const workerName = typeof rawInput.name === "string" && rawInput.name.trim() ? `@${rawInput.name.trim().replace(/^@/, "")}` : "Swarm worker"
      const model = typeof rawInput.model === "string" && rawInput.model.trim() ? rawInput.model.trim() : undefined
      const brief = typeof rawInput.brief === "string" ? oneLine(rawInput.brief, 200) : undefined
      return {
        toolName: "subagent",
        title: oneLine(`Swarm: ${workerName}`, 80),
        input: {
          description: oneLine(workerName, 120),
          ...(brief ? { prompt: brief } : {}),
          ...(model ? { model } : {}),
        },
      }
    }
    // 3. Claude / Codex / OpenCode ACP `Agent` or `Task` subagent calls.
    if (
      (lower === "agent" || lower === "task" || lower.includes("invoke_subagent") || lower.includes("subagent")) &&
      (typeof rawInput.description === "string" || typeof rawInput.prompt === "string")
    ) {
      const desc = firstString(rawInput, ["description", "subagent_type", "role"]) ?? title
      const prompt = typeof rawInput.prompt === "string" ? oneLine(rawInput.prompt, 200) : undefined
      return {
        toolName: "subagent",
        title: oneLine(`Subagent: ${desc}`, 80),
        input: {
          description: oneLine(desc, 120),
          ...(prompt ? { prompt } : {}),
        },
      }
    }
  }

  if (lower.includes("invoke_subagent")) {
    return {
      toolName: "subagent",
      title: oneLine(title, 80) || "Subagent",
      input: sanitizeFallbackInput(rawInput, undefined),
    }
  }
  return undefined
}

function toJsonValue(value: unknown, depth = 0): JSONValue {
  if (value === null || value === undefined) return null
  if (typeof value === "string") return truncateString(value)
  if (typeof value === "number") return Number.isFinite(value) ? value : String(value)
  if (typeof value === "boolean") return value
  if (depth >= 6) return truncateString(String(value))
  if (Array.isArray(value)) {
    return value.slice(0, 100).map((item) => toJsonValue(item, depth + 1))
  }
  if (typeof value === "object") {
    const out: { [key: string]: JSONValue } = {}
    let count = 0
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      if (v === undefined) continue
      if (++count > 100) break
      out[k] = toJsonValue(v, depth + 1)
    }
    return out
  }
  return truncateString(String(value))
}

function truncateJsonValue(value: NonNullable<JSONValue>): NonNullable<JSONValue> {
  if (typeof value === "string") return truncateString(value)
  try {
    const text = JSON.stringify(value)
    if (text.length <= MAX_TOOL_OUTPUT_CHARS) return value
    return truncateString(text)
  } catch {
    return truncateString(String(value))
  }
}

function truncateString(text: string): string {
  if (text.length <= MAX_TOOL_OUTPUT_CHARS) return text
  return `${text.slice(0, MAX_TOOL_OUTPUT_CHARS)}\n… [truncated ${text.length - MAX_TOOL_OUTPUT_CHARS} chars]`
}

const KNOWN_STOP_REASONS = new Set([
  "end_turn",
  "stop",
  "max_tokens",
  "length",
  "refusal",
  "content_filter",
  "cancelled",
  "canceled",
  "max_turn_requests",
])

/**
 * OpenCode treats `unified: "other"` as `"unknown"` and automatically retries
 * the entire turn (`The provider response ended with an unknown finish reason`).
 * Mirror OpenCode's built-in Claude Agent adapter by mapping only length and
 * content-filter specially and defaulting all other stop reasons to `"stop"`.
 */
function mapFinishReason(stopReason: unknown): LanguageModelV3FinishReason {
  const raw = typeof stopReason === "string" ? stopReason.trim() : ""
  switch (raw) {
    case "max_tokens":
    case "length":
      return { unified: "length", raw }
    case "refusal":
    case "content_filter":
      return { unified: "content-filter", raw }
    default: {
      if (raw && !KNOWN_STOP_REASONS.has(raw)) {
        console.warn(`[opencode-pure-acp/provider] unknown ACP stopReason "${raw}"; mapping to "stop"`)
      }
      return { unified: "stop", raw: raw || "stop" }
    }
  }
}

async function extractAttachments(messages: LanguageModelV3Message[]): Promise<{
  images: PromptImage[]
  audio: PromptAudio[]
  documents: PromptDocument[]
}> {
  const images: PromptImage[] = []
  const audio: PromptAudio[] = []
  const documents: PromptDocument[] = []
  for (const message of messages) {
    if (message.role !== "user" || !Array.isArray(message.content)) continue
    for (const part of message.content) {
      if (part.type !== "file") continue
      const mime = typeof part.mediaType === "string" ? part.mediaType : "application/octet-stream"
      if (mime.startsWith("image/")) {
        const encoded = await encodeFileDataToBase64(part.data)
        if (encoded) images.push({ data: encoded, mimeType: mime })
        continue
      }
      if (mime.startsWith("audio/")) {
        const encoded = await encodeFileDataToBase64(part.data)
        if (encoded) audio.push({ data: encoded, mimeType: mime })
        continue
      }
      const name = typeof part.filename === "string" && part.filename.trim() ? part.filename.trim() : mime
      const doc = await extractDocumentAttachment(part.data, name, mime)
      if (doc) documents.push(doc)
    }
  }
  return { images, audio, documents }
}

async function extractDocumentAttachment(
  data: unknown,
  name: string,
  mimeType: string,
): Promise<PromptDocument | undefined> {
  const isTextLike =
    mimeType.startsWith("text/") ||
    mimeType === "application/json" ||
    mimeType === "application/xml" ||
    mimeType === "application/javascript" ||
    mimeType === "application/yaml"
  if (data instanceof URL) {
    if (data.protocol === "file:") {
      const filePath = fileURLToPath(data)
      if (isTextLike) {
        const text = await fs.readFile(filePath, "utf8").catch(() => undefined)
        if (text !== undefined && text.length <= 512_000 && !text.includes("\u0000")) {
          return { name, mimeType, text, uri: data.href }
        }
      }
      return { name, mimeType, uri: data.href }
    }
    return { name, mimeType, uri: data.href }
  }
  if (data instanceof Uint8Array) {
    if (isTextLike && data.byteLength <= 512_000) {
      const text = Buffer.from(data).toString("utf8")
      if (!text.includes("\u0000")) return { name, mimeType, text }
    }
    return { name, mimeType }
  }
  if (typeof data === "string") {
    const trimmed = data.trim()
    if (!trimmed) return undefined
    if (trimmed.startsWith("file://") || trimmed.startsWith("http://") || trimmed.startsWith("https://")) {
      if (trimmed.startsWith("file://") && isTextLike) {
        const text = await fs.readFile(fileURLToPath(trimmed), "utf8").catch(() => undefined)
        if (text !== undefined && text.length <= 512_000 && !text.includes("\u0000")) {
          return { name, mimeType, text, uri: trimmed }
        }
      }
      return { name, mimeType, uri: trimmed }
    }
    if (isTextLike) {
      const dataUrl = trimmed.match(/^data:[^;]+;base64,(.+)$/s)
      const text = dataUrl ? Buffer.from(dataUrl[1]!, "base64").toString("utf8") : trimmed
      if (text.length <= 512_000 && !text.includes("\u0000")) {
        return { name, mimeType, text }
      }
    }
    return { name, mimeType }
  }
  return undefined
}

async function encodeFileDataToBase64(data: unknown): Promise<string | undefined> {
  if (data instanceof Uint8Array) {
    return Buffer.from(data).toString("base64")
  }
  if (typeof data === "string") {
    const trimmed = data.trim()
    if (!trimmed) return undefined
    const dataUrl = trimmed.match(/^data:[^;]+;base64,(.+)$/s)
    if (dataUrl) return dataUrl[1]
    if (trimmed.startsWith("file://")) {
      try {
        const bytes = await fs.readFile(fileURLToPath(trimmed))
        return bytes.toString("base64")
      } catch {
        return undefined
      }
    }
    return trimmed
  }
  if (data instanceof URL) {
    if (data.protocol === "file:") {
      try {
        const bytes = await fs.readFile(fileURLToPath(data))
        return bytes.toString("base64")
      } catch {
        return undefined
      }
    }
    if (data.protocol === "data:") {
      const match = data.href.match(/^data:[^;]+;base64,(.+)$/s)
      return match?.[1]
    }
  }
  return undefined
}

function conversationPrefix(messages: LanguageModelV3Prompt): string {
  const firstUser = messages.find((message) => message.role === "user")
  if (firstUser) return `user:${messageText(firstUser).slice(0, 500)}`
  const first = messages[0]
  return first ? `${first.role}:${messageText(first).slice(0, 500)}` : ""
}

function stripLeadingAssistant(messages: LanguageModelV3Prompt): LanguageModelV3Message[] {
  let index = 0
  while (index < messages.length && messages[index]?.role === "assistant") index++
  return index < messages.length ? messages.slice(index) : [...messages]
}

/**
 * Formats OpenCode prompt messages into a single ACP prompt string.
 * When `maxChars > 0` and the replayed conversation exceeds the budget, keeps
 * the latest message(s) intact and trims the oldest middle turns so the user's
 * current request is never cut off by an ACP server's input limit.
 */
export function composePrompt(messages: LanguageModelV3Message[], maxChars = 0): string {
  const rendered = messages
    .map((message) => {
      const text = messageText(message).trim()
      return text ? { role: message.role, block: `${message.role.toUpperCase()}:\n${text}` } : undefined
    })
    .filter((entry): entry is { role: LanguageModelV3Message["role"]; block: string } => Boolean(entry))

  if (rendered.length === 0) return ""
  const full = rendered.map((entry) => entry.block).join("\n\n")
  if (!maxChars || maxChars <= 0 || full.length <= maxChars) return full

  const head: string[] = []
  let startIndex = 0
  if (rendered[0]?.role === "system" && rendered.length > 1) {
    const sysBudget = Math.min(rendered[0].block.length, Math.max(2_000, Math.floor(maxChars * 0.25)))
    const sysBlock =
      rendered[0].block.length > sysBudget
        ? `${rendered[0].block.slice(0, sysBudget)}\n… [system prompt truncated for replay]`
        : rendered[0].block
    head.push(sysBlock)
    startIndex = 1
  }

  const remaining = rendered.slice(startIndex)
  if (remaining.length === 0) return head.join("\n\n")

  // Always preserve the newest turn verbatim; fill remaining budget backwards from newest to oldest.
  const latest = remaining[remaining.length - 1]!.block
  const headChars = head.reduce((sum, item) => sum + item.length + 2, 0)
  const markerReserve = 80
  let budget = Math.max(0, maxChars - headChars - latest.length - markerReserve)

  const tail: string[] = [latest]
  let keptMiddle = 0
  for (let i = remaining.length - 2; i >= 0; i--) {
    const candidate = remaining[i]!.block
    if (candidate.length + 2 <= budget) {
      tail.unshift(candidate)
      budget -= candidate.length + 2
      keptMiddle++
    } else {
      break
    }
  }

  const omitted = remaining.length - 1 - keptMiddle
  const parts = [...head]
  if (omitted > 0) {
    parts.push(`[... ${omitted} earlier message(s) omitted to fit ACP replay limit ...]`)
  }
  parts.push(...tail)
  return parts.join("\n\n")
}

function messageText(message: LanguageModelV3Message): string {
  if (message.role === "system") return message.content
  if (!Array.isArray(message.content)) return ""
  return message.content
    .map((part) => {
      if (part.type === "text") return part.text
      if (part.type === "file") {
        if (part.mediaType?.startsWith("image/")) {
          return `[attached image: ${part.filename ?? part.mediaType}]`
        }
        return `[file: ${part.filename ?? part.mediaType}]`
      }
      if (part.type === "tool-result") {
        const output = part.output
        let text = ""
        if (output.type === "text" || output.type === "error-text") text = output.value
        else if (output.type === "json" || output.type === "error-json") text = JSON.stringify(output.value)
        else if (output.type === "content") {
          text = output.value
            .map((item) => (item.type === "text" ? item.text : `[${item.type}]`))
            .filter(Boolean)
            .join("\n")
        }
        return text.length > 500 ? `${text.slice(0, 500)}… [truncated]` : text
      }
      return ""
    })
    .filter(Boolean)
    .join("\n")
}

interface ParsedModel {
  agent: string
  model?: string
}

/**
 * OpenCode model ids use `<agent>::<acp model value>`, for example
 * `opencode::anthropic/claude-opus-5`. The nested `::` keeps slash-containing
 * ACP model ids intact while still fitting OpenCode's `provider/model` form.
 */
function parseRequestedModel(value: string): ParsedModel {
  let model = value.trim()
  if (model.startsWith("acp/")) model = model.slice(4)
  const separator = model.indexOf("::")
  if (separator === -1) return { agent: model }
  const agent = model.slice(0, separator).trim()
  const acpModel = model.slice(separator + 2).trim()
  return acpModel ? { agent, model: acpModel } : { agent }
}

function getHeader(headers: Record<string, string | undefined> | undefined, name: string): string | undefined {
  if (!headers) return undefined
  const direct = headers[name]
  if (typeof direct === "string" && direct.trim()) return direct.trim()
  const lower = name.toLowerCase()
  for (const [key, value] of Object.entries(headers)) {
    if (key.toLowerCase() === lower && typeof value === "string" && value.trim()) {
      return value.trim()
    }
  }
  return undefined
}

function estimateUsage(prompt: string, completion: string, thought?: string): LanguageModelV3Usage {
  const promptTokens = Math.max(1, Math.ceil(prompt.length / 4))
  const textTokens = completion.length > 0 ? Math.max(1, Math.ceil(completion.length / 4)) : 0
  const reasoningTokens = thought && thought.length > 0 ? Math.max(1, Math.ceil(thought.length / 4)) : 0
  const completionTokens = Math.max(1, textTokens + reasoningTokens)
  return {
    inputTokens: {
      total: promptTokens,
      noCache: promptTokens,
      cacheRead: 0,
      cacheWrite: 0,
    },
    outputTokens: {
      total: completionTokens,
      text: textTokens,
      reasoning: reasoningTokens,
    },
  }
}

function firstString(record: Record<string, unknown> | undefined, keys: string[]): string | undefined {
  if (!record) return undefined
  for (const key of keys) {
    const value = record[key]
    if (typeof value === "string" && value.trim()) return value.trim()
  }
  return undefined
}

function oneLine(text: string, maxLen: number): string {
  const collapsed = text.replace(/\s+/g, " ").trim()
  return collapsed.length > maxLen ? `${collapsed.slice(0, maxLen - 1)}…` : collapsed
}

function safeJsonStringify(value: unknown): string {
  try {
    return JSON.stringify(value)
  } catch {
    return "{}"
  }
}

function isDisposedError(error: unknown): boolean {
  const msg = errorMessage(error)
  return msg.includes("has been disposed") || msg.includes("was disposed while") || msg.includes("ACP connection disposed")
}

function isConnectionError(error: unknown): boolean {
  const msg = errorMessage(error)
  return (
    msg.includes("ACP agent exited") ||
    msg.includes("ACP connection is closed") ||
    msg.includes("ACP agent is not running") ||
    msg.includes("ACP agent stdout closed") ||
    msg.includes("EPIPE")
  )
}

function errorLabel(error: unknown): string {
  if (error instanceof AcpTimeoutError) return "timeout"
  if (error instanceof AcpAbortError || isDisposedError(error) || isConnectionError(error)) return "disconnected"
  if (error instanceof AcpRpcError) return "rpc-error"
  return "error"
}

function makeCompletionId(): string {
  return `acp-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 9)}`
}

function stripChildEventMetadata(event: PromptEvent, childTitle: string | undefined): PromptEvent {
  if (event.type === "tool") {
    let title = event.title
    if (childTitle && title.startsWith(`${childTitle}: `)) {
      title = title.slice(childTitle.length + 2)
    }
    const { childSession: _ignored, ...rest } = event
    return { ...rest, title }
  }
  if (event.type === "text" || event.type === "thought" || event.type === "plan") {
    const { childSession: _ignored, ...rest } = event
    return rest
  }
  return event
}

function isAsyncSubagentLaunch(title: string, rawInput: Record<string, unknown> | undefined): boolean {
  const lower = title.toLowerCase()
  if (lower.includes("invoke_subagent")) return true
  if (rawInput) {
    if (Array.isArray(rawInput.Subagents) && rawInput.Subagents.length > 0) return true
    if (typeof rawInput.Role === "string" && typeof rawInput.Prompt === "string") return true
    if (
      typeof rawInput.action === "string" &&
      rawInput.action.trim().toLowerCase() === "add" &&
      (lower.includes("swarm") || typeof rawInput.brief === "string" || typeof rawInput.name === "string")
    ) {
      return true
    }
  }
  return false
}

function extractSessionRefFromContent(content: unknown): string | undefined {
  if (!Array.isArray(content)) return undefined
  for (const item of content) {
    if (isRecord(item) && item.type === "session" && typeof item.sessionId === "string" && item.sessionId.trim()) {
      return item.sessionId.trim()
    }
  }
  return undefined
}

function formatToolResultAsText(tracked: TrackedTool, status: string, runtime?: AgentRuntime): string {
  const formatted = formatToolResult(tracked, status, runtime)
  if (typeof formatted === "string") return formatted
  return safeJsonStringify(formatted)
}

function isRecord(value: unknown): value is Record<string, any> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}
