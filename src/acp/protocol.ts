import type {
  AvailableCommand,
  ContentBlock,
  CreateElicitationRequest,
  CreateElicitationResponse,
  ElicitationContentValue,
  ElicitationPropertySchema,
  ElicitationSchema,
  InitializeResponse,
  PlanEntry,
  PlanUpdateContent,
  RequestPermissionRequest,
  SessionConfigOption,
  SessionConfigSelectOption,
  SessionUpdate,
  SetSessionConfigOptionResponse,
  SystemPrompt,
  ToolCallContent,
  ToolCallLocation,
  ToolCallStatus,
  ToolKind,
} from "@agentclientprotocol/sdk/unstable"

export type {
  AvailableCommand,
  ContentBlock,
  ElicitationContentValue,
  ElicitationPropertySchema,
  ElicitationSchema,
  PlanEntry,
  PlanUpdateContent,
  SessionConfigOption,
  SessionConfigSelectOption,
  SessionUpdate,
  SystemPrompt,
  ToolCallContent,
  ToolCallLocation,
  ToolCallStatus,
  ToolKind,
}

export type InitializeResult = InitializeResponse
export type SessionConfigResult = SetSessionConfigOptionResponse
export type PermissionRequest = RequestPermissionRequest
export type ElicitationRequest = CreateElicitationRequest
export type ElicitationResponse = CreateElicitationResponse

export interface AcpRpcErrorShape {
  code: number
  message: string
  data?: unknown
}

export class AcpRpcError extends Error {
  readonly code: number
  readonly data?: unknown

  constructor(error: AcpRpcErrorShape) {
    super(error.message)
    this.name = "AcpRpcError"
    this.code = error.code
    this.data = error.data
  }
}

export class AcpAbortError extends Error {
  constructor(message = "ACP request cancelled") {
    super(message)
    this.name = "AbortError"
  }
}

export class AcpTimeoutError extends Error {
  constructor(message = "ACP request timed out") {
    super(message)
    this.name = "TimeoutError"
  }
}

export interface PromptResult {
  stopReason: string
  text: string
  thought?: string
  toolCalls: Array<{ id: string; title: string; status: string; kind?: string }>
  usage?: { used?: number; size?: number; cost?: { amount: number; currency: string } }
  cancelled: boolean
}

export interface ModelOption {
  value: string
  name: string
  description?: string
}

export type PermissionOutcome = "allow" | "deny" | "cancelled" | { optionId: string }

/**
 * ACP exposes models as a session config option. OpenCode uses `id: "model"`,
 * but other agents may use a different id with `category: "model"`.
 */
export function modelConfigOption(options: SessionConfigOption[] | undefined): SessionConfigOption | undefined {
  if (!Array.isArray(options)) return undefined
  return (
    options.find((option) => option.category === "model" && option.type === "select") ??
    options.find((option) => option.id === "model" && option.type === "select")
  )
}

/**
 * ACP exposes interaction/runtime mode as a session config option with
 * `category: "mode"` (or `id: "mode"`).
 */
export function modeConfigOption(options: SessionConfigOption[] | undefined): SessionConfigOption | undefined {
  if (!Array.isArray(options)) return undefined
  return (
    options.find((option) => option.category === "mode" && option.type === "select") ??
    options.find((option) => option.id === "mode" && option.type === "select")
  )
}

const THOUGHT_LEVEL_IDS = new Set(["thought_level", "effort", "thinking", "reasoning_effort"])

/**
 * ACP exposes thinking / reasoning effort as a session config option with
 * `category: "thought_level"` (for example `id: "thought_level"` on agy or
 * `id: "effort"` on OpenCode).
 */
export function thoughtLevelConfigOption(options: SessionConfigOption[] | undefined): SessionConfigOption | undefined {
  if (!Array.isArray(options)) return undefined
  return (
    options.find((option) => option.category === "thought_level" && option.type === "select") ??
    options.find((option) => THOUGHT_LEVEL_IDS.has(option.id) && option.type === "select")
  )
}

export function flattenConfigOptions(option: SessionConfigOption | undefined): ModelOption[] {
  if (!option || option.type !== "select" || !Array.isArray(option.options)) return []
  const result: ModelOption[] = []
  for (const entry of option.options) {
    if ("group" in entry) {
      for (const item of entry.options) {
        result.push({
          value: item.value,
          name: item.name,
          ...(item.description ? { description: item.description } : {}),
        })
      }
    } else {
      result.push({
        value: entry.value,
        name: entry.name,
        ...(entry.description ? { description: entry.description } : {}),
      })
    }
  }
  return result
}

export const flattenModelOptions = flattenConfigOptions
