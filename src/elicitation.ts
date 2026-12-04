import type {
  ElicitationContentValue,
  ElicitationPropertySchema,
  ElicitationRequest,
  ElicitationResponse,
  ElicitationSchema,
  PermissionOutcome,
  PermissionRequest,
} from "./acp/protocol"

export interface OpenCodeQuestionOption {
  label: string
  description: string
}

export interface OpenCodeQuestionPrompt {
  question: string
  header: string
  options: OpenCodeQuestionOption[]
  multiple?: boolean
}

export interface FieldMapping {
  key: string
  schema: ElicitationPropertySchema
  required: boolean
  /** Maps displayed option label -> underlying ACP enum/const value. */
  labelToValue: Map<string, string>
  /** Companion free-text field (e.g. `q1_other`) folded into this choice question. */
  otherKey?: string
  /** Known enum/const option values used to distinguish custom typed answers from selections. */
  knownValues?: Set<string>
}

export interface TranslatedElicitation {
  questions: OpenCodeQuestionPrompt[]
  fields: FieldMapping[]
}

const NUMERIC_QUESTION_ID = /^q(\d+)$/

function isCompanionOtherField(prop: ElicitationPropertySchema | undefined): boolean {
  if (!prop || prop.type !== "string") return false
  if ("enum" in prop && Array.isArray(prop.enum) && prop.enum.length > 0) return false
  if ("oneOf" in prop && Array.isArray(prop.oneOf) && prop.oneOf.length > 0) return false
  const title = "title" in prop && typeof prop.title === "string" ? prop.title.trim().toLowerCase() : ""
  return title === "other" || title === "custom" || title.startsWith("other ")
}

function hasChoiceOptions(prop: ElicitationPropertySchema): boolean {
  if (prop.type === "string") {
    return (Array.isArray(prop.oneOf) && prop.oneOf.length > 0) || (Array.isArray(prop.enum) && prop.enum.length > 0)
  }
  if (prop.type === "array" && "items" in prop && prop.items && typeof prop.items === "object") {
    const items = prop.items as Record<string, unknown>
    return (Array.isArray(items.anyOf) && items.anyOf.length > 0) || (Array.isArray(items.enum) && items.enum.length > 0)
  }
  return false
}

/**
 * Translates an ACP form-mode `elicitation/create` request into OpenCode's
 * native `question` tool prompt format so structured agent questions render
 * with native pickers/inputs — without injecting any MCP server.
 */
export function translateElicitationForm(request: ElicitationRequest): TranslatedElicitation | undefined {
  if (request.mode !== "form" || !("requestedSchema" in request) || !request.requestedSchema) {
    return undefined
  }

  const rawSchema = request.requestedSchema
  if (!rawSchema || typeof rawSchema !== "object") return undefined
  const schema = rawSchema as ElicitationSchema
  const properties = (schema.properties ?? {}) as Record<string, ElicitationPropertySchema>
  const allEntries = Object.entries(properties)
  if (allEntries.length === 0) return undefined

  // Fold companion `*_other` text fields (e.g. agy's `q1` + `q1_other`) into their primary question.
  const foldedOtherKeys = new Set<string>()
  const otherKeyByField = new Map<string, string>()
  for (const [key, prop] of allEntries) {
    if (!hasChoiceOptions(prop)) continue
    const candidateOther = `${key}_other`
    if (isCompanionOtherField(properties[candidateOther])) {
      foldedOtherKeys.add(candidateOther)
      otherKeyByField.set(key, candidateOther)
    }
  }

  let visibleEntries = allEntries.filter(([key]) => !foldedOtherKeys.has(key))
  if (visibleEntries.length === 0) visibleEntries = allEntries

  // Sort numeric question keys (`q1, q2, ..., q10`) numerically instead of lexically (`q1, q10, q2`).
  const allNumericQuestionIds = visibleEntries.every(([key]) => NUMERIC_QUESTION_ID.test(key))
  if (allNumericQuestionIds) {
    visibleEntries = [...visibleEntries].sort(
      ([left], [right]) => Number(left.slice(1)) - Number(right.slice(1)),
    )
  }

  const requiredSet = new Set(Array.isArray(schema.required) ? schema.required : [])
  const questions: OpenCodeQuestionPrompt[] = []
  const fields: FieldMapping[] = []
  const baseMessage = request.message?.trim() || schema.title?.trim() || "Agent requested input"

  for (let index = 0; index < visibleEntries.length; index++) {
    const [key, prop] = visibleEntries[index]!
    const required = requiredSet.has(key)
    const labelToValue = new Map<string, string>()
    const rawTitle = "title" in prop && typeof prop.title === "string" ? prop.title.trim() : ""
    const title = rawTitle || key
    const description = propDescription(prop)

    let header: string
    let questionText: string
    if (allNumericQuestionIds && rawTitle && !description) {
      header = `Question ${index + 1}`
      questionText = rawTitle
    } else {
      header = truncateHeader(title)
      const questionPrefix = visibleEntries.length === 1 ? baseMessage : `${baseMessage} — ${title}`
      questionText =
        description && !questionPrefix.includes(description)
          ? `${questionPrefix}\n${description}`
          : questionPrefix
    }

    const { options, multiple } = buildOptionsForProperty(prop, labelToValue)
    const otherKey = otherKeyByField.get(key)
    const knownValues = otherKey ? new Set(labelToValue.values()) : undefined

    questions.push({
      question: questionText,
      header,
      options,
      ...(multiple ? { multiple: true } : {}),
    })
    fields.push({
      key,
      schema: prop,
      required,
      labelToValue,
      ...(otherKey ? { otherKey, knownValues } : {}),
    })
  }

  return { questions, fields }
}

/**
 * Converts OpenCode `question` answers (array of string arrays, one per prompt)
 * back into a spec-compliant ACP `CreateElicitationResponse`.
 */
export function answersToElicitationResponse(
  translated: TranslatedElicitation,
  answers: ReadonlyArray<ReadonlyArray<string>>,
): ElicitationResponse {
  const content: Record<string, ElicitationContentValue> = {}

  for (let i = 0; i < translated.fields.length; i++) {
    const field = translated.fields[i]!
    const selected = (answers[i] ?? []).map((item) => item.trim()).filter(Boolean)

    if (selected.length === 0) {
      if (field.required) return { action: "decline" }
      continue
    }

    if (field.otherKey && field.knownValues) {
      const mapped = selected.map((item) => field.labelToValue.get(item) ?? item)
      const known = mapped.filter((item) => field.knownValues!.has(item))
      const extra = mapped.filter((item) => !field.knownValues!.has(item))
      if (field.schema.type === "array") {
        if (known.length > 0) content[field.key] = known
        if (extra.length > 0) content[field.otherKey] = extra.join("\n")
        if (known.length === 0 && extra.length === 0 && field.required) return { action: "decline" }
        continue
      }
      if (extra.length > 0) {
        if (known.length > 0) content[field.key] = known[0]!
        content[field.otherKey] = extra.join("\n")
        continue
      }
    }

    const parsed = coerceAnswer(field, selected)
    if (parsed === undefined) {
      if (field.required) return { action: "decline" }
      continue
    }
    content[field.key] = parsed
  }

  return { action: "accept", content }
}

const STANDARD_APPROVAL_KINDS = new Set(["allow_once", "allow_always", "reject_once", "reject_always"])

/**
 * Some ACP agents (e.g. Antigravity `interaction_*` requests) send native user
 * choice prompts over `session/request_permission` instead of `elicitation/create`.
 * Detect those so they prompt the user even when `permission: "allow"` is configured.
 */
export function isUserInputPermissionRequest(request: PermissionRequest): boolean {
  if (!Array.isArray(request.options) || request.options.length === 0) return false
  const toolCallId = request.toolCall?.toolCallId ?? ""
  if (toolCallId.startsWith("interaction_")) return true
  return request.options.every((option) => !STANDARD_APPROVAL_KINDS.has(option.kind))
}

export interface TranslatedPermissionQuestion {
  prompt: OpenCodeQuestionPrompt
  optionByLabel: Map<string, string>
  optionIds: Set<string>
}

export function translatePermissionQuestion(
  request: PermissionRequest,
): TranslatedPermissionQuestion | undefined {
  if (!isUserInputPermissionRequest(request)) return undefined
  const optionIds = new Set<string>()
  const optionByLabel = new Map<string, string>()
  const options: OpenCodeQuestionOption[] = []

  for (const option of request.options) {
    const id = typeof option.optionId === "string" ? option.optionId.trim() : ""
    if (!id || optionIds.has(id)) return undefined
    optionIds.add(id)
    const label = (option.name?.trim() || id).slice(0, 120)
    optionByLabel.set(label, id)
    options.push({ label, description: option.name?.trim() || id })
  }
  if (options.length === 0) return undefined

  const title = request.toolCall?.title?.trim() || "Choose an option."
  return {
    prompt: {
      header: "Question",
      question: title,
      options,
    },
    optionByLabel,
    optionIds,
  }
}

export function answerToPermissionOutcome(
  translated: TranslatedPermissionQuestion,
  answers: ReadonlyArray<ReadonlyArray<string>>,
): PermissionOutcome {
  const chosen = (answers[0] ?? []).map((item) => item.trim()).filter(Boolean)[0]
  if (!chosen) return "cancelled"
  if (translated.optionIds.has(chosen)) return { optionId: chosen }
  const byLabel = translated.optionByLabel.get(chosen)
  if (byLabel) return { optionId: byLabel }
  return "cancelled"
}

/** Extracts security warning text attached to permission options via `_meta` (e.g. `agy.security.warning`). */
export function extractPermissionSecurityWarnings(request: PermissionRequest): string[] {
  const warnings: string[] = []
  for (const option of request.options ?? []) {
    const meta = (option as { _meta?: unknown })._meta
    if (!meta || typeof meta !== "object") continue
    const record = meta as Record<string, unknown>
    const raw = record["agy.security.warning"] ?? record.securityWarning
    if (!raw || typeof raw !== "object") continue
    const warning = raw as { title?: unknown; message?: unknown }
    const text =
      (typeof warning.message === "string" && warning.message.trim()) ||
      (typeof warning.title === "string" && warning.title.trim()) ||
      ""
    if (text) warnings.push(text.length > 512 ? `${text.slice(0, 509)}...` : text)
  }
  return warnings
}

/**
 * Extracts structured `string[][]` answers from OpenCode's `question` tool result,
 * tolerating the different result shapes (`metadata.answers`, `output`, or text).
 */
export function extractQuestionAnswers(result: unknown, expectedCount: number): string[][] | undefined {
  if (!result || typeof result !== "object") return undefined
  const record = result as Record<string, unknown>

  const direct = normalizeAnswerMatrix(record.answers)
  if (direct && direct.length >= expectedCount) return direct.slice(0, expectedCount)

  if (record.metadata && typeof record.metadata === "object") {
    const metaAnswers = normalizeAnswerMatrix((record.metadata as Record<string, unknown>).answers)
    if (metaAnswers && metaAnswers.length >= expectedCount) return metaAnswers.slice(0, expectedCount)
  }

  const outputAnswers = normalizeAnswerMatrix(record.output)
  if (outputAnswers && outputAnswers.length >= expectedCount) return outputAnswers.slice(0, expectedCount)

  if (record.output && typeof record.output === "object" && !Array.isArray(record.output)) {
    const nested = normalizeAnswerMatrix((record.output as Record<string, unknown>).answers)
    if (nested && nested.length >= expectedCount) return nested.slice(0, expectedCount)
  }

  const text =
    typeof record.output === "string"
      ? record.output
      : typeof record.content === "string"
        ? record.content
        : Array.isArray(record.content)
          ? record.content
              .map((part) => (part && typeof part === "object" && typeof (part as { text?: unknown }).text === "string" ? (part as { text: string }).text : ""))
              .filter(Boolean)
              .join("\n")
          : ""

  if (!text) return undefined

  // OpenCode's question tool formats textual summaries as `"<question>"="<answer>"` pairs.
  const quotedPairs = [...text.matchAll(/"[^"]*"="([^"]*)"/g)].map((match) =>
    match[1]!
      .split(",")
      .map((item) => item.trim())
      .filter((item) => item && item.toLowerCase() !== "unanswered"),
  )
  if (quotedPairs.length >= expectedCount) return quotedPairs.slice(0, expectedCount)

  if (expectedCount === 1) {
    const trimmed = text.trim()
    if (trimmed) return [[trimmed]]
  }
  return undefined
}

function normalizeAnswerMatrix(value: unknown): string[][] | undefined {
  if (!Array.isArray(value)) return undefined
  const out: string[][] = []
  for (const row of value) {
    if (Array.isArray(row)) {
      out.push(row.map((item) => String(item)))
    } else if (typeof row === "string") {
      out.push([row])
    } else {
      return undefined
    }
  }
  return out
}

function buildOptionsForProperty(
  prop: ElicitationPropertySchema,
  labelToValue: Map<string, string>,
): { options: OpenCodeQuestionOption[]; multiple: boolean } {
  if (prop.type === "boolean") {
    labelToValue.set("Yes", "true")
    labelToValue.set("No", "false")
    const defaultHint = prop.default === true ? " (default)" : ""
    const noHint = prop.default === false ? " (default)" : ""
    return {
      multiple: false,
      options: [
        { label: "Yes", description: `true${defaultHint}` },
        { label: "No", description: `false${noHint}` },
      ],
    }
  }

  if (prop.type === "string") {
    if (Array.isArray(prop.oneOf) && prop.oneOf.length > 0) {
      const options = prop.oneOf.map((opt) => {
        const label = opt.title?.trim() || opt.const
        labelToValue.set(label, opt.const)
        return { label, description: opt.description?.trim() || opt.const }
      })
      return { options, multiple: false }
    }
    if (Array.isArray(prop.enum) && prop.enum.length > 0) {
      const options = prop.enum.map((val) => {
        labelToValue.set(val, val)
        return { label: val, description: prop.default === val ? "Default" : "" }
      })
      return { options, multiple: false }
    }
    const defaultVal = typeof prop.default === "string" && prop.default.trim() ? prop.default.trim() : undefined
    if (defaultVal) {
      labelToValue.set(defaultVal, defaultVal)
      return {
        multiple: false,
        options: [{ label: defaultVal, description: "Default value (or type a custom response)" }],
      }
    }
    return {
      multiple: false,
      options: [{ label: "Type a custom value", description: prop.format ? `Expected format: ${prop.format}` : "Provide text input" }],
    }
  }

  if (prop.type === "number" || prop.type === "integer") {
    const defaultNum = typeof prop.default === "number" && Number.isFinite(prop.default) ? String(prop.default) : undefined
    const range = [
      typeof prop.minimum === "number" ? `min ${prop.minimum}` : "",
      typeof prop.maximum === "number" ? `max ${prop.maximum}` : "",
    ]
      .filter(Boolean)
      .join(", ")
    if (defaultNum) {
      labelToValue.set(defaultNum, defaultNum)
      return {
        multiple: false,
        options: [{ label: defaultNum, description: range ? `Default (${range})` : "Default value" }],
      }
    }
    return {
      multiple: false,
      options: [{ label: "0", description: range ? `Enter a ${prop.type} (${range})` : `Enter a ${prop.type}` }],
    }
  }

  if (prop.type === "array" && "items" in prop && prop.items && typeof prop.items === "object") {
    const items = prop.items as Record<string, unknown>
    if (Array.isArray(items.anyOf) && items.anyOf.length > 0) {
      const options = (items.anyOf as Array<{ const: string; title?: string; description?: string | null }>).map((opt) => {
        const label = opt.title?.trim() || opt.const
        labelToValue.set(label, opt.const)
        return { label, description: opt.description?.trim() || opt.const }
      })
      return { options, multiple: true }
    }
    if (Array.isArray(items.enum) && items.enum.length > 0) {
      const options = (items.enum as unknown[]).map((rawVal) => {
        const val = String(rawVal)
        labelToValue.set(val, val)
        return { label: val, description: "" }
      })
      return { options, multiple: true }
    }
  }

  return {
    multiple: false,
    options: [{ label: "Type a custom value", description: "Provide input" }],
  }
}

function coerceAnswer(field: FieldMapping, selected: string[]): ElicitationContentValue | undefined {
  const mapped = selected.map((item) => field.labelToValue.get(item) ?? item)

  if (field.schema.type === "array") {
    return mapped
  }

  const first = mapped[0]
  if (first === undefined) return undefined

  if (field.schema.type === "boolean") {
    const lower = first.toLowerCase()
    if (lower === "true" || lower === "yes" || lower === "y" || lower === "1") return true
    if (lower === "false" || lower === "no" || lower === "n" || lower === "0") return false
    return undefined
  }

  if (field.schema.type === "number" || field.schema.type === "integer") {
    const num = Number(first)
    if (!Number.isFinite(num)) return undefined
    return field.schema.type === "integer" ? Math.trunc(num) : num
  }

  return first
}

function propDescription(prop: ElicitationPropertySchema): string | undefined {
  if ("description" in prop && typeof prop.description === "string" && prop.description.trim()) {
    return prop.description.trim()
  }
  return undefined
}

function truncateHeader(text: string): string {
  const clean = text.replace(/\s+/g, " ").trim()
  return clean.length > 30 ? `${clean.slice(0, 29)}…` : clean || "Input"
}
