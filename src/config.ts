import { readFileSync } from "node:fs"
import { fileURLToPath } from "node:url"

export type PermissionPolicy = "allow" | "deny" | "opencode"
export type SteerMode = "auto" | "steer" | "queue"

export interface AcpAgentConfig {
  name: string
  command: string
  args: string[]
  env: Record<string, string>
  cwd?: string
  permission: PermissionPolicy
  authMethod?: string
  systemPrompt?: string
  /** ACP model value to use when this agent creates a session. */
  model?: string
  /** Optional allow-list of ACP model values exposed by this agent. */
  models?: string[]
  /** Default ACP thinking / effort level value to select for sessions. */
  thoughtLevel?: string
  /** Default ACP session mode value (via `category: "mode"` configOption or `session/set_mode`). */
  mode?: string
  /** Extra directories to pass via ACP `additionalDirectories` when supported. */
  additionalDirectories?: string[]
  /** Allow agent `fs/read_text_file` & `fs/write_text_file` outside session roots (default true). */
  allowPathsOutsideCwd?: boolean
  /** Mid-turn prompt steering behavior: `auto` steers when requested, `steer` always steers, `queue` always queues. */
  steerMode?: SteerMode
  /** Override global OpenCode skill mirroring for this agent. */
  skills?: boolean
  /** Override global ACP slash-command registration for this agent. */
  commands?: boolean
}

export interface AcpProviderConfig {
  enabled: boolean
  port: number
  host: string
}

export interface AcpConfig {
  agents: AcpAgentConfig[]
  defaultAgent: string
  /** Inactivity timeout in milliseconds for a prompt turn (0 disables). */
  timeout: number
  /** Optional hard wall-clock timeout in milliseconds for a prompt turn (0 disables). */
  maxTimeout?: number
  discoverModels: boolean
  /** Cache TTL in milliseconds for discovered models and thinking levels (0 disables). */
  modelCacheTtlMs?: number
  /** How long in milliseconds to persist ACP session IDs on disk for resume across reloads/restarts (0 disables). */
  sessionTtlMs?: number
  /** Optional custom path for persisted session state (defaults to ~/.cache/opencode-pure-acp/sessions.json). */
  sessionStorePath?: string
  /** Mirror OpenCode skills into ACP `additionalDirectories` (`true`, `false`, or an allowlist of skill IDs). */
  skills?: boolean | string[]
  /** Register advertised ACP slash commands in OpenCode's command palette (default true). */
  commands?: boolean
  /** Advertise ACP form elicitation and route `elicitation/create` to OpenCode's question UI (default true). */
  elicitation?: boolean
  /** Automatically wake idle OpenCode sessions when an ACP agent pushes unsolicited background updates (default true). */
  unsolicitedWake?: boolean
  /** Mirror ACP subagents into native OpenCode child sessions so `Down`/`Up` navigation works without MCP (default true). */
  mirrorSubagents?: boolean
  /** Max live idle ACP sessions kept open per agent before LRU eviction via `session/close` (default 20, 0 disables). */
  maxSessions?: number
  /** Max character budget for fallback history replay when creating a fresh ACP session (default 48000, 0 disables). */
  maxReplayChars?: number
  provider: AcpProviderConfig
}

const CONFIG_FILE = fileURLToPath(new URL("../acp.json", import.meta.url))
const DEFAULT_TIMEOUT = 10 * 60_000
const DEFAULT_MAX_TIMEOUT = 0
const DEFAULT_MODEL_CACHE_TTL_MS = 24 * 60 * 60_000
const DEFAULT_SESSION_TTL_MS = 7 * 24 * 60 * 60_000
const DEFAULT_MAX_SESSIONS = 20
const DEFAULT_MAX_REPLAY_CHARS = 48_000
const DEFAULT_PROVIDER_PORT = 4317

/**
 * Configuration comes from, in increasing precedence:
 *   1. built-in default (delegate to another `opencode acp`)
 *   2. `acp.json` next to this plugin's package.json
 *   3. plugin options in opencode.json(c)
 */
export function loadConfig(options: Readonly<Record<string, any>> | undefined): AcpConfig {
  const file = readConfigFile()

  const rawAgents: Record<string, any> = {
    ...(isRecord(file.agents) ? file.agents : {}),
    ...(isRecord(options?.agents) ? options.agents : {}),
  }
  const permission = parsePermission(options?.permission ?? file.permission)
  const timeout = timeoutValue(options?.timeout ?? file.timeout, DEFAULT_TIMEOUT)
  const maxTimeout = timeoutValue(options?.maxTimeout ?? file.maxTimeout, DEFAULT_MAX_TIMEOUT)
  const discoverModels = booleanValue(options?.discoverModels ?? file.discoverModels, true)
  const modelCacheTtlMs = timeoutValue(options?.modelCacheTtlMs ?? file.modelCacheTtlMs, DEFAULT_MODEL_CACHE_TTL_MS)
  const sessionTtlMs = timeoutValue(options?.sessionTtlMs ?? file.sessionTtlMs, DEFAULT_SESSION_TTL_MS)
  const rawSessionStorePath = options?.sessionStorePath ?? file.sessionStorePath
  const sessionStorePath =
    typeof rawSessionStorePath === "string" && rawSessionStorePath.trim() ? expand(rawSessionStorePath.trim()) : undefined
  const skills = parseSkillsOption(options?.skills ?? file.skills)
  const commands = booleanValue(options?.commands ?? file.commands, true)
  const elicitation = booleanValue(options?.elicitation ?? file.elicitation, true)
  const unsolicitedWake = booleanValue(options?.unsolicitedWake ?? file.unsolicitedWake, true)
  const mirrorSubagents = booleanValue(options?.mirrorSubagents ?? file.mirrorSubagents, true)
  const maxSessions = timeoutValue(options?.maxSessions ?? file.maxSessions, DEFAULT_MAX_SESSIONS)
  const maxReplayChars = timeoutValue(options?.maxReplayChars ?? file.maxReplayChars, DEFAULT_MAX_REPLAY_CHARS)

  const names = Object.keys(rawAgents)
  if (names.length === 0) {
    rawAgents.opencode = { command: "opencode", args: ["acp"] }
    names.push("opencode")
  }

  const agents = names.map((name) => normalizeAgent(name, rawAgents[name], permission))
  const requestedDefault = options?.defaultAgent ?? file.defaultAgent
  const defaultAgent =
    typeof requestedDefault === "string" && agents.some((agent) => agent.name === requestedDefault)
      ? requestedDefault
      : agents[0]!.name

  const rawProvider = isRecord(options?.provider) ? options.provider : isRecord(file.provider) ? file.provider : {}
  const provider: AcpProviderConfig = {
    enabled: options?.provider?.enabled ?? rawProvider.enabled ?? file.providerEnabled ?? true,
    port: positiveNumber(
      options?.providerPort ?? options?.provider?.port ?? rawProvider.port ?? file.providerPort,
      DEFAULT_PROVIDER_PORT,
    ),
    host:
      typeof (options?.providerHost ?? options?.provider?.host ?? rawProvider.host ?? file.providerHost) === "string"
        ? (options?.providerHost ?? options?.provider?.host ?? rawProvider.host ?? file.providerHost)
        : "127.0.0.1",
  }

  return {
    agents,
    defaultAgent,
    timeout,
    maxTimeout,
    discoverModels,
    modelCacheTtlMs,
    sessionTtlMs,
    ...(sessionStorePath ? { sessionStorePath } : {}),
    skills,
    commands,
    elicitation,
    unsolicitedWake,
    mirrorSubagents,
    maxSessions,
    maxReplayChars,
    provider,
  }
}

function normalizeAgent(name: string, raw: unknown, fallbackPermission: PermissionPolicy | undefined): AcpAgentConfig {
  if (!isRecord(raw)) {
    throw new Error(`ACP agent "${name}" must be an object, for example { "command": "claude-code-acp" }`)
  }

  const commandValue = raw.command
  let command: string
  let args: string[] = []
  if (Array.isArray(commandValue)) {
    if (typeof commandValue[0] !== "string" || commandValue.length === 0) {
      throw new Error(`ACP agent "${name}" has an invalid command array`)
    }
    command = commandValue[0]
    args = commandValue.slice(1).map(String)
  } else if (typeof commandValue === "string" && commandValue.trim()) {
    command = commandValue.trim()
  } else {
    throw new Error(`ACP agent "${name}" needs a command`)
  }
  if (Array.isArray(raw.args)) args = args.concat(raw.args.map(String))

  const env: Record<string, string> = {}
  if (isRecord(raw.env)) {
    for (const [key, value] of Object.entries(raw.env)) env[key] = expand(String(value))
  }

  const cwd = typeof raw.cwd === "string" ? expand(raw.cwd) : undefined

  const rawThoughtLevel = raw.thoughtLevel ?? raw.thinking ?? raw.thinkingLevel ?? raw.reasoningEffort
  const thoughtLevel = typeof rawThoughtLevel === "string" && rawThoughtLevel.trim() ? rawThoughtLevel.trim() : undefined
  const additionalDirectories = Array.isArray(raw.additionalDirectories)
    ? raw.additionalDirectories.map((value) => expand(String(value).trim())).filter(Boolean)
    : undefined

  return {
    name,
    command,
    args,
    env,
    ...(cwd ? { cwd } : {}),
    permission: parsePermission(raw.permission) ?? fallbackPermission ?? "allow",
    ...(typeof raw.authMethod === "string" ? { authMethod: raw.authMethod } : {}),
    ...(typeof raw.systemPrompt === "string" ? { systemPrompt: raw.systemPrompt } : {}),
    ...(typeof raw.model === "string" && raw.model.trim() ? { model: raw.model.trim() } : {}),
    ...(Array.isArray(raw.models) ? { models: raw.models.map(String).filter((value) => value.trim()) } : {}),
    ...(thoughtLevel ? { thoughtLevel } : {}),
    ...(typeof raw.mode === "string" && raw.mode.trim() ? { mode: raw.mode.trim() } : {}),
    ...(additionalDirectories?.length ? { additionalDirectories } : {}),
    ...(typeof raw.allowPathsOutsideCwd === "boolean" ? { allowPathsOutsideCwd: raw.allowPathsOutsideCwd } : {}),
    ...(parseSteerMode(raw.steerMode) ? { steerMode: parseSteerMode(raw.steerMode) } : {}),
    ...(typeof raw.skills === "boolean" ? { skills: raw.skills } : {}),
    ...(typeof raw.commands === "boolean" ? { commands: raw.commands } : {}),
  }
}

function readConfigFile(): Record<string, any> {
  try {
    const text = readFileSync(CONFIG_FILE, "utf8")
    const parsed = JSON.parse(text)
    return isRecord(parsed) ? parsed : {}
  } catch (error) {
    if ((error as NodeJS.ErrnoException)?.code === "ENOENT") return {}
    throw new Error(`Could not read ${CONFIG_FILE}: ${(error as Error).message}`)
  }
}

function parsePermission(value: unknown): PermissionPolicy | undefined {
  if (value === "allow" || value === "deny" || value === "opencode") return value
  return undefined
}

function parseSteerMode(value: unknown): SteerMode | undefined {
  if (value === "auto" || value === "steer" || value === "queue") return value
  return undefined
}

function parseSkillsOption(value: unknown): boolean | string[] {
  if (typeof value === "boolean") return value
  if (Array.isArray(value)) {
    return value.map((item) => String(item).trim()).filter(Boolean)
  }
  return true
}

function booleanValue(value: unknown, fallback: boolean): boolean {
  return typeof value === "boolean" ? value : fallback
}

function positiveNumber(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : fallback
}

function timeoutValue(value: unknown, fallback: number): number {
  if (value === false || value === 0) return 0
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : fallback
}

function expand(value: string): string {
  return value.replace(/\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)/g, (match, braced, bare) => {
    const name = braced ?? bare
    return process.env[name] ?? match
  })
}

function isRecord(value: unknown): value is Record<string, any> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

export { CONFIG_FILE }
