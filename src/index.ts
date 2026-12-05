import { Model, Provider, type Plugin as PluginAPI } from "@opencode/plugin"
import { promises as fs } from "node:fs"
import { isAbsolute, resolve } from "node:path"
import { AgentRegistry, type AgentRuntime, type PromptEvent, type PromptOutcome } from "./agents"
import { AgySubagentWatcher } from "./agy-subagents"
import type { ElicitationRequest, ElicitationResponse, PermissionOutcome, PermissionRequest } from "./acp/protocol"
import { loadConfig } from "./config"
import {
  answerToPermissionOutcome,
  answersToElicitationResponse,
  extractPermissionSecurityWarnings,
  extractQuestionAnswers,
  isUserInputPermissionRequest,
  translateElicitationForm,
  translatePermissionQuestion,
} from "./elicitation"
import {
  ACP_UNSOLICITED_WAKE_TEXT,
  createAcpProviderSdk,
  registerActiveRegistry,
  unregisterActiveRegistry,
} from "./provider"
import { mirrorOpenCodeSkills, type MirroredSkills } from "./skills"
import { isMirroredChildCompletionMessage, SubagentMirrorHub } from "./subagents"

const PROVIDER_ID = "acp"
const AISDK_PACKAGE_NAME = "opencode-pure-acp"
const AISDK_PACKAGE = `aisdk:${AISDK_PACKAGE_NAME}`

interface ToolContextLike {
  sessionID: string
  agent: string
  messageID: string
  id: string
  signal: AbortSignal
  progress: (update: Record<string, unknown>) => Promise<void>
}

export default {
  id: "opencode-pure-acp",
  async setup(ctx) {
    const config = loadConfig(ctx.options)
    const isAcpChild = process.env.OPENCODE_ACP_CLIENT === "1"
    const log = (message: string) => console.log(`[opencode-pure-acp] ${message}`)

    let mirroredSkills: MirroredSkills = { skillIds: new Set<string>(), mirroredCount: 0, dispose: async () => {} }
    if (!isAcpChild && config.skills !== false) {
      try {
        const listed = await ctx.skill.list({ location: { directory: ctx.location.directory } })
        const allowlist = Array.isArray(config.skills) ? config.skills : undefined
        mirroredSkills = await mirrorOpenCodeSkills(listed?.data ?? [], { allowlist })
        if (mirroredSkills.mirroredCount > 0 && mirroredSkills.dir) {
          log(`mirrored ${mirroredSkills.mirroredCount} OpenCode skill(s) for ACP additionalDirectories`)
        }
      } catch (error) {
        log(`could not mirror OpenCode skills: ${errorMessage(error)}`)
      }
    }

    let cleanedUp = false
    let commandReloadTimer: ReturnType<typeof setTimeout> | undefined
    const knownProviderSessions = new Set<string>()
    const pendingSteers = new Set<string>()
    const pendingMirrorWakes = new Set<string>()
    const wakingSessions = new Set<string>()
    const scheduleCommandReload = () => {
      if (cleanedUp || isAcpChild || config.commands === false) return
      if (commandReloadTimer) clearTimeout(commandReloadTimer)
      commandReloadTimer = setTimeout(() => {
        commandReloadTimer = undefined
        if (cleanedUp) return
        void ctx.command.reload().catch(() => {})
      }, 50)
    }

    const triggerUnsolicitedWake = (agentName: string, sessionLabel: string) => {
      if (cleanedUp || isAcpChild || config.unsolicitedWake === false) return
      if (!knownProviderSessions.has(sessionLabel)) return
      if (wakingSessions.has(sessionLabel)) return
      wakingSessions.add(sessionLabel)
      void ctx.session
        .synthetic({
          sessionID: sessionLabel as never,
          text: ACP_UNSOLICITED_WAKE_TEXT,
          description: `Background update from ACP agent (${agentName})`,
          metadata: { acpUnsolicited: true, agent: agentName },
          resume: true,
        })
        .catch((error) => {
          log(`could not wake session ${sessionLabel} for unsolicited update: ${errorMessage(error)}`)
        })
        .finally(() => {
          wakingSessions.delete(sessionLabel)
        })
    }

    const registry = new AgentRegistry(
      config,
      (level, message) => {
        const line = `[opencode-pure-acp] ${message}`
        if (level === "error") console.error(line)
        else if (level === "warn") console.warn(line)
        else console.log(line)
      },
      {
        ...(mirroredSkills.dir ? { skillsDir: mirroredSkills.dir } : {}),
        advertiseElicitation: !isAcpChild && config.elicitation !== false,
        onAvailableCommands: () => scheduleCommandReload(),
        ...(config.unsolicitedWake !== false ? { onUnsolicitedUpdate: triggerUnsolicitedWake } : {}),
      },
    )

    log(
      `registered ${config.agents.length} agent(s): ${config.agents.map((agent) => agent.name).join(", ")} ` +
        `(default: ${config.defaultAgent})`,
    )

    const providerCleanups: Array<() => Promise<void>> = []
    let registration: { dispose(): Promise<void> } | undefined

    const cleanup = async () => {
      cleanedUp = true
      if (commandReloadTimer) {
        clearTimeout(commandReloadTimer)
        commandReloadTimer = undefined
      }
      unregisterActiveRegistry(ctx.location.directory, registry)
      if (registration) await registration.dispose().catch(() => {})
      for (const fn of providerCleanups.splice(0).reverse()) await fn().catch(() => {})
      await registry.drain().catch(() => {})
      await mirroredSkills.dispose().catch(() => {})
    }

    registerActiveRegistry(ctx.location.directory, registry)

    try {
      if (isAcpChild) {
        log("running inside a spawned ACP agent; skipping model discovery and provider bridge")
      } else if (config.discoverModels) {
        await Promise.all(
          config.agents.map((agent) =>
            registry.resolve(agent.name).discoverModels(agent.cwd ?? ctx.location.directory),
          ),
        )
      }

      if (config.provider.enabled && !isAcpChild) {
      const subagentHub =
        config.mirrorSubagents !== false
          ? new SubagentMirrorHub({
              providerID: PROVIDER_ID,
              log: (level, message) => {
                const line = `[opencode-pure-acp] ${message}`
                if (level === "error") console.error(line)
                else if (level === "warn") console.warn(line)
                else console.log(line)
              },
              bridge: {
                createChildSession: async ({ parentID, title, model, metadata }) => {
                  const created = await ctx.session.create({
                    parentID: parentID as never,
                    title,
                    ...(model ? { model: model as never } : {}),
                    ...(metadata ? { metadata: metadata as never } : {}),
                  })
                  return { id: String(created.id) }
                },
                startMirrorTurn: async ({ sessionID, text, description, metadata, isFollowUp }) => {
                  if (isFollowUp) {
                    await ctx.session.synthetic({
                      sessionID: sessionID as never,
                      text,
                      ...(description ? { description } : {}),
                      ...(metadata ? { metadata: metadata as never } : {}),
                      resume: true,
                    })
                    return
                  }
                  await ctx.session.prompt({
                    sessionID: sessionID as never,
                    text,
                    ...(metadata ? { metadata: metadata as never } : {}),
                  })
                },
                updateTitle: async (sessionID, title) => {
                  await ctx.session.update({
                    sessionID: sessionID as never,
                    title,
                  })
                },
              },
            })
          : undefined
      const agyWatcher = subagentHub
        ? new AgySubagentWatcher(subagentHub, {
            log: (level, message) => {
              const line = `[opencode-pure-acp] ${message}`
              if (level === "error") console.error(line)
              else if (level === "warn") console.warn(line)
              else console.log(line)
            },
          })
        : undefined
      if (agyWatcher) providerCleanups.push(async () => agyWatcher.dispose())
      if (subagentHub) providerCleanups.push(async () => subagentHub.dispose())

      const sdk = createAcpProviderSdk(registry, {
        cwd: ctx.location.directory,
        ...(subagentHub ? { subagentHub } : {}),
        ...(agyWatcher ? { agyWatcher } : {}),
        ...(config.elicitation !== false
          ? {
              onElicitation: ({ sessionID, request, signal }) =>
                handleOpenCodeElicitation(ctx, request, { sessionID, signal }),
              onPermissionQuestion: ({ sessionID, request, signal }) =>
                handleOpenCodePermissionQuestion(ctx, request, { sessionID, signal }),
            }
          : {}),
      })
      const providerID = Provider.ID.make(PROVIDER_ID)
      const info = {
        ...Provider.Info.empty(providerID),
        name: "ACP agents",
        package: AISDK_PACKAGE,
        settings: {
          timeout: false,
          headerTimeout: false,
          chunkTimeout: false,
        },
      }
      const models = config.agents.flatMap((agent) => {
        const runtime = registry.resolve(agent.name)
        const toVariants = (modelValue?: string) =>
          runtime.thoughtLevelsForModel(modelValue).map((level) => ({
            id: Model.VariantID.make(level.value),
            headers: { "x-acp-thought-level": level.value },
          }))
        const info = (id: string, name: string, modelValue?: string) => {
          const variants = toVariants(modelValue)
          return {
            ...Model.Info.default(providerID, Model.ID.make(id)),
            name,
            capabilities: { tools: false, input: ["text", "image"], output: ["text"] },
            limit: { context: 200_000, output: 32_000 },
            variants,
          }
        }
        return [
          info(agent.name, `${agent.name} (ACP)${runtime.defaultModel ? ` · ${runtime.defaultModel}` : ""}`),
          ...runtime.models.map((option) =>
            info(`${agent.name}::${option.value}`, `${agent.name} (ACP) · ${option.name}`, option.value),
          ),
        ]
      })

      const sdkHook = await ctx.aisdk.hook(
        "sdk",
        (event) => {
          if (
            event.package === AISDK_PACKAGE_NAME ||
            event.package === AISDK_PACKAGE ||
            String(event.model.providerID) === PROVIDER_ID
          ) {
            event.sdk = sdk
          }
        },
        { providerID },
      )
      providerCleanups.push(() => sdkHook.dispose())

      const providerRegistration = await ctx.provider.transform((editor) => {
        if (editor.get(PROVIDER_ID)) {
          editor.update(PROVIDER_ID, (provider) => {
            provider.name = info.name
            provider.package = AISDK_PACKAGE
            provider.settings = info.settings as never
          })
          editor.models.set(PROVIDER_ID, models as never)
          return
        }
        editor.add({ info: info as never, models: models as never })
      })
      providerCleanups.push(() => providerRegistration.dispose())

      const promptHook = await ctx.session.hook(
        "prompt",
        (event) => {
          if (event.delivery === "steer") {
            pendingSteers.add(String(event.sessionID))
          }
        },
      )
      providerCleanups.push(() => promptHook.dispose())

      if (subagentHub) {
        const titleHook = await ctx.session.hook(
          "title",
          (event) => {
            if (event.result) return
            const mirrored = subagentHub.getByChildSessionID(String(event.sessionID))
            if (mirrored) {
              event.result = mirrored.title
            }
          },
          { providerID },
        )
        providerCleanups.push(() => titleHook.dispose())

        const contextHook = await ctx.session.hook(
          "context",
          (event) => {
            if (String(event.model.providerID) !== PROVIDER_ID) return
            const sid = String(event.sessionID)
            if (subagentHub.isMirroredChildSession(sid)) return

            // Inspect trailing messages after the last assistant turn to detect
            // OpenCode's automatic `<background-result>` wake from a mirrored child.
            let lastAssistantIndex = -1
            for (let i = event.messages.length - 1; i >= 0; i--) {
              if (event.messages[i]?.role === "assistant") {
                lastAssistantIndex = i
                break
              }
            }
            const trailing = event.messages.slice(lastAssistantIndex + 1).filter((msg) => msg.role === "user")
            if (
              trailing.length > 0 &&
              trailing.every((msg) =>
                isMirroredChildCompletionMessage(
                  {
                    metadata: msg.metadata,
                    text: sessionRequestMessageText(msg),
                  },
                  (id) => subagentHub.isMirroredChildSession(id),
                ),
              )
            ) {
              pendingMirrorWakes.add(sid)
            } else {
              pendingMirrorWakes.delete(sid)
            }
          },
          { providerID },
        )
        providerCleanups.push(() => contextHook.dispose())
      }

      const requestHook = await ctx.session.hook(
        "model.request",
        (event) => {
          if (String(event.model.providerID) === PROVIDER_ID) {
            const sid = String(event.sessionID)
            event.headers["x-acp-session"] = sid
            event.headers["x-acp-kind"] = event.kind
            if (subagentHub?.isMirroredChildSession(sid)) {
              event.headers["x-acp-mirror-child"] = "1"
              return
            }
            if (event.kind === "primary") {
              knownProviderSessions.add(sid)
              if (pendingSteers.delete(sid)) {
                event.headers["x-acp-steer"] = "1"
              }
              if (pendingMirrorWakes.delete(sid)) {
                event.headers["x-acp-mirror-wake"] = "1"
              }
            }
            if (event.model.variant) {
              event.headers["x-acp-thought-level"] = String(event.model.variant)
            }
          }
        },
        { providerID },
      )
      providerCleanups.push(() => requestHook.dispose())

      const compactionHook = await ctx.session.hook(
        "compaction",
        async (event) => {
          if (String(event.model.providerID) !== PROVIDER_ID || event.result) return
          const rawId = String(event.model.id)
          const agentName = rawId.includes("::") ? rawId.slice(0, rawId.indexOf("::")) : rawId
          if (!registry.names.includes(agentName)) return
          const runtime = registry.resolve(agentName)
          const hasCompact = runtime.availableCommands.some((cmd) => cmd.name === "compact")
          const sessionLabel = String(event.sessionID)
          if (!hasCompact || !runtime.hasSession(sessionLabel)) return
          try {
            const outcome = await runtime.prompt({
              prompt: "/compact",
              session: sessionLabel,
              cwd: ctx.location.directory,
              permission: async () => (runtime.permission === "deny" ? "deny" : "allow"),
            })
            event.result = {
              summary: outcome.text.trim() || `Compacted ACP session (${agentName}).`,
            }
          } catch (error) {
            log(`native ACP /compact failed for ${agentName}: ${errorMessage(error)}`)
          }
        },
        { providerID },
      )
      providerCleanups.push(() => compactionHook.dispose())
      log(`provider ${PROVIDER_ID} (${AISDK_PACKAGE}) with ${models.length} model(s)`)
    }

      if (!isAcpChild && config.commands !== false) {
        const commandRegistration = await ctx.command.transform((editor) => {
          const seen = new Set<string>()
          for (const agent of config.agents) {
            if (agent.commands === false) continue
            const runtime = registry.resolve(agent.name)
            for (const cmd of runtime.availableCommands) {
              if (mirroredSkills.skillIds.has(cmd.name)) continue
              const fullName = `${agent.name}:${cmd.name}`
              if (seen.has(fullName)) continue
              seen.add(fullName)
              editor.add({
                name: fullName,
                description: cmd.description || `Run /${cmd.name} on ${agent.name} (ACP)`,
                execute: async ({ sessionID, prompt, delivery }) => {
                  const sessionInfo = await ctx.session.get({ sessionID }).catch(() => undefined)
                  const selectedModel = (sessionInfo as { model?: { providerID?: string; id?: string } } | undefined)?.model
                  if (selectedModel?.providerID) {
                    const modelId = String(selectedModel.id ?? "")
                    const matchesAgent =
                      selectedModel.providerID === PROVIDER_ID &&
                      (modelId === agent.name || modelId.startsWith(`${agent.name}::`))
                    if (!matchesAgent) {
                      throw new Error(
                        `Command /${fullName} belongs to ACP agent "${agent.name}". Switch this session to model acp/${agent.name} first.`,
                      )
                    }
                  }
                  const args = extractCommandArgs(prompt.text, fullName, cmd.name)
                  const forwardText = args ? `/${cmd.name} ${args}` : `/${cmd.name}`
                  await ctx.session.prompt({
                    sessionID,
                    text: forwardText,
                    delivery,
                  })
                },
              })
            }
          }
        })
        providerCleanups.push(() => commandRegistration.dispose())
      }

    registration = await ctx.tool.transform((editor) => {
      editor.namespace({
        name: "acp",
        description: "Delegate work to external Agent Client Protocol (ACP) agents such as Claude Code, Gemini CLI, or another OpenCode instance.",
      })

      editor.add({
        name: "prompt",
        description: [
          "Send a prompt to an external ACP agent and return its final answer.",
          "The agent runs as its own process with its own tools and model, in the given working directory.",
          "Pass the same `session` label on follow-up calls to keep one conversation going; the ACP session keeps its history.",
          "Use `acp_agents` first if you do not know which agents are configured.",
        ].join(" "),
        input: {
          type: "object",
          properties: {
            prompt: { type: "string", description: "The message to send to the ACP agent." },
            agent: { type: "string", description: "Configured ACP agent name. Defaults to the configured default agent." },
            session: {
              type: "string",
              description: "Local conversation label used to reuse an ACP session across calls. Defaults to \"default\".",
            },
            cwd: {
              type: "string",
              description: "Working directory for the ACP session. Absolute, or relative to the current workspace.",
            },
            files: {
              type: "array",
              items: { type: "string" },
              description: "Files to attach to the prompt, absolute or relative to the working directory.",
            },
            model: {
              type: "string",
              description: "ACP model value to use for this session. Use acp_models to list valid values.",
            },
            thoughtLevel: {
              type: "string",
              description: "ACP thinking / effort level to use for this session (e.g. low, medium, high, xhigh). Use acp_models to list valid values.",
            },
            mode: {
              type: "string",
              description: "ACP session mode value to use for this session. Use acp_models to list advertised modes.",
            },
            steer: {
              type: "boolean",
              description: "When true and a turn is already running on this session, try sending a mid-turn steer prompt instead of queueing.",
            },
            timeout: { type: "number", description: "Timeout in milliseconds for this prompt turn." },
            newSession: {
              type: "boolean",
              description: "Start a fresh ACP session for this label instead of continuing an existing one.",
            },
          },
          required: ["prompt"],
          additionalProperties: false,
        },
        options: { namespace: "acp", codemode: true },
        execute: async (raw, tool) => {
          const input = raw as {
            prompt: string
            agent?: string
            session?: string
            cwd?: string
            files?: string[]
            model?: string
            thoughtLevel?: string
            mode?: string
            steer?: boolean
            timeout?: number
            newSession?: boolean
          }
          if (typeof input?.prompt !== "string" || !input.prompt.trim()) {
            return { content: "acp_prompt requires a non-empty `prompt`." }
          }

          try {
            const runtime = registry.resolve(input.agent)
            const cwd = await resolveCwd(input.cwd, ctx.location.directory)
            const session = input.session?.trim() || "default"

            const abort = () => void runtime.cancel(session)
            tool.signal.addEventListener("abort", abort, { once: true })

            const progress = makeProgress(runtime.name, tool.progress)
            let outcome: PromptOutcome
            try {
              outcome = await runtime.prompt({
                prompt: input.prompt,
                session,
                cwd,
                files: input.files,
                model: input.model,
                thoughtLevel: input.thoughtLevel,
                mode: input.mode,
                steer: input.steer,
                timeout: input.timeout,
                newSession: input.newSession,
                signal: tool.signal,
                permission: makePermissionHandler(ctx, runtime, tool, config.elicitation !== false),
                ...(config.elicitation !== false
                  ? {
                      elicitation: (request: ElicitationRequest) =>
                        handleOpenCodeElicitation(ctx, request, {
                          sessionID: tool.sessionID,
                          agent: tool.agent,
                          messageID: tool.messageID,
                          signal: tool.signal,
                          progress: tool.progress,
                        }),
                    }
                  : {}),
                onEvent: progress,
              })
            } finally {
              tool.signal.removeEventListener("abort", abort)
              progress.flush()
            }

            return {
              content: formatOutcome(outcome),
              metadata: {
                agent: outcome.agent,
                session,
                sessionId: outcome.sessionId,
                stopReason: outcome.stopReason,
                model: outcome.model,
                ...(outcome.thoughtLevel ? { thoughtLevel: outcome.thoughtLevel } : {}),
                ...(outcome.thought ? { thought: outcome.thought } : {}),
                durationMs: outcome.durationMs,
                toolCalls: outcome.toolCalls,
                ...(outcome.usage ? { usage: outcome.usage } : {}),
              },
            }
          } catch (error) {
            return { content: `ACP prompt failed: ${errorMessage(error)}` }
          }
        },
      })

      editor.add({
        name: "agents",
        description: "List the ACP agents configured for OpenCode, their commands, connection status, and capabilities.",
        input: { type: "object", properties: {}, additionalProperties: false },
        options: { namespace: "acp", codemode: true },
        execute: async () => {
          const rows = registry.summaries().map((agent) => {
            const details = [
              `status: ${agent.status}`,
              `command: ${agent.command}`,
              `permission: ${agent.permission}`,
              `model: ${agent.model ?? "agent default"}`,
              agent.thoughtLevel ? `thinking: ${agent.thoughtLevel}` : undefined,
              agent.mode ? `mode: ${agent.mode}` : undefined,
              `models: ${agent.modelCount}`,
              agent.thoughtLevelCount > 0 ? `thinking levels: ${agent.thoughtLevelCount}` : undefined,
              agent.modeCount > 0 ? `modes: ${agent.modeCount}` : undefined,
              `sessions: ${agent.sessions}`,
              agent.agentInfo ? `remote: ${agent.agentInfo.title ?? agent.agentInfo.name ?? "unknown"} ${agent.agentInfo.version ?? ""}`.trim() : undefined,
              agent.lastError ? `last error: ${agent.lastError}` : undefined,
            ].filter(Boolean)
            return `- ${agent.name}${agent.name === registry.defaultAgent ? " (default)" : ""}\n    ${details.join("\n    ")}`
          })
          return {
            content: rows.length ? `Configured ACP agents:\n\n${rows.join("\n")}` : "No ACP agents are configured.",
          }
        },
      })

      editor.add({
        name: "models",
        description: "List the models advertised by an ACP agent, including the model value to pass to acp_prompt or acp_model.",
        input: {
          type: "object",
          properties: { agent: { type: "string", description: "Configured ACP agent name. Defaults to the default agent." } },
          additionalProperties: false,
        },
        options: { namespace: "acp", codemode: true },
        execute: async (raw) => {
          const input = raw as { agent?: string }
          try {
            const runtime = registry.resolve(input?.agent)
            const models = runtime.models
            if (models.length === 0) {
              return { content: `Agent "${runtime.name}" did not advertise any selectable models.` }
            }
            const rows = models.map((model) => {
              const current = model.value === runtime.defaultModel ? " (current)" : ""
              const detail = model.description ? ` — ${model.description}` : ""
              const levels = runtime.thoughtLevelsForModel(model.value)
              const thinking = levels.length > 0 ? ` [thinking: ${levels.map((level) => level.value).join(", ")}]` : ""
              return `- ${model.value} — ${model.name}${detail}${thinking}${current}`
            })
            const defaultThinking = runtime.defaultThoughtLevel ? `\n\nDefault thinking level: ${runtime.defaultThoughtLevel}` : ""
            const modes = runtime.modes
            const modesSection =
              modes.length > 0
                ? `\n\nModes: ${modes.map((m) => (m.value === runtime.defaultMode ? `${m.value} (current)` : m.value)).join(", ")}`
                : ""
            return { content: `Models for ${runtime.name}:\n\n${rows.join("\n")}${defaultThinking}${modesSection}` }
          } catch (error) {
            return { content: `ACP models failed: ${errorMessage(error)}` }
          }
        },
      })

      editor.add({
        name: "model",
        description: "Select the ACP model and/or thinking level for a conversation. The change applies to the next prompt in that session.",
        input: {
          type: "object",
          properties: {
            model: { type: "string", description: "ACP model value from acp_models." },
            thoughtLevel: {
              type: "string",
              description: "ACP thinking / effort level value from acp_models (e.g. low, medium, high, xhigh).",
            },
            mode: {
              type: "string",
              description: "ACP session mode value from acp_models.",
            },
            agent: { type: "string", description: "Configured ACP agent name. Defaults to the default agent." },
            session: { type: "string", description: "Conversation label. Defaults to \"default\"." },
            cwd: {
              type: "string",
              description: "Working directory if the session does not exist yet. Defaults to the workspace.",
            },
          },
          additionalProperties: false,
        },
        options: { namespace: "acp", codemode: true },
        execute: async (raw) => {
          const input = raw as { model?: string; thoughtLevel?: string; mode?: string; agent?: string; session?: string; cwd?: string }
          if (!input?.model?.trim() && !input?.thoughtLevel?.trim() && !input?.mode?.trim()) {
            return { content: "acp_model requires `model`, `thoughtLevel`, `mode`, or a combination." }
          }
          try {
            const runtime = registry.resolve(input.agent)
            const cwd = await resolveCwd(input.cwd, ctx.location.directory)
            const session = input.session?.trim() || "default"
            const parts: string[] = []
            if (input.model?.trim()) {
              const selectedModel = await runtime.setModel(session, input.model.trim(), cwd, input.thoughtLevel?.trim())
              parts.push(`model ${selectedModel}`)
              if (input.thoughtLevel?.trim()) parts.push(`thinking ${input.thoughtLevel.trim()}`)
            } else if (input.thoughtLevel?.trim()) {
              const selectedLevel = await runtime.setThoughtLevel(session, input.thoughtLevel.trim(), cwd)
              parts.push(`thinking ${selectedLevel}`)
            }
            if (input.mode?.trim()) {
              const selectedMode = await runtime.setMode(session, input.mode.trim(), cwd)
              parts.push(`mode ${selectedMode}`)
            }
            return { content: `Selected ACP ${parts.join(", ")} for ${runtime.name}.` }
          } catch (error) {
            return { content: `ACP model selection failed: ${errorMessage(error)}` }
          }
        },
      })

      editor.add({
        name: "sessions",
        description: "List live ACP conversations and their session IDs, optionally for one agent.",
        input: {
          type: "object",
          properties: { agent: { type: "string", description: "Only show sessions for this agent." } },
          additionalProperties: false,
        },
        options: { namespace: "acp", codemode: true },
        execute: async (raw) => {
          const input = raw as { agent?: string }
          const sessions = registry.sessions(input?.agent)
          if (sessions.length === 0) return { content: "No live ACP sessions." }
          const rows = sessions.map(
            (session) =>
              `- ${session.agent}/${session.label} -> ${session.sessionId} (${session.turns} turns, cwd: ${session.cwd}, model: ${session.model ?? "agent default"}${session.thoughtLevel ? `, thinking: ${session.thoughtLevel}` : ""}${session.mode ? `, mode: ${session.mode}` : ""})`,
          )
          return { content: `ACP sessions:\n\n${rows.join("\n")}` }
        },
      })

      editor.add({
        name: "cancel",
        description:
          "Cancel the running ACP prompt turn for an agent, or forget a session so the next prompt starts a new conversation.",
        input: {
          type: "object",
          properties: {
            agent: { type: "string", description: "Agent whose turn should be cancelled." },
            session: { type: "string", description: "Only cancel this session label." },
            reset: {
              type: "boolean",
              description: "Forget the session after cancelling, so the next prompt starts a fresh ACP session.",
            },
          },
          additionalProperties: false,
        },
        options: { namespace: "acp", codemode: true },
        execute: async (raw) => {
          const input = raw as { agent?: string; session?: string; reset?: boolean }
          try {
            const runtime = registry.resolve(input?.agent)
            const session = input?.session?.trim()
            const cancelled = input?.reset ? await runtime.reset(session || "default") : await runtime.cancel(session)
            if (input?.reset) return { content: cancelled ? "Session cancelled and forgotten." : "No matching session." }
            return { content: cancelled ? "Cancelled the running ACP turn." : "No ACP turn was running." }
          } catch (error) {
            return { content: `ACP cancel failed: ${errorMessage(error)}` }
          }
        },
      })
    })

    return cleanup
    } catch (error) {
      await cleanup()
      throw error
    }
  },
} satisfies PluginAPI.Plugin

function makePermissionHandler(
  ctx: Parameters<PluginAPI.Plugin["setup"]>[0],
  runtime: AgentRuntime,
  tool: ToolContextLike,
  routeUserQuestions = true,
): (request: PermissionRequest) => Promise<PermissionOutcome> {
  return async (request) => {
    if (routeUserQuestions && isUserInputPermissionRequest(request)) {
      return handleOpenCodePermissionQuestion(ctx, request, {
        sessionID: tool.sessionID,
        agent: tool.agent,
        messageID: tool.messageID,
        signal: tool.signal,
        progress: tool.progress,
      })
    }

    const configured = runtime.permission
    if (configured === "deny") return "deny"
    if (configured === "allow") return "allow"

    const title = request.toolCall.title ?? request.toolCall.toolCallId ?? "ACP tool call"
    const locations = (request.toolCall.locations ?? []).map((location) => location.path)
    const warnings = extractPermissionSecurityWarnings(request)
    try {
      await ctx.permission.assert({
        sessionID: tool.sessionID as never,
        agent: tool.agent as never,
        action: actionForKind(request.toolCall.kind),
        resources: locations.length > 0 ? locations : [runtime.name],
        metadata: {
          agent: runtime.name,
          title,
          kind: request.toolCall.kind,
          options: request.options.map((option) => option.name),
          ...(warnings.length > 0 ? { warnings } : {}),
        },
        save: locations.length > 0 ? locations : [runtime.name],
        source: { type: "tool", messageID: tool.messageID, id: tool.id },
      })
      return "allow"
    } catch {
      return "deny"
    }
  }
}

function actionForKind(kind: string | null | undefined): string {
  switch (kind) {
    case "read":
    case "search":
      return "read"
    case "edit":
    case "delete":
    case "move":
      return "edit"
    case "execute":
      return "bash"
    default:
      return "acp"
  }
}

function makeProgress(agentName: string, progress: (update: Record<string, unknown>) => Promise<void>): ((event: PromptEvent) => void) & { flush: () => void } {
  let text = ""
  let thought = ""
  let lastEmit = 0
  let timer: ReturnType<typeof setTimeout> | undefined
  let latest: Record<string, unknown> = { title: `ACP ${agentName}`, status: "running" }

  const emit = () => {
    timer = undefined
    lastEmit = Date.now()
    void progress(latest).catch(() => {})
  }

  const schedule = (update: Record<string, unknown>) => {
    const body = text ? text : thought ? `Thinking:\n${thought}` : ""
    latest = {
      ...update,
      content: body.slice(-4000),
      ...(thought ? { thought: thought.slice(-4000) } : {}),
    }
    if (Date.now() - lastEmit > 250) {
      if (timer) clearTimeout(timer)
      emit()
      return
    }
    if (!timer) timer = setTimeout(emit, 250)
  }

  const handler = (event: PromptEvent) => {
    if (event.type === "text") {
      text += event.text
      schedule({ title: `ACP ${agentName}`, status: "responding" })
      return
    }
    if (event.type === "thought") {
      thought += event.text
      schedule({ title: `ACP ${agentName}`, status: "thinking" })
      return
    }
    if (event.type === "tool") {
      schedule({ title: `${event.title}`, status: event.status, tool: event.kind })
      return
    }
    if (event.type === "plan" && !event.removed) {
      const doneCount = event.entries?.filter((entry) => entry.status === "completed").length ?? 0
      const totalCount = event.entries?.length ?? 0
      const label = totalCount > 0 ? `plan (${doneCount}/${totalCount})` : "plan updated"
      schedule({ title: `ACP ${agentName}`, status: label })
      return
    }
    if (event.type === "queue") {
      schedule({ title: `ACP ${agentName}`, status: `queued (${event.position} ahead)` })
    }
  }

  return Object.assign(handler, {
    flush() {
      if (timer) clearTimeout(timer)
      timer = undefined
    },
  })
}

async function resolveCwd(cwd: string | undefined, workspace: string): Promise<string> {
  const path = cwd ? (isAbsolute(cwd) ? cwd : resolve(workspace, cwd)) : workspace
  const info = await fs.stat(path).catch(() => undefined)
  if (!info?.isDirectory()) throw new Error(`Working directory does not exist: ${path}`)
  return path
}

function formatOutcome(outcome: PromptOutcome): string {
  const header =
    outcome.stopReason === "cancelled"
      ? `Cancelled (${outcome.agent}).`
      : outcome.stopReason !== "end_turn"
        ? `Stopped: ${outcome.stopReason} (${outcome.agent}).`
        : ""
  const body = outcome.text.trim()
  const tools = outcome.toolCalls.filter((call) => call.status === "failed")
  const failures = tools.length
    ? `\n\nFailed tool calls:\n${tools.map((call) => `- ${call.title} (${call.id})`).join("\n")}`
    : ""
  if (body) return header ? `${header}\n\n${body}${failures}` : `${body}${failures}`
  if (header) return `${header}${failures}`
  return `The ${outcome.agent} agent finished without returning text (stopReason: ${outcome.stopReason}).${failures}`
}

function extractCommandArgs(rawText: string, fullName: string, shortName: string): string {
  const trimmed = rawText.trim()
  if (!trimmed) return ""
  for (const prefix of [`/${fullName}`, `/${shortName}`]) {
    if (trimmed === prefix) return ""
    if (trimmed.startsWith(`${prefix} `) || trimmed.startsWith(`${prefix}\t`) || trimmed.startsWith(`${prefix}\n`)) {
      return trimmed.slice(prefix.length).trim()
    }
  }
  return trimmed
}

async function handleOpenCodeElicitation(
  ctx: Parameters<PluginAPI.Plugin["setup"]>[0],
  request: ElicitationRequest,
  context: {
    sessionID?: string
    agent?: string
    messageID?: string
    signal?: AbortSignal
    progress?: (update: Record<string, unknown>) => Promise<void>
  },
): Promise<ElicitationResponse> {
  const translated = translateElicitationForm(request)
  if (!translated || !context.sessionID) {
    return { action: "decline" }
  }

  try {
    const tools = await ctx.tool.list()
    const questionTool = tools.find((candidate) => candidate.id === "question" || candidate.name === "question")
    if (!questionTool) return { action: "decline" }

    let agentID = context.agent
    if (!agentID) {
      const session = await ctx.session.get({ sessionID: context.sessionID }).catch(() => undefined)
      const sessionAgent = (session as { agent?: string } | undefined)?.agent
      agentID = typeof sessionAgent === "string" && sessionAgent ? sessionAgent : "build"
    }

    const controller = new AbortController()
    const onAbort = () => controller.abort()
    if (context.signal?.aborted) return { action: "cancel" }
    context.signal?.addEventListener("abort", onAbort, { once: true })

    try {
      const result = await questionTool.execute(
        { questions: translated.questions },
        {
          sessionID: context.sessionID as never,
          agent: agentID as never,
          messageID: (context.messageID ?? `acp-elicitation-${Date.now()}`) as never,
          id: `acp-elicit-${Date.now().toString(36)}` as never,
          signal: controller.signal,
          progress: context.progress ?? (async () => {}),
          tool: { call: () => { throw new Error("nested tool call not supported") } } as never,
        },
      )
      const answers = extractQuestionAnswers(result, translated.fields.length)
      if (!answers) return { action: "decline" }
      return answersToElicitationResponse(translated, answers)
    } finally {
      context.signal?.removeEventListener("abort", onAbort)
    }
  } catch (error) {
    const msg = errorMessage(error).toLowerCase()
    if (context.signal?.aborted || msg.includes("cancel") || msg.includes("abort")) {
      return { action: "cancel" }
    }
    return { action: "decline" }
  }
}

async function handleOpenCodePermissionQuestion(
  ctx: Parameters<PluginAPI.Plugin["setup"]>[0],
  request: PermissionRequest,
  context: {
    sessionID?: string
    agent?: string
    messageID?: string
    signal?: AbortSignal
    progress?: (update: Record<string, unknown>) => Promise<void>
  },
): Promise<PermissionOutcome> {
  const translated = translatePermissionQuestion(request)
  if (!translated || !context.sessionID) {
    return "cancelled"
  }

  try {
    const tools = await ctx.tool.list()
    const questionTool = tools.find((candidate) => candidate.id === "question" || candidate.name === "question")
    if (!questionTool) return "cancelled"

    let agentID = context.agent
    if (!agentID) {
      const session = await ctx.session.get({ sessionID: context.sessionID }).catch(() => undefined)
      const sessionAgent = (session as { agent?: string } | undefined)?.agent
      agentID = typeof sessionAgent === "string" && sessionAgent ? sessionAgent : "build"
    }

    const controller = new AbortController()
    const onAbort = () => controller.abort()
    if (context.signal?.aborted) return "cancelled"
    context.signal?.addEventListener("abort", onAbort, { once: true })

    try {
      const result = await questionTool.execute(
        { questions: [translated.prompt] },
        {
          sessionID: context.sessionID as never,
          agent: agentID as never,
          messageID: (context.messageID ?? `acp-perm-q-${Date.now()}`) as never,
          id: `acp-perm-q-${Date.now().toString(36)}` as never,
          signal: controller.signal,
          progress: context.progress ?? (async () => {}),
          tool: { call: () => { throw new Error("nested tool call not supported") } } as never,
        },
      )
      const answers = extractQuestionAnswers(result, 1)
      if (!answers) return "cancelled"
      return answerToPermissionOutcome(translated, answers)
    } finally {
      context.signal?.removeEventListener("abort", onAbort)
    }
  } catch {
    return "cancelled"
  }
}

function sessionRequestMessageText(message: { content?: unknown }): string {
  const content = message.content
  if (typeof content === "string") return content
  if (!Array.isArray(content)) return ""
  return content
    .map((part) => {
      if (part && typeof part === "object" && "text" in part && typeof (part as { text?: unknown }).text === "string") {
        return (part as { text: string }).text
      }
      return ""
    })
    .filter(Boolean)
    .join("\n")
}

function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message
  return String(error)
}
