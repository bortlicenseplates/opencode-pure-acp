import { afterEach, describe, expect, test } from "bun:test"
import type { LanguageModelV3StreamPart } from "@ai-sdk/provider"
import { thoughtLevelConfigOption } from "../src/acp/protocol"
import { AgentRegistry, type PromptInput, type PromptOutcome } from "../src/agents"
import type { AcpConfig } from "../src/config"
import {
  createAcpProviderSdk,
  registerActiveRegistry,
  unregisterActiveRegistry,
} from "../src/provider"

function makeConfig(agentNames: string[], defaultAgent = agentNames[0]!): AcpConfig {
  return {
    agents: agentNames.map((name) => ({
      name,
      command: "true",
      args: [],
      env: {},
      permission: "allow",
    })),
    defaultAgent,
    timeout: 30_000,
    discoverModels: false,
    provider: { enabled: true, host: "127.0.0.1", port: 0 },
  }
}

interface RecordedCall {
  agent: string
  input: PromptInput
}

function makeFakeRegistry(
  agentNames: string[],
  handler: (agent: string, input: PromptInput) => Promise<PromptOutcome>,
) {
  const config = makeConfig(agentNames)
  const registry = new AgentRegistry(config)
  const calls: RecordedCall[] = []
  const liveSessions = new Map<string, Set<string>>()
  const resets: Array<{ agent: string; label: string }> = []

  for (const name of agentNames) {
    liveSessions.set(name, new Set())
    const runtime = registry.resolve(name) as any
    runtime.hasSession = (label: string) => liveSessions.get(name)!.has(label)
    runtime.reset = async (label: string) => {
      resets.push({ agent: name, label })
      return liveSessions.get(name)!.delete(label)
    }
    runtime.prompt = async (input: PromptInput) => {
      calls.push({ agent: name, input })
      if (input.newSession || !liveSessions.get(name)!.has(input.session)) {
        liveSessions.get(name)!.add(input.session)
      }
      return handler(name, input)
    }
  }

  return { registry, calls, liveSessions, resets }
}

async function readAllParts(stream: ReadableStream<LanguageModelV3StreamPart>): Promise<LanguageModelV3StreamPart[]> {
  const reader = stream.getReader()
  const parts: LanguageModelV3StreamPart[] = []
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    parts.push(value)
  }
  return parts
}

const cleanups: Array<() => Promise<void> | void> = []

afterEach(async () => {
  while (cleanups.length > 0) {
    const fn = cleanups.pop()!
    await fn()
  }
})

describe("ACP provider SDK", () => {
  test("hot-reload falls back to newly registered active registry after old registry is disposed", async () => {
    const cwd = "/tmp/opencode-pure-acp-hot-reload-test"
    const first = makeFakeRegistry(["agy"], async (agent, input) => ({
      agent,
      session: input.session,
      sessionId: "s-first",
      text: "from-first",
      stopReason: "end_turn",
      toolCalls: [],
      durationMs: 1,
    }))
    const second = makeFakeRegistry(["agy"], async (agent, input) => ({
      agent,
      session: input.session,
      sessionId: "s-second",
      text: "from-second",
      stopReason: "end_turn",
      toolCalls: [],
      durationMs: 1,
    }))

    registerActiveRegistry(cwd, first.registry)
    const sdk = createAcpProviderSdk(first.registry, { cwd })
    const model = sdk.languageModel("agy")

    // Simulate plugin reload: unregister/dispose old registry and register replacement.
    unregisterActiveRegistry(cwd, first.registry)
    await first.registry.dispose()
    registerActiveRegistry(cwd, second.registry)
    cleanups.push(async () => {
      unregisterActiveRegistry(cwd, second.registry)
      await second.registry.dispose()
    })

    const result = await model.doGenerate({
      prompt: [{ role: "user", content: [{ type: "text", text: "hello" }] }],
    })
    const textPart = result.content.find((part) => part.type === "text")
    expect(textPart?.type === "text" && textPart.text).toBe("from-second")
    expect(first.calls.length).toBe(0)
    expect(second.calls.length).toBe(1)
  })

  test("rejects unknown agent and unknown model instead of falling back to defaults", async () => {
    const fake = makeFakeRegistry(["opencode"], async (agent, input) => ({
      agent,
      session: input.session,
      sessionId: "s-1",
      text: "wrong-agent",
      stopReason: "end_turn",
      toolCalls: [],
      durationMs: 1,
    }))
    const runtime = fake.registry.resolve("opencode") as any
    Object.defineProperty(runtime, "models", {
      get: () => [{ value: "opencode/big-pickle", name: "Big Pickle" }],
    })

    const sdk = createAcpProviderSdk(fake.registry, { cwd: "/tmp" })

    await expect(
      sdk.languageModel("agy").doGenerate({
        prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
      }),
    ).rejects.toThrow('Unknown ACP agent "agy"')

    await expect(
      sdk.languageModel("agy").doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
      }),
    ).rejects.toThrow('Unknown ACP agent "agy"')

    await expect(
      sdk.languageModel("opencode::missing-model").doGenerate({
        prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
      }),
    ).rejects.toThrow('Unknown ACP model "missing-model"')

    expect(fake.calls.length).toBe(0)
  })

  test("auxiliary title request does not clobber primary session and turn 2 skips assistant echo", async () => {
    const fake = makeFakeRegistry(["agy"], async (agent, input) => ({
      agent,
      session: input.session,
      sessionId: `sid-${input.session}`,
      text: "reply",
      stopReason: "end_turn",
      toolCalls: [],
      durationMs: 1,
    }))

    const sdk = createAcpProviderSdk(fake.registry, { cwd: "/tmp" })
    const model = sdk.languageModel("agy")

    // Turn 1 (primary)
    await model.doGenerate({
      headers: { "x-acp-session": "ses_abc", "x-acp-kind": "primary" },
      prompt: [
        { role: "system", content: "You are helpful." },
        { role: "user", content: [{ type: "text", text: "First question" }] },
      ],
    })

    // Auxiliary title request sharing the same OpenCode sessionID
    await model.doGenerate({
      headers: { "x-acp-session": "ses_abc", "x-acp-kind": "title" },
      prompt: [
        { role: "system", content: "Generate a short title." },
        { role: "user", content: [{ type: "text", text: "First question" }] },
      ],
    })

    // Turn 2 (primary)
    await model.doGenerate({
      headers: { "x-acp-session": "ses_abc", "x-acp-kind": "primary" },
      prompt: [
        { role: "system", content: "You are helpful (updated timestamp)." },
        { role: "user", content: [{ type: "text", text: "First question" }] },
        { role: "assistant", content: [{ type: "text", text: "reply" }] },
        { role: "user", content: [{ type: "text", text: "Follow-up question" }] },
      ],
    })

    expect(fake.calls.length).toBe(3)
    // Turn 1: primary session
    expect(fake.calls[0]!.input.session).toBe("ses_abc")
    expect(fake.calls[0]!.input.newSession).toBe(true)
    // Title: separate ephemeral session that gets cleaned up
    expect(fake.calls[1]!.input.session).not.toBe("ses_abc")
    expect(fake.resets.some((r) => r.label === fake.calls[1]!.input.session)).toBe(true)
    // Turn 2: continues primary session without clobbering or echoing assistant reply
    expect(fake.calls[2]!.input.session).toBe("ses_abc")
    expect(fake.calls[2]!.input.newSession).toBe(false)
    expect(fake.calls[2]!.input.prompt).toContain("Follow-up question")
    expect(fake.calls[2]!.input.prompt).not.toContain("ASSISTANT:")
  })

  test("replays full conversation history if ACP agent restarted between turns", async () => {
    const fake = makeFakeRegistry(["agy"], async (agent, input) => ({
      agent,
      session: input.session,
      sessionId: "sid-1",
      text: "reply",
      stopReason: "end_turn",
      toolCalls: [],
      durationMs: 1,
    }))

    const sdk = createAcpProviderSdk(fake.registry, { cwd: "/tmp" })
    const model = sdk.languageModel("agy")

    await model.doGenerate({
      headers: { "x-acp-session": "ses_crash" },
      prompt: [
        { role: "system", content: "You are helpful." },
        { role: "user", content: [{ type: "text", text: "Remember the secret word: BANANA" }] },
      ],
    })

    // Simulate ACP agent process exiting and clearing its live sessions
    fake.liveSessions.get("agy")!.clear()

    await model.doGenerate({
      headers: { "x-acp-session": "ses_crash" },
      prompt: [
        { role: "system", content: "You are helpful." },
        { role: "user", content: [{ type: "text", text: "Remember the secret word: BANANA" }] },
        { role: "assistant", content: [{ type: "text", text: "reply" }] },
        { role: "user", content: [{ type: "text", text: "What was the secret word?" }] },
      ],
    })

    expect(fake.calls.length).toBe(2)
    expect(fake.calls[1]!.input.newSession).toBe(true)
    expect(fake.calls[1]!.input.prompt).toContain("BANANA")
    expect(fake.calls[1]!.input.prompt).toContain("What was the secret word?")
  })

  test("keeps simultaneous workspaces isolated via per-workspace SDK instances", async () => {
    const realmA = makeFakeRegistry(["agy"], async (agent, input) => ({
      agent,
      session: input.session,
      sessionId: "sid-a",
      text: `cwd:${input.cwd}`,
      stopReason: "end_turn",
      toolCalls: [],
      durationMs: 1,
    }))
    const realmB = makeFakeRegistry(["agy"], async (agent, input) => ({
      agent,
      session: input.session,
      sessionId: "sid-b",
      text: `cwd:${input.cwd}`,
      stopReason: "end_turn",
      toolCalls: [],
      durationMs: 1,
    }))

    const sdkA = createAcpProviderSdk(realmA.registry, { cwd: "/tmp/proj-a" })
    const sdkB = createAcpProviderSdk(realmB.registry, { cwd: "/tmp/proj-b" })

    const [resA, resB] = await Promise.all([
      sdkA.languageModel("agy").doGenerate({
        prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
      }),
      sdkB.languageModel("agy").doGenerate({
        prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
      }),
    ])

    const textA = resA.content.find((part) => part.type === "text")
    const textB = resB.content.find((part) => part.type === "text")
    expect(textA?.type === "text" && textA.text).toBe("cwd:/tmp/proj-a")
    expect(textB?.type === "text" && textB.text).toBe("cwd:/tmp/proj-b")
  })

  test("streams thought chunks as native reasoning parts and supports non-streaming reasoning", async () => {
    const fake = makeFakeRegistry(["agy"], async (agent, input) => {
      input.onEvent?.({ type: "thought", text: "thinking step 1. " })
      input.onEvent?.({ type: "thought", text: "thinking step 2." })
      input.onEvent?.({ type: "text", text: "final answer" })
      return {
        agent,
        session: input.session,
        sessionId: "sid-1",
        thought: "thinking step 1. thinking step 2.",
        text: "final answer",
        stopReason: "end_turn",
        toolCalls: [],
        durationMs: 1,
      }
    })

    const sdk = createAcpProviderSdk(fake.registry, { cwd: "/tmp" })
    const model = sdk.languageModel("agy")

    const { stream } = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "think" }] }],
    })
    const parts = await readAllParts(stream)

    const reasoning = parts
      .filter((part): part is Extract<LanguageModelV3StreamPart, { type: "reasoning-delta" }> => part.type === "reasoning-delta")
      .map((part) => part.delta)
      .join("")
    const text = parts
      .filter((part): part is Extract<LanguageModelV3StreamPart, { type: "text-delta" }> => part.type === "text-delta")
      .map((part) => part.delta)
      .join("")
    const finish = parts.find((part) => part.type === "finish")

    expect(reasoning).toBe("thinking step 1. thinking step 2.")
    expect(text).toBe("final answer")
    expect(finish?.type === "finish" && (finish.usage.outputTokens.reasoning ?? 0)).toBeGreaterThan(0)

    const gen = await model.doGenerate({
      prompt: [{ role: "user", content: [{ type: "text", text: "think" }] }],
    })
    const genReasoning = gen.content.find((part) => part.type === "reasoning")
    const genText = gen.content.find((part) => part.type === "text")
    expect(genReasoning?.type === "reasoning" && genReasoning.text).toBe("thinking step 1. thinking step 2.")
    expect(genText?.type === "text" && genText.text).toBe("final answer")
    expect(gen.usage.outputTokens.reasoning ?? 0).toBeGreaterThan(0)
  })

  test("forwards x-acp-thought-level, validates per-model levels, and skips for auxiliary requests", async () => {
    const fake = makeFakeRegistry(["agy"], async (agent, input) => ({
      agent,
      session: input.session,
      sessionId: "sid-1",
      text: `thinking:${input.thoughtLevel ?? "default"}`,
      stopReason: "end_turn",
      toolCalls: [],
      durationMs: 1,
    }))
    const runtime = fake.registry.resolve("agy") as any
    runtime.thoughtLevelsForModel = (model?: string) => {
      if (model === "no-think-model") return []
      if (model === "gemini-4-neon") {
        return [
          { value: "low", name: "Low" },
          { value: "xhigh", name: "Extra" },
        ]
      }
      return [
        { value: "low", name: "Low" },
        { value: "high", name: "High" },
      ]
    }
    runtime.hasProbedThoughtLevels = (model?: string) => model === "no-think-model" || model === "gemini-4-neon"

    const sdk = createAcpProviderSdk(fake.registry, { cwd: "/tmp" })
    const neonModel = sdk.languageModel("agy::gemini-4-neon")
    const noThinkModel = sdk.languageModel("agy::no-think-model")

    // Valid x-acp-thought-level header
    const res1 = await neonModel.doGenerate({
      headers: { "x-acp-thought-level": "xhigh" },
      prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
    })
    expect(res1.content.find((p) => p.type === "text")).toEqual({ type: "text", text: "thinking:xhigh" })

    // Invalid thought level for model -> rejects
    await expect(
      neonModel.doGenerate({
        headers: { "x-acp-thought-level": "bogus" },
        prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
      }),
    ).rejects.toThrow('Unknown ACP thinking level "bogus"')

    // Model probed with no thinking support -> rejects
    await expect(
      noThinkModel.doGenerate({
        headers: { "x-acp-thought-level": "low" },
        prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
      }),
    ).rejects.toThrow("does not support thinking levels")

    // Auxiliary title request ignores heavy thinking level
    const resAux = await neonModel.doGenerate({
      headers: { "x-acp-thought-level": "xhigh", "x-acp-kind": "title" },
      prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
    })
    expect(resAux.content.find((p) => p.type === "text")).toEqual({ type: "text", text: "thinking:default" })
  })

  test("maps standard ACP ToolCall kinds onto OpenCode TUI tool widgets", async () => {
    const fake = makeFakeRegistry(["agy"], async (agent, input) => {
      const updates: Array<Extract<Parameters<NonNullable<PromptInput["onEvent"]>>[0], { type: "tool" }>> = [
        { type: "tool", id: "t-exec", kind: "execute", title: "bun test", status: "completed", content: "ok" },
        {
          type: "tool",
          id: "t-read",
          kind: "read",
          title: "Read index.ts",
          status: "completed",
          locations: [{ path: "/tmp/index.ts", line: 10 }],
          content: "export {}",
        },
        {
          type: "tool",
          id: "t-edit",
          kind: "edit",
          title: "Edit index.ts",
          status: "completed",
          content: [{ type: "diff", path: "/tmp/index.ts", newText: "export {}" }],
        },
        {
          type: "tool",
          id: "t-fetch",
          kind: "fetch",
          title: "Fetch https://example.com/docs",
          status: "completed",
          content: "<html>",
        },
        {
          type: "tool",
          id: "t-search",
          kind: "search",
          title: "mapFinishReason",
          status: "completed",
          locations: [{ path: "/tmp/src" }],
          content: "provider.ts:890",
        },
        {
          type: "tool",
          id: "t-think",
          kind: "think",
          title: "Inspect codebase",
          status: "completed",
          content: "done",
        },
      ]
      for (const update of updates) input.onEvent?.(update)
      return {
        agent,
        session: input.session,
        sessionId: "sid-tools",
        text: "done",
        stopReason: "end_turn",
        toolCalls: updates.map((u) => ({ id: u.id, title: u.title, status: u.status, kind: u.kind })),
        durationMs: 1,
      }
    })

    const sdk = createAcpProviderSdk(fake.registry, { cwd: "/tmp" })
    const { stream } = await sdk.languageModel("agy").doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "run tools" }] }],
    })
    const parts = await readAllParts(stream)
    const calls = parts.filter((p): p is Extract<LanguageModelV3StreamPart, { type: "tool-call" }> => p.type === "tool-call")

    const byId = new Map(calls.map((c) => [c.toolCallId, { toolName: c.toolName, input: JSON.parse(c.input) }]))
    expect(byId.get("t-exec")).toEqual({ toolName: "shell", input: { command: "bun test" } })
    expect(byId.get("t-read")).toEqual({ toolName: "read", input: { path: "/tmp/index.ts", offset: 10 } })
    expect(byId.get("t-edit")).toEqual({ toolName: "edit", input: { path: "/tmp/index.ts" } })
    expect(byId.get("t-fetch")).toEqual({ toolName: "webfetch", input: { url: "https://example.com/docs" } })
    expect(byId.get("t-search")).toEqual({ toolName: "grep", input: { pattern: "mapFinishReason", path: "/tmp/src" } })
    expect(byId.get("t-think")).toEqual({ toolName: "subagent", input: { description: "Inspect codebase" } })
  })

  test("thoughtLevelConfigOption matches ACP thought_level category across agents", () => {
    const agyOpt = thoughtLevelConfigOption([
      { id: "model", name: "Model", category: "model", type: "select", currentValue: "gemini-4-neon", options: [] },
      { id: "thought_level", name: "Thinking Level", category: "thought_level", type: "select", currentValue: "high", options: [] },
    ])
    expect(agyOpt?.id).toBe("thought_level")

    const opencodeOpt = thoughtLevelConfigOption([
      { id: "model", name: "Model", category: "model", type: "select", currentValue: "opencode/big-pickle", options: [] },
      { id: "effort", name: "Effort", category: "thought_level", type: "select", currentValue: "default", options: [] },
    ])
    expect(opencodeOpt?.id).toBe("effort")
  })
})
