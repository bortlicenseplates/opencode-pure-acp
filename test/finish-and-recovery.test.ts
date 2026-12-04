import { describe, expect, test } from "bun:test"
import type { LanguageModelV3StreamPart } from "@ai-sdk/provider"
import { AcpAbortError, AcpRpcError, AcpTimeoutError } from "../src/acp/protocol"
import { AgentRegistry, type PromptInput, type PromptOutcome } from "../src/agents"
import type { AcpConfig } from "../src/config"
import { createAcpProviderSdk } from "../src/provider"

function makeConfig(overrides?: Partial<AcpConfig["agents"][number]>): AcpConfig {
  return {
    agents: [
      {
        name: "agy",
        command: "true",
        args: [],
        env: {},
        permission: "allow",
        ...overrides,
      },
    ],
    defaultAgent: "agy",
    timeout: 30_000,
    discoverModels: false,
    provider: { enabled: true, host: "127.0.0.1", port: 0 },
  }
}

function makeFakeRegistry(handler: (input: PromptInput) => Promise<PromptOutcome>) {
  const registry = new AgentRegistry(makeConfig())
  const runtime = registry.resolve("agy") as any
  const liveSessions = new Set<string>()
  runtime.hasSession = (label: string) => liveSessions.has(label)
  runtime.reset = async (label: string) => liveSessions.delete(label)
  runtime.prompt = async (input: PromptInput) => {
    liveSessions.add(input.session)
    return handler(input)
  }
  return { registry, runtime, liveSessions }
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

describe("ACP unknown finish reason & crash handling", () => {
  test("maps unknown/empty/non-standard stopReason to unified stop in doStream and doGenerate", async () => {
    for (const badReason of ["unknown", "other", "error", "weird_vendor_reason", "", undefined as unknown as string]) {
      const { registry } = makeFakeRegistry(async (input) => ({
        agent: "agy",
        session: input.session,
        sessionId: "sid-1",
        text: "hello",
        stopReason: badReason,
        toolCalls: [],
        durationMs: 1,
      }))

      const sdk = createAcpProviderSdk(registry, { cwd: "/tmp" })
      const model = sdk.languageModel("agy")

      const streamResult = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
      })
      const parts = await readAllParts(streamResult.stream)
      const finish = parts.find((part) => part.type === "finish")
      expect(finish).toBeDefined()
      expect(finish?.type === "finish" && finish.finishReason.unified).toBe("stop")

      const genResult = await model.doGenerate({
        prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
      })
      expect(genResult.finishReason.unified).toBe("stop")
    }
  })

  test("handles AcpAbortError, AcpRpcError, AcpTimeoutError, and generic errors in doStream without crashing", async () => {
    const errors = [
      new AcpAbortError("ACP agent exited: code=1"),
      new AcpRpcError({ code: -32603, message: "unknown finish reason" }),
      new AcpTimeoutError("session/prompt timed out"),
      new Error("ACP connection is closed"),
    ]

    for (const err of errors) {
      const { registry } = makeFakeRegistry(async (input) => {
        input.onEvent?.({ type: "text", text: "partial output" })
        input.onEvent?.({ type: "tool", id: "t-1", title: "Read file", status: "in_progress", kind: "read", rawInput: { path: "/tmp/a" } })
        throw err
      })

      const sdk = createAcpProviderSdk(registry, { cwd: "/tmp" })
      const model = sdk.languageModel("agy")

      const { stream } = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
      })
      const parts = await readAllParts(stream)

      expect(parts.some((part) => part.type === "error")).toBe(false)
      expect(parts.some((part) => part.type === "tool-result" && part.toolCallId === "t-1")).toBe(true)
      const finish = parts.find((part) => part.type === "finish")
      expect(finish).toBeDefined()
      expect(finish?.type === "finish" && finish.finishReason.unified).toBe("stop")
    }
  })

  test("handles runtime errors cleanly in doGenerate without throwing", async () => {
    const { registry } = makeFakeRegistry(async () => {
      throw new AcpAbortError("ACP agent exited: signal=SIGTERM")
    })

    const sdk = createAcpProviderSdk(registry, { cwd: "/tmp" })
    const model = sdk.languageModel("agy")
    const result = await model.doGenerate({
      prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
    })
    expect(result.finishReason.unified).toBe("stop")
    expect(result.content.some((item) => item.type === "text" && item.text.includes("ACP disconnected"))).toBe(true)
  })

  test("AgentRuntime recovers after ACP server crashes mid-turn and completes subsequent turns", async () => {
    // Fake ACP server script: crashes on first session/prompt after emitting nothing,
    // then on respawn handles initialize + session/new + session/prompt cleanly.
    const markerPath = `/private/var/folders/qd/f7dfz1rj2h35m5xrct_q8zch0000gn/T/opencode/acp-recovery-${Date.now()}-${Math.random().toString(36).slice(2)}.flag`
    const fakeAgentScript = `
      const fs = require("node:fs");
      const readline = require("node:readline");
      const marker = process.env.ACP_TEST_MARKER;
      const rl = readline.createInterface({ input: process.stdin });
      let sessionCount = 0;
      const write = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");
      rl.on("line", (line) => {
        if (!line.trim()) return;
        const msg = JSON.parse(line);
        if (msg.method === "initialize") {
          write({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentInfo: { name: "fake-acp", version: "1.0" } } });
        } else if (msg.method === "session/new") {
          sessionCount++;
          write({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "sess-" + process.pid + "-" + sessionCount } });
        } else if (msg.method === "session/prompt") {
          if (!fs.existsSync(marker)) {
            fs.writeFileSync(marker, "crashed-once");
            process.exit(1);
          }
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: msg.params.sessionId,
              update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "recovered-ok" } },
            },
          });
          write({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "weird_unknown_reason" } });
        } else if (msg.method === "session/close") {
          write({ jsonrpc: "2.0", id: msg.id, result: null });
        }
      });
    `

    const registry = new AgentRegistry(
      makeConfig({
        command: process.execPath,
        args: ["-e", fakeAgentScript],
        env: { ACP_TEST_MARKER: markerPath },
      }),
    )

    try {
      const sdk = createAcpProviderSdk(registry, { cwd: "/tmp" })
      const model = sdk.languageModel("agy")

      const { stream } = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "hello" }] }],
      })
      const parts = await readAllParts(stream)
      const text = parts
        .filter((part): part is Extract<LanguageModelV3StreamPart, { type: "text-delta" }> => part.type === "text-delta")
        .map((part) => part.delta)
        .join("")
      const finish = parts.find((part) => part.type === "finish")

      expect(text).toBe("recovered-ok")
      expect(finish).toBeDefined()
      expect(finish?.type === "finish" && finish.finishReason.unified).toBe("stop")
    } finally {
      await registry.dispose()
      await Bun.file(markerPath).delete().catch(() => {})
    }
  })

  test("SDK connection handles standard ToolCall updates, client callbacks, and unknown notifications cleanly", async () => {
    const tmpFile = `/private/var/folders/qd/f7dfz1rj2h35m5xrct_q8zch0000gn/T/opencode/acp-read-${Date.now()}.txt`
    await Bun.write(tmpFile, "line1\nline2\nline3")

    const fakeAgentScript = `
      const readline = require("node:readline");
      const rl = readline.createInterface({ input: process.stdin });
      const write = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");
      let pendingPrompt = null;
      rl.on("line", (line) => {
        if (!line.trim()) return;
        const msg = JSON.parse(line);
        if (msg.method === "initialize") {
          write({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentInfo: { name: "fake-sdk-acp", version: "1.0" } } });
        } else if (msg.method === "session/new") {
          write({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "sess-sdk-1" } });
        } else if (msg.method === "session/prompt") {
          pendingPrompt = { id: msg.id, sessionId: msg.params.sessionId };
          // Unknown extension notification + unknown sessionUpdate variant must not crash connection
          write({ jsonrpc: "2.0", method: "_custom/ping", params: { ok: true } });
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: { sessionId: pendingPrompt.sessionId, update: { sessionUpdate: "future_unknown_update", foo: 1 } },
          });
          // Standard ACP ToolCall with kind + locations + content
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: pendingPrompt.sessionId,
              update: {
                sessionUpdate: "tool_call",
                toolCallId: "tc-read-1",
                title: "Read test file",
                kind: "read",
                status: "in_progress",
                locations: [{ path: ${JSON.stringify(tmpFile)}, line: 2 }],
              },
            },
          });
          // Agent invokes client fs/read_text_file callback
          write({
            jsonrpc: "2.0",
            id: "cb-read-1",
            method: "fs/read_text_file",
            params: { sessionId: pendingPrompt.sessionId, path: ${JSON.stringify(tmpFile)}, line: 2, limit: 1 },
          });
        } else if (msg.id === "cb-read-1" && pendingPrompt) {
          const content = msg.result?.content ?? "";
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: pendingPrompt.sessionId,
              update: {
                sessionUpdate: "tool_call_update",
                toolCallId: "tc-read-1",
                status: "completed",
                content: [{ type: "content", content: { type: "text", text: content } }],
              },
            },
          });
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: pendingPrompt.sessionId,
              update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "read:" + content } },
            },
          });
          write({ jsonrpc: "2.0", id: pendingPrompt.id, result: { stopReason: "end_turn" } });
          pendingPrompt = null;
        } else if (msg.method === "session/close") {
          write({ jsonrpc: "2.0", id: msg.id, result: {} });
        }
      });
    `

    const registry = new AgentRegistry(
      makeConfig({
        command: process.execPath,
        args: ["-e", fakeAgentScript],
      }),
    )

    try {
      const sdk = createAcpProviderSdk(registry, { cwd: "/tmp" })
      const model = sdk.languageModel("agy")

      const { stream } = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "read line 2" }] }],
      })
      const parts = await readAllParts(stream)

      const toolCall = parts.find((part) => part.type === "tool-call")
      expect(toolCall?.type === "tool-call" && toolCall.toolName).toBe("read")
      expect(toolCall?.type === "tool-call" && JSON.parse(toolCall.input)).toEqual({ path: tmpFile, offset: 2 })

      const toolResult = parts.find((part) => part.type === "tool-result")
      expect(toolResult?.type === "tool-result" && toolResult.result).toBe("line2")

      const text = parts
        .filter((part): part is Extract<LanguageModelV3StreamPart, { type: "text-delta" }> => part.type === "text-delta")
        .map((part) => part.delta)
        .join("")
      expect(text).toBe("read:line2")

      const finish = parts.find((part) => part.type === "finish")
      expect(finish?.type === "finish" && finish.finishReason.unified).toBe("stop")
    } finally {
      await registry.dispose()
      await Bun.file(tmpFile).delete().catch(() => {})
    }
  })
})
