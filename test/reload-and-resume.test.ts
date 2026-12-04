import { afterEach, describe, expect, test } from "bun:test"
import { promises as fs } from "node:fs"
import { join } from "node:path"
import type { LanguageModelV3StreamPart } from "@ai-sdk/provider"
import { AgentRegistry } from "../src/agents"
import type { AcpConfig } from "../src/config"
import { createAcpProviderSdk, registerActiveRegistry, unregisterActiveRegistry } from "../src/provider"

const TMP_ROOT = "/private/var/folders/qd/f7dfz1rj2h35m5xrct_q8zch0000gn/T/opencode"

function tempPath(prefix: string): string {
  return join(TMP_ROOT, `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2)}.json`)
}

function makeConfig(
  command: string,
  args: string[],
  sessionStorePath: string,
  env: Record<string, string> = {},
): AcpConfig {
  return {
    agents: [
      {
        name: "agy",
        command,
        args,
        env,
        permission: "allow",
      },
    ],
    defaultAgent: "agy",
    timeout: 30_000,
    discoverModels: false,
    sessionTtlMs: 60_000,
    sessionStorePath,
    provider: { enabled: true, host: "127.0.0.1", port: 0 },
  }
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

function textFromParts(parts: LanguageModelV3StreamPart[]): string {
  return parts
    .filter((part): part is Extract<LanguageModelV3StreamPart, { type: "text-delta" }> => part.type === "text-delta")
    .map((part) => part.delta)
    .join("")
}

async function waitFor(predicate: () => boolean, timeoutMs = 3_000): Promise<void> {
  const deadline = Date.now() + timeoutMs
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error("Timed out waiting for condition")
    await new Promise((resolve) => setTimeout(resolve, 15))
  }
}

const cleanupFns: Array<() => Promise<void> | void> = []

afterEach(async () => {
  while (cleanupFns.length > 0) {
    const fn = cleanupFns.pop()!
    await fn()
  }
})

describe("ACP plugin reload drain & session resume", () => {
  test("drains in-flight stream across reload and resumes exact session via session/resume on next turn", async () => {
    const storePath = tempPath("acp-sessions-resume")
    const logPath = tempPath("acp-events-resume")
    const cwd = "/tmp"

    const fakeAgentScript = `
      const fs = require("node:fs");
      const readline = require("node:readline");
      const logPath = process.env.ACP_EVENT_LOG;
      const rl = readline.createInterface({ input: process.stdin });
      const write = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");
      const record = (entry) => fs.appendFileSync(logPath, JSON.stringify({ pid: process.pid, ...entry }) + "\\n");
      let seq = 0;

      rl.on("line", (line) => {
        if (!line.trim()) return;
        const msg = JSON.parse(line);
        if (msg.method === "initialize") {
          write({
            jsonrpc: "2.0",
            id: msg.id,
            result: {
              protocolVersion: 1,
              agentCapabilities: {
                loadSession: true,
                sessionCapabilities: { resume: {}, close: {} },
              },
              agentInfo: { name: "fake-resume-acp", version: "1.0" },
            },
          });
        } else if (msg.method === "session/new") {
          const sessionId = "sess-" + process.pid + "-" + (++seq);
          record({ method: "session/new", sessionId, cwd: msg.params.cwd });
          write({ jsonrpc: "2.0", id: msg.id, result: { sessionId } });
        } else if (msg.method === "session/resume") {
          record({ method: "session/resume", sessionId: msg.params.sessionId, cwd: msg.params.cwd });
          write({ jsonrpc: "2.0", id: msg.id, result: {} });
        } else if (msg.method === "session/prompt") {
          const text = (msg.params.prompt || []).map((b) => b.text || "").join("\\n");
          record({ method: "session/prompt", sessionId: msg.params.sessionId, text });
          if (text.includes("TURN_ONE")) {
            write({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: msg.params.sessionId,
                update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "part-1-" } },
              },
            });
            setTimeout(() => {
              write({
                jsonrpc: "2.0",
                method: "session/update",
                params: {
                  sessionId: msg.params.sessionId,
                  update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "part-2" } },
                },
              });
              write({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
            }, 150);
          } else {
            write({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: msg.params.sessionId,
                update: {
                  sessionUpdate: "agent_message_chunk",
                  content: { type: "text", text: "resumed:" + msg.params.sessionId },
                },
              },
            });
            write({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
          }
        } else if (msg.method === "session/close") {
          write({ jsonrpc: "2.0", id: msg.id, result: {} });
        }
      });
    `

    const config = makeConfig(process.execPath, ["-e", fakeAgentScript], storePath, { ACP_EVENT_LOG: logPath })
    const registry1 = new AgentRegistry(config)
    const registry2 = new AgentRegistry(config)
    cleanupFns.push(async () => {
      unregisterActiveRegistry(cwd, registry1)
      unregisterActiveRegistry(cwd, registry2)
      await registry1.dispose()
      await registry2.dispose()
      await fs.unlink(storePath).catch(() => {})
      await fs.unlink(logPath).catch(() => {})
    })

    registerActiveRegistry(cwd, registry1)
    const sdk1 = createAcpProviderSdk(registry1, { cwd })
    const sdk2 = createAcpProviderSdk(registry2, { cwd })

    // Start Turn 1 streaming
    const { stream: stream1 } = await sdk1.languageModel("agy").doStream({
      headers: { "x-acp-session": "ses_reload_1" },
      prompt: [
        { role: "system", content: "You are helpful." },
        { role: "user", content: [{ type: "text", text: "TURN_ONE remember secret BANANA" }] },
      ],
    })

    const reader1 = stream1.getReader()
    const turn1Parts: LanguageModelV3StreamPart[] = []

    // Read until first text chunk arrives, proving Turn 1 is actively mid-flight.
    while (true) {
      const { done, value } = await reader1.read()
      expect(done).toBe(false)
      turn1Parts.push(value!)
      if (value!.type === "text-delta" && value!.delta === "part-1-") break
    }

    // Trigger plugin reload mid-turn: drain registry1 and register registry2.
    unregisterActiveRegistry(cwd, registry1)
    await registry1.drain()
    registerActiveRegistry(cwd, registry2)

    expect(registry1.draining).toBe(true)
    expect(registry1.disposed).toBe(false)

    // Direct calls to draining runtime must be rejected immediately (so new turns route to registry2).
    await expect(
      registry1.resolve("agy").prompt({
        prompt: "should reject",
        session: "other",
        cwd,
        permission: async () => "allow",
      }),
    ).rejects.toThrow("has been disposed")

    // Finish reading Turn 1 — must complete seamlessly without interruption!
    while (true) {
      const { done, value } = await reader1.read()
      if (done) break
      turn1Parts.push(value)
    }

    expect(textFromParts(turn1Parts)).toBe("part-1-part-2")
    const finish1 = turn1Parts.find((part) => part.type === "finish")
    expect(finish1?.type === "finish" && finish1.finishReason.unified).toBe("stop")

    // Once Turn 1 finishes, registry1 disposes its old ACP connection automatically.
    await waitFor(() => registry1.disposed)
    expect(registry1.draining).toBe(false)

    // Turn 2 on the reloaded plugin instance (sdk2) resumes the exact same remote session!
    const { stream: stream2 } = await sdk2.languageModel("agy").doStream({
      headers: { "x-acp-session": "ses_reload_1" },
      prompt: [
        { role: "system", content: "You are helpful." },
        { role: "user", content: [{ type: "text", text: "TURN_ONE remember secret BANANA" }] },
        { role: "assistant", content: [{ type: "text", text: "part-1-part-2" }] },
        { role: "user", content: [{ type: "text", text: "TURN_TWO what was the secret?" }] },
      ],
    })
    const turn2Parts = await readAllParts(stream2)

    const events = (await fs.readFile(logPath, "utf8"))
      .trim()
      .split("\n")
      .map((line) => JSON.parse(line) as { pid: number; method: string; sessionId?: string; text?: string })

    const newCalls = events.filter((e) => e.method === "session/new")
    const resumeCalls = events.filter((e) => e.method === "session/resume")
    const promptCalls = events.filter((e) => e.method === "session/prompt")

    expect(newCalls.length).toBe(1)
    expect(resumeCalls.length).toBe(1)
    expect(resumeCalls[0]!.sessionId).toBe(newCalls[0]!.sessionId)
    expect(resumeCalls[0]!.pid).not.toBe(newCalls[0]!.pid)

    expect(promptCalls.length).toBe(2)
    expect(promptCalls[1]!.sessionId).toBe(newCalls[0]!.sessionId)
    expect(promptCalls[1]!.text).toContain("TURN_TWO")
    expect(promptCalls[1]!.text).not.toContain("TURN_ONE")
    expect(promptCalls[1]!.text).not.toContain("ASSISTANT:")
    expect(textFromParts(turn2Parts)).toBe(`resumed:${newCalls[0]!.sessionId}`)
  })

  test("falls back to session/load when agent advertises loadSession without session/resume", async () => {
    const storePath = tempPath("acp-sessions-load")
    const logPath = tempPath("acp-events-load")
    const cwd = "/tmp"

    const fakeAgentScript = `
      const fs = require("node:fs");
      const readline = require("node:readline");
      const logPath = process.env.ACP_EVENT_LOG;
      const rl = readline.createInterface({ input: process.stdin });
      const write = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");
      const record = (entry) => fs.appendFileSync(logPath, JSON.stringify(entry) + "\\n");

      rl.on("line", (line) => {
        if (!line.trim()) return;
        const msg = JSON.parse(line);
        if (msg.method === "initialize") {
          write({
            jsonrpc: "2.0",
            id: msg.id,
            result: {
              protocolVersion: 1,
              agentCapabilities: { loadSession: true },
              agentInfo: { name: "fake-load-acp", version: "1.0" },
            },
          });
        } else if (msg.method === "session/new") {
          record({ method: "session/new" });
          write({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "sess-load-42" } });
        } else if (msg.method === "session/load") {
          record({ method: "session/load", sessionId: msg.params.sessionId });
          // Replay old history during session/load; client must NOT leak this into Turn 2 output.
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: msg.params.sessionId,
              update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "OLD_REPLAY_IGNORED" } },
            },
          });
          write({ jsonrpc: "2.0", id: msg.id, result: {} });
        } else if (msg.method === "session/prompt") {
          const text = (msg.params.prompt || []).map((b) => b.text || "").join("\\n");
          record({ method: "session/prompt", sessionId: msg.params.sessionId, text });
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: msg.params.sessionId,
              update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "fresh-reply" } },
            },
          });
          write({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
        }
      });
    `

    const config = makeConfig(process.execPath, ["-e", fakeAgentScript], storePath, { ACP_EVENT_LOG: logPath })
    const registry1 = new AgentRegistry(config)
    const registry2 = new AgentRegistry(config)
    cleanupFns.push(async () => {
      await registry1.dispose()
      await registry2.dispose()
      await fs.unlink(storePath).catch(() => {})
      await fs.unlink(logPath).catch(() => {})
    })

    const sdk1 = createAcpProviderSdk(registry1, { cwd })
    await sdk1.languageModel("agy").doGenerate({
      headers: { "x-acp-session": "ses_load_test" },
      prompt: [{ role: "user", content: [{ type: "text", text: "first turn" }] }],
    })
    await registry1.dispose()

    const sdk2 = createAcpProviderSdk(registry2, { cwd })
    const { stream } = await sdk2.languageModel("agy").doStream({
      headers: { "x-acp-session": "ses_load_test" },
      prompt: [
        { role: "user", content: [{ type: "text", text: "first turn" }] },
        { role: "assistant", content: [{ type: "text", text: "fresh-reply" }] },
        { role: "user", content: [{ type: "text", text: "second turn" }] },
      ],
    })
    const parts = await readAllParts(stream)
    expect(textFromParts(parts)).toBe("fresh-reply")

    const events = (await fs.readFile(logPath, "utf8"))
      .trim()
      .split("\n")
      .map((line) => JSON.parse(line) as { method: string; sessionId?: string; text?: string })

    expect(events.filter((e) => e.method === "session/load")).toEqual([
      { method: "session/load", sessionId: "sess-load-42" },
    ])
    const prompts = events.filter((e) => e.method === "session/prompt")
    expect(prompts[1]!.text).toContain("second turn")
    expect(prompts[1]!.text).not.toContain("first turn")
  })

  test("falls back to session/new with full history replay when session/resume fails", async () => {
    const storePath = tempPath("acp-sessions-fallback")
    const logPath = tempPath("acp-events-fallback")
    const cwd = "/tmp"

    const fakeAgentScript = `
      const fs = require("node:fs");
      const readline = require("node:readline");
      const logPath = process.env.ACP_EVENT_LOG;
      const rl = readline.createInterface({ input: process.stdin });
      const write = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");
      const record = (entry) => fs.appendFileSync(logPath, JSON.stringify(entry) + "\\n");
      let seq = 0;

      rl.on("line", (line) => {
        if (!line.trim()) return;
        const msg = JSON.parse(line);
        if (msg.method === "initialize") {
          write({
            jsonrpc: "2.0",
            id: msg.id,
            result: {
              protocolVersion: 1,
              agentCapabilities: { sessionCapabilities: { resume: {} } },
              agentInfo: { name: "fake-expired-acp", version: "1.0" },
            },
          });
        } else if (msg.method === "session/new") {
          const sessionId = "fresh-" + process.pid + "-" + (++seq);
          record({ method: "session/new", sessionId });
          write({ jsonrpc: "2.0", id: msg.id, result: { sessionId } });
        } else if (msg.method === "session/resume") {
          record({ method: "session/resume", sessionId: msg.params.sessionId });
          write({
            jsonrpc: "2.0",
            id: msg.id,
            error: { code: -32002, message: "session expired" },
          });
        } else if (msg.method === "session/prompt") {
          const text = (msg.params.prompt || []).map((b) => b.text || "").join("\\n");
          record({ method: "session/prompt", sessionId: msg.params.sessionId, text });
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: msg.params.sessionId,
              update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } },
            },
          });
          write({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
        }
      });
    `

    const config = makeConfig(process.execPath, ["-e", fakeAgentScript], storePath, { ACP_EVENT_LOG: logPath })
    const registry1 = new AgentRegistry(config)
    const registry2 = new AgentRegistry(config)
    cleanupFns.push(async () => {
      await registry1.dispose()
      await registry2.dispose()
      await fs.unlink(storePath).catch(() => {})
      await fs.unlink(logPath).catch(() => {})
    })

    const sdk1 = createAcpProviderSdk(registry1, { cwd })
    await sdk1.languageModel("agy").doGenerate({
      headers: { "x-acp-session": "ses_fallback" },
      prompt: [
        { role: "system", content: "You are helpful." },
        { role: "user", content: [{ type: "text", text: "Remember MANGO" }] },
      ],
    })
    await registry1.dispose()

    const sdk2 = createAcpProviderSdk(registry2, { cwd })
    await sdk2.languageModel("agy").doGenerate({
      headers: { "x-acp-session": "ses_fallback" },
      prompt: [
        { role: "system", content: "You are helpful." },
        { role: "user", content: [{ type: "text", text: "Remember MANGO" }] },
        { role: "assistant", content: [{ type: "text", text: "ok" }] },
        { role: "user", content: [{ type: "text", text: "What fruit?" }] },
      ],
    })

    const events = (await fs.readFile(logPath, "utf8"))
      .trim()
      .split("\n")
      .map((line) => JSON.parse(line) as { method: string; sessionId?: string; text?: string })

    expect(events.filter((e) => e.method === "session/resume").length).toBe(1)
    expect(events.filter((e) => e.method === "session/new").length).toBe(2)

    const prompts = events.filter((e) => e.method === "session/prompt")
    expect(prompts.length).toBe(2)
    // Because resume failed and fell back to session/new, Turn 2 receives the full conversation replay!
    expect(prompts[1]!.text).toContain("Remember MANGO")
    expect(prompts[1]!.text).toContain("What fruit?")
  })

  test("idle drain disposes immediately and reset clears persisted session", async () => {
    const storePath = tempPath("acp-sessions-reset")
    const cwd = "/tmp"

    const config = makeConfig("true", [], storePath)
    const registry = new AgentRegistry(config)
    cleanupFns.push(async () => {
      await registry.dispose()
      await fs.unlink(storePath).catch(() => {})
    })

    await registry.sessionStore.setSession(JSON.stringify(["agy", "true", [], "ses_reset"]), {
      sessionId: "saved-1",
      cwd,
      turns: 1,
      createdAt: new Date().toISOString(),
    })

    expect(await registry.resolve("agy").hasPersistedSession("ses_reset", cwd)).toBe(true)
    expect(await registry.resolve("agy").reset("ses_reset")).toBe(true)
    expect(await registry.resolve("agy").hasPersistedSession("ses_reset", cwd)).toBe(false)

    await registry.drain()
    expect(registry.disposed).toBe(true)
    expect(registry.draining).toBe(false)
  })
})
