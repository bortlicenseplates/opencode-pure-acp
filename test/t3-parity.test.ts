import { afterEach, describe, expect, test } from "bun:test"
import { promises as fs } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import type { LanguageModelV3Message, LanguageModelV3StreamPart } from "@ai-sdk/provider"
import { AgentRegistry } from "../src/agents"
import type { AcpConfig } from "../src/config"
import {
  answerToPermissionOutcome,
  answersToElicitationResponse,
  extractPermissionSecurityWarnings,
  isUserInputPermissionRequest,
  translateElicitationForm,
  translatePermissionQuestion,
} from "../src/elicitation"
import { ACP_UNSOLICITED_WAKE_TEXT, composePrompt, createAcpProviderSdk } from "../src/provider"

const tempDirs: string[] = []

afterEach(async () => {
  for (const dir of tempDirs.splice(0)) {
    await fs.rm(dir, { recursive: true, force: true }).catch(() => {})
  }
})

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await fs.mkdtemp(join(tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

function makeFakeAgentConfig(
  script: string,
  overrides?: Partial<AcpConfig["agents"][number]>,
  configOverrides?: Partial<AcpConfig>,
): AcpConfig {
  return {
    agents: [
      {
        name: "fake",
        command: process.execPath,
        args: ["-e", script],
        env: {},
        permission: "allow",
        ...overrides,
      },
    ],
    defaultAgent: "fake",
    timeout: 15_000,
    maxTimeout: 0,
    discoverModels: false,
    modelCacheTtlMs: 0,
    sessionTtlMs: 0,
    skills: false,
    commands: true,
    elicitation: true,
    unsolicitedWake: true,
    maxSessions: 20,
    maxReplayChars: 48_000,
    provider: { enabled: true, port: 4317, host: "127.0.0.1" },
    ...configOverrides,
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

describe("T3 Code feature parity (pure ACP, no MCP)", () => {
  test("elicitation folds companion *_other fields, sorts qN numerically, and routes custom answers", () => {
    const translated = translateElicitationForm({
      sessionId: "ses-1",
      mode: "form",
      message: "3 questions",
      requestedSchema: {
        type: "object",
        properties: {
          q1: {
            type: "string",
            title: "Which package manager?",
            enum: ["bun", "npm"],
          },
          q1_other: {
            type: "string",
            title: "Other",
          },
          q10: {
            type: "string",
            title: "Deploy target?",
            enum: ["prod", "staging"],
          },
          q2: {
            type: "array",
            title: "Which checks should run?",
            items: { enum: ["lint", "test"] },
          },
          q2_other: {
            type: "string",
            title: "Other",
          },
        },
        required: ["q1"],
      },
    })

    expect(translated).toBeDefined()
    expect(translated!.fields.map((f) => f.key)).toEqual(["q1", "q2", "q10"])
    expect(translated!.questions.map((q) => q.header)).toEqual(["Question 1", "Question 2", "Question 3"])
    expect(translated!.questions[0]!.question).toBe("Which package manager?")

    const response = answersToElicitationResponse(translated!, [
      ["pnpm"], // custom answer -> routed to q1_other
      ["lint", "typecheck"], // known + custom -> q2 + q2_other
      ["prod"],
    ])
    expect(response).toEqual({
      action: "accept",
      content: {
        q1_other: "pnpm",
        q2: ["lint"],
        q2_other: "typecheck",
        q10: "prod",
      },
    })
  })

  test("permission-based user questions (interaction_*) and security warnings are detected and translated", () => {
    const userQuestionRequest = {
      sessionId: "ses-1",
      toolCall: { toolCallId: "interaction_choice_42", title: "Pick deployment strategy" },
      options: [
        { optionId: "canary", name: "Canary rollout", kind: "allow_once" as const },
        { optionId: "bluegreen", name: "Blue/green swap", kind: "allow_once" as const },
      ],
    }

    expect(isUserInputPermissionRequest(userQuestionRequest)).toBe(true)
    const translated = translatePermissionQuestion(userQuestionRequest)
    expect(translated).toBeDefined()
    expect(translated!.prompt.question).toBe("Pick deployment strategy")
    expect(translated!.prompt.options.map((o) => o.label)).toEqual(["Canary rollout", "Blue/green swap"])
    expect(answerToPermissionOutcome(translated!, [["Blue/green swap"]])).toEqual({ optionId: "bluegreen" })

    const approvalWithWarning = {
      sessionId: "ses-1",
      toolCall: { toolCallId: "call_shell_1", title: "Run rm -rf" },
      options: [
        {
          optionId: "always",
          name: "Allow always",
          kind: "allow_always" as const,
          _meta: {
            "agy.security.warning": {
              title: "High risk",
              message: "Allows all shell commands in this thread without asking.",
            },
          },
        },
        { optionId: "deny", name: "Deny", kind: "reject_once" as const },
      ],
    }
    expect(isUserInputPermissionRequest(approvalWithWarning)).toBe(false)
    expect(extractPermissionSecurityWarnings(approvalWithWarning)).toEqual([
      "Allows all shell commands in this thread without asking.",
    ])
  })

  test("composePrompt windows long replayed conversations without truncating the latest user turn", () => {
    const messages: LanguageModelV3Message[] = [
      { role: "system", content: "SYSTEM ".repeat(500) },
      { role: "user", content: [{ type: "text", text: "Turn 1 " + "a".repeat(2_000) }] },
      { role: "assistant", content: [{ type: "text", text: "Reply 1 " + "b".repeat(2_000) }] },
      { role: "user", content: [{ type: "text", text: "Turn 2 " + "c".repeat(2_000) }] },
      { role: "assistant", content: [{ type: "text", text: "Reply 2 " + "d".repeat(2_000) }] },
      { role: "user", content: [{ type: "text", text: "LATEST_CRITICAL_QUESTION" }] },
    ]

    const windowed = composePrompt(messages, 4_000)
    expect(windowed.length).toBeLessThanOrEqual(4_200)
    expect(windowed).toContain("LATEST_CRITICAL_QUESTION")
    expect(windowed).toContain("omitted to fit ACP replay limit")
  })

  test("unsolicited background subagent updates wake OpenCode and stream without sending a redundant prompt", async () => {
    const cwd = await makeTempDir("acp-unsolicited-")
    const fakeAgentScript = `
      const readline = require("node:readline");
      const rl = readline.createInterface({ input: process.stdin });
      const write = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");
      let promptCount = 0;
      rl.on("line", (line) => {
        if (!line.trim()) return;
        const msg = JSON.parse(line);
        if (msg.method === "initialize") {
          write({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentCapabilities: {} } });
        } else if (msg.method === "session/new") {
          write({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "ses-bg-1" } });
        } else if (msg.method === "session/prompt") {
          promptCount++;
          if (promptCount === 1) {
            write({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: "ses-bg-1",
                update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Launched subagent." } }
              }
            });
            write({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
            // Simulate background subagent waking up 40ms after turn 1 settled.
            setTimeout(() => {
              write({
                jsonrpc: "2.0",
                method: "session/update",
                params: {
                  sessionId: "ses-bg-1",
                  update: {
                    sessionUpdate: "agent_message_chunk",
                    content: { type: "text", text: "Subagent finished: 42 tests passed." }
                  }
                }
              });
              write({
                jsonrpc: "2.0",
                method: "session/update",
                params: {
                  sessionId: "ses-bg-1",
                  update: { sessionUpdate: "usage_update", used: 120, size: 200000 }
                }
              });
            }, 40);
          } else {
            write({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: "ses-bg-1",
                update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "prompt#" + promptCount } }
              }
            });
            write({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
          }
        }
      });
    `

    const wokeSessions: string[] = []
    let resolveWake!: () => void
    const wakePromise = new Promise<void>((resolve) => {
      resolveWake = resolve
    })

    const registry = new AgentRegistry(makeFakeAgentConfig(fakeAgentScript), undefined, {
      onUnsolicitedUpdate: (_agent, label) => {
        wokeSessions.push(label)
        resolveWake()
      },
    })
    const sdk = createAcpProviderSdk(registry, { cwd })
    const model = sdk.languageModel("fake")

    try {
      // Turn 1: launches background subagent and finishes.
      const res1 = await model.doStream({
        headers: { "x-acp-session": "oc-session-1" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Run tests in background" }] }],
      })
      const parts1 = await readAllParts(res1.stream)
      const text1 = parts1
        .filter((p): p is Extract<LanguageModelV3StreamPart, { type: "text-delta" }> => p.type === "text-delta")
        .map((p) => p.delta)
        .join("")
      expect(text1).toBe("Launched subagent.")

      // Wait for unsolicited wakeup from background subagent.
      await wakePromise
      expect(wokeSessions).toEqual(["oc-session-1"])

      // Turn 2: OpenCode synthetic wake turn streams the unsolicited update WITHOUT sending a prompt to the ACP server.
      const resWake = await model.doStream({
        headers: { "x-acp-session": "oc-session-1" },
        prompt: [
          { role: "user", content: [{ type: "text", text: "Run tests in background" }] },
          { role: "assistant", content: [{ type: "text", text: "Launched subagent." }] },
          { role: "user", content: [{ type: "text", text: ACP_UNSOLICITED_WAKE_TEXT }] },
        ],
      })
      const wakeParts = await readAllParts(resWake.stream)
      const wakeText = wakeParts
        .filter((p): p is Extract<LanguageModelV3StreamPart, { type: "text-delta" }> => p.type === "text-delta")
        .map((p) => p.delta)
        .join("")
      expect(wakeText).toBe("Subagent finished: 42 tests passed.")

      // Turn 3: next real user message should be prompt#2 on the ACP server (proving wake sent no dummy prompt).
      const res3 = await model.doStream({
        headers: { "x-acp-session": "oc-session-1" },
        prompt: [
          { role: "user", content: [{ type: "text", text: "Run tests in background" }] },
          { role: "assistant", content: [{ type: "text", text: "Launched subagent." }] },
          { role: "user", content: [{ type: "text", text: ACP_UNSOLICITED_WAKE_TEXT }] },
          { role: "assistant", content: [{ type: "text", text: "Subagent finished: 42 tests passed." }] },
          { role: "user", content: [{ type: "text", text: "Great, thanks!" }] },
        ],
      })
      const parts3 = await readAllParts(res3.stream)
      const text3 = parts3
        .filter((p): p is Extract<LanguageModelV3StreamPart, { type: "text-delta" }> => p.type === "text-delta")
        .map((p) => p.delta)
        .join("")
      expect(text3).toBe("prompt#2")
    } finally {
      await registry.dispose()
    }
  })

  test("mid-turn steering sends concurrent prompt without cancelling, and inactivity timer pauses during user waits", async () => {
    const cwd = await makeTempDir("acp-steer-pause-")
    const fakeAgentScript = `
      const readline = require("node:readline");
      const rl = readline.createInterface({ input: process.stdin });
      const write = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");
      let firstPromptId = null;
      let cancelCount = 0;
      let permQuestionOutcome = null;
      rl.on("line", (line) => {
        if (!line.trim()) return;
        const msg = JSON.parse(line);
        if (msg.method === "initialize") {
          write({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentCapabilities: {} } });
        } else if (msg.method === "session/new") {
          write({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "ses-steer" } });
        } else if (msg.method === "session/cancel") {
          cancelCount++;
        } else if (msg.method === "session/prompt") {
          const text = msg.params.prompt[0]?.text || "";
          if (text.includes("slow-ask")) {
            firstPromptId = msg.id;
            write({
              jsonrpc: "2.0",
              id: 700,
              method: "session/request_permission",
              params: {
                sessionId: "ses-steer",
                toolCall: { toolCallId: "interaction_env", title: "Pick env" },
                options: [
                  { optionId: "dev", name: "Development", kind: "allow_once" },
                  { optionId: "prod", name: "Production", kind: "allow_once" }
                ]
              }
            });
          } else if (text.includes("steer-now")) {
            // Concurrent steer arrived while turn 1 is still open!
            write({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: "ses-steer",
                update: {
                  sessionUpdate: "agent_message_chunk",
                  content: { type: "text", text: "steered(cancel=" + cancelCount + ")" }
                }
              }
            });
            write({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
          }
        } else if (msg.id === 700) {
          permQuestionOutcome = msg.result?.outcome?.optionId || "none";
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "ses-steer",
              update: {
                sessionUpdate: "agent_message_chunk",
                content: { type: "text", text: "chosen=" + permQuestionOutcome + ",cancel=" + cancelCount }
              }
            }
          });
          write({ jsonrpc: "2.0", id: firstPromptId, result: { stopReason: "end_turn" } });
        }
      });
    `

    // Tiny idle timeout (80ms) — permission wait takes 160ms, proving idle timer pauses during human wait!
    const registry = new AgentRegistry(
      makeFakeAgentConfig(fakeAgentScript, {}, { timeout: 80 }),
    )
    const runtime = registry.resolve("fake")

    try {
      let releaseQuestion!: () => void
      const questionStarted = new Promise<void>((resolve) => {
        releaseQuestion = resolve
      })

      const turn1Promise = runtime.prompt({
        prompt: "slow-ask",
        session: "s1",
        cwd,
        permission: async (request) => {
          expect(isUserInputPermissionRequest(request)).toBe(true)
          releaseQuestion()
          await new Promise((r) => setTimeout(r, 160))
          return { optionId: "prod" }
        },
      })

      await questionStarted
      // Send a steer while turn 1 is active — should run concurrently with zero session/cancel!
      const steerOutcome = await runtime.prompt({
        prompt: "steer-now",
        session: "s1",
        cwd,
        steer: true,
        permission: async () => "allow",
      })
      const turn1Outcome = await turn1Promise

      expect(steerOutcome.text).toContain("steered(cancel=0)")
      expect(turn1Outcome.text).toContain("chosen=prod,cancel=0")
    } finally {
      await registry.dispose()
    }
  })

  test("subagent/swarm classification, update_steps checklist, diff preview, and terminal output rendering", async () => {
    const cwd = await makeTempDir("acp-widgets-")
    const fakeAgentScript = `
      const readline = require("node:readline");
      const rl = readline.createInterface({ input: process.stdin });
      const write = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");
      let promptId = null;
      let createdTermId = null;
      rl.on("line", (line) => {
        if (!line.trim()) return;
        const msg = JSON.parse(line);
        if (msg.method === "initialize") {
          write({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentCapabilities: {} } });
        } else if (msg.method === "session/new") {
          write({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "ses-ui" } });
        } else if (msg.method === "session/prompt") {
          promptId = msg.id;
          // Create a real client terminal so we can test embedded terminal output rendering.
          write({
            jsonrpc: "2.0",
            id: 901,
            method: "terminal/create",
            params: { sessionId: "ses-ui", command: process.execPath, args: ["-e", "console.log('hello-from-term')"] }
          });
        } else if (msg.id === 901) {
          createdTermId = msg.result.terminalId;
          write({ jsonrpc: "2.0", id: 902, method: "terminal/wait_for_exit", params: { sessionId: "ses-ui", terminalId: createdTermId } });
        } else if (msg.id === 902) {
          write({ jsonrpc: "2.0", id: 903, method: "terminal/release", params: { sessionId: "ses-ui", terminalId: createdTermId } });
        } else if (msg.id === 903) {
          // 1. Native invoke_subagent
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "ses-ui",
              update: {
                sessionUpdate: "tool_call",
                toolCallId: "tc-sub",
                title: "invoke_subagent",
                kind: "other",
                status: "completed",
                rawInput: { Role: "Codebase Researcher", Prompt: "Find auth handlers", Model: "flash" },
                rawOutput: "Found 3 handlers"
              }
            }
          });
          // 2. Native swarm add
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "ses-ui",
              update: {
                sessionUpdate: "tool_call",
                toolCallId: "tc-swarm",
                title: "swarm",
                kind: "other",
                status: "completed",
                rawInput: { action: "add", name: "reviewer", brief: "Audit PR diff" },
                rawOutput: "Spawned @reviewer"
              }
            }
          });
          // 3. update_steps checklist
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "ses-ui",
              update: {
                sessionUpdate: "tool_call",
                toolCallId: "tc-steps",
                title: "update_steps",
                kind: "other",
                status: "completed",
                rawInput: {
                  steps: [
                    { title: "Inspect logs", status: "done" },
                    { title: "Patch bug", status: "in_progress" }
                  ]
                }
              }
            }
          });
          // 4. Diff content block
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "ses-ui",
              update: {
                sessionUpdate: "tool_call",
                toolCallId: "tc-diff",
                title: "Edit app.ts",
                kind: "edit",
                status: "completed",
                content: [{ type: "diff", path: "/app.ts", oldText: "const a = 1\\nconst b = 2", newText: "const a = 1\\nconst b = 3" }]
              }
            }
          });
          // 5. Embedded terminal content block (after release!)
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "ses-ui",
              update: {
                sessionUpdate: "tool_call",
                toolCallId: "tc-term",
                title: "Run check",
                kind: "execute",
                status: "completed",
                content: [{ type: "terminal", terminalId: createdTermId }]
              }
            }
          });
          write({ jsonrpc: "2.0", id: promptId, result: { stopReason: "end_turn" } });
        }
      });
    `

    const registry = new AgentRegistry(makeFakeAgentConfig(fakeAgentScript))
    const sdk = createAcpProviderSdk(registry, { cwd })
    const model = sdk.languageModel("fake")

    try {
      const { stream } = await model.doStream({
        headers: { "x-acp-session": "oc-ui" },
        prompt: [{ role: "user", content: [{ type: "text", text: "demo" }] }],
      })
      const parts = await readAllParts(stream)
      const calls = parts.filter((p): p is Extract<LanguageModelV3StreamPart, { type: "tool-call" }> => p.type === "tool-call")
      const results = parts.filter((p): p is Extract<LanguageModelV3StreamPart, { type: "tool-result" }> => p.type === "tool-result")

      expect(calls.find((c) => c.toolCallId === "tc-sub")?.toolName).toBe("subagent")
      expect(calls.find((c) => c.toolCallId === "tc-swarm")?.toolName).toBe("subagent")
      expect(calls.find((c) => c.toolCallId === "tc-steps")?.toolName).toBe("todowrite")

      const stepsResult = String(results.find((r) => r.toolCallId === "tc-steps")?.result)
      expect(stepsResult).toContain("[x] Inspect logs")
      expect(stepsResult).toContain("[~] Patch bug")

      const diffResult = String(results.find((r) => r.toolCallId === "tc-diff")?.result)
      expect(diffResult).toContain("- const b = 2")
      expect(diffResult).toContain("+ const b = 3")

      const termResult = String(results.find((r) => r.toolCallId === "tc-term")?.result)
      expect(termResult).toContain("hello-from-term")
      expect(termResult).toContain("exit code 0")
    } finally {
      await registry.dispose()
    }
  })

  test("mode switching, audio/document attachments, FS root sandboxing, and LRU session eviction work end-to-end", async () => {
    const cwd = await makeTempDir("acp-sandbox-")
    const outsideDir = await makeTempDir("acp-outside-")
    const insideFile = join(cwd, "allowed.txt")
    const outsideFile = join(outsideDir, "secret.txt")
    await fs.writeFile(insideFile, "inside-ok", "utf8")
    await fs.writeFile(outsideFile, "outside-secret", "utf8")

    const fakeAgentScript = `
      const readline = require("node:readline");
      const rl = readline.createInterface({ input: process.stdin });
      const write = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");
      let seq = 0;
      let closedSessions = [];
      let currentMode = "code";
      let pendingPromptId = null;
      let pendingSessionId = null;
      let fsResults = {};
      rl.on("line", (line) => {
        if (!line.trim()) return;
        const msg = JSON.parse(line);
        if (msg.method === "initialize") {
          write({
            jsonrpc: "2.0",
            id: msg.id,
            result: {
              protocolVersion: 1,
              agentCapabilities: { promptCapabilities: { image: true, audio: true, embeddedContext: true } }
            }
          });
        } else if (msg.method === "session/new") {
          const sid = "ses-" + (++seq);
          write({
            jsonrpc: "2.0",
            id: msg.id,
            result: {
              sessionId: sid,
              configOptions: [
                {
                  id: "mode",
                  name: "Mode",
                  category: "mode",
                  type: "select",
                  currentValue: currentMode,
                  options: [
                    { value: "code", name: "Code" },
                    { value: "plan", name: "Plan" }
                  ]
                }
              ]
            }
          });
        } else if (msg.method === "session/set_config_option") {
          if (msg.params.configId === "mode") currentMode = msg.params.value;
          write({
            jsonrpc: "2.0",
            id: msg.id,
            result: {
              configOptions: [
                {
                  id: "mode",
                  name: "Mode",
                  category: "mode",
                  type: "select",
                  currentValue: currentMode,
                  options: [
                    { value: "code", name: "Code" },
                    { value: "plan", name: "Plan" }
                  ]
                }
              ]
            }
          });
        } else if (msg.method === "session/close") {
          closedSessions.push(msg.params.sessionId);
          write({ jsonrpc: "2.0", id: msg.id, result: {} });
        } else if (msg.method === "session/prompt") {
          const blocks = msg.params.prompt || [];
          const text = blocks[0]?.text || "";
          if (text.includes("check-fs")) {
            pendingPromptId = msg.id;
            pendingSessionId = msg.params.sessionId;
            write({ jsonrpc: "2.0", id: 801, method: "fs/read_text_file", params: { sessionId: pendingSessionId, path: ${JSON.stringify(insideFile)} } });
          } else {
            const types = blocks.map((b) => b.type).join(",");
            write({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: msg.params.sessionId,
                update: {
                  sessionUpdate: "agent_message_chunk",
                  content: { type: "text", text: "mode=" + currentMode + ";types=" + types + ";closed=" + closedSessions.join(",") }
                }
              }
            });
            write({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
          }
        } else if (msg.id === 801) {
          fsResults.inside = msg.result?.content || "ERR";
          write({ jsonrpc: "2.0", id: 802, method: "fs/read_text_file", params: { sessionId: pendingSessionId, path: ${JSON.stringify(outsideFile)} } });
        } else if (msg.id === 802) {
          fsResults.outside = msg.error ? "DENIED" : "ALLOWED";
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: pendingSessionId,
              update: {
                sessionUpdate: "agent_message_chunk",
                content: { type: "text", text: "inside=" + fsResults.inside + ";outside=" + fsResults.outside }
              }
            }
          });
          write({ jsonrpc: "2.0", id: pendingPromptId, result: { stopReason: "end_turn" } });
        }
      });
    `

    const registry = new AgentRegistry(
      makeFakeAgentConfig(
        fakeAgentScript,
        { allowPathsOutsideCwd: false },
        { maxSessions: 2 },
      ),
    )
    const runtime = registry.resolve("fake")

    try {
      // 1. Mode switching + audio & document attachments
      const r1 = await runtime.prompt({
        prompt: "inspect",
        session: "s1",
        cwd,
        mode: "plan",
        audio: [{ data: Buffer.from("abc").toString("base64"), mimeType: "audio/wav" }],
        documents: [{ name: "notes.md", mimeType: "text/markdown", text: "# Notes" }],
        permission: async () => "allow",
      })
      expect(r1.mode).toBe("plan")
      expect(r1.text).toContain("mode=plan")
      expect(r1.text).toContain("types=text,audio,resource")

      // 2. FS root sandboxing (inside allowed, outside denied)
      const r2 = await runtime.prompt({
        prompt: "check-fs",
        session: "s2",
        cwd,
        permission: async () => "allow",
      })
      expect(r2.text).toBe("inside=inside-ok;outside=DENIED")

      // 3. Creating a 3rd session with maxSessions=2 evicts the oldest idle session (s1 -> ses-1)
      const r3 = await runtime.prompt({
        prompt: "third",
        session: "s3",
        cwd,
        permission: async () => "allow",
      })
      expect(r3.text).toContain("closed=ses-1")
      expect(runtime.sessions().map((s) => s.label).sort()).toEqual(["s2", "s3"])
    } finally {
      await registry.dispose()
    }
  })
})
