import { afterEach, describe, expect, test } from "bun:test"
import { promises as fs } from "node:fs"
import { tmpdir } from "node:os"
import { dirname, join } from "node:path"
import type { LanguageModelV3StreamPart } from "@ai-sdk/provider"
import { AgentRegistry } from "../src/agents"
import { AgySubagentWatcher, agyTranscriptPath, parseSpawnedSubagents, unwrapAgyToolArgs } from "../src/agy-subagents"
import type { AcpConfig } from "../src/config"
import { createAcpProviderSdk } from "../src/provider"
import { isMirroredChildCompletionMessage, SubagentMirrorHub } from "../src/subagents"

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
    mirrorSubagents: true,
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

async function writeJsonl(filePath: string, rows: Array<Record<string, unknown>>): Promise<void> {
  await fs.mkdir(dirname(filePath), { recursive: true })
  const text = rows.map((row) => JSON.stringify(row)).join("\n") + "\n"
  await fs.writeFile(filePath, text, "utf8")
}

interface MockChildRecord {
  id: string
  parentID: string
  title: string
  prompts: Array<{ text: string; isFollowUp?: boolean }>
  streamPromises: Array<Promise<LanguageModelV3StreamPart[]>>
}

function createMockBridge(getModel: () => ReturnType<ReturnType<typeof createAcpProviderSdk>["languageModel"]>) {
  let seq = 0
  const children: MockChildRecord[] = []
  const byId = new Map<string, MockChildRecord>()

  const bridge = {
    async createChildSession(input: { parentID: string; title: string }) {
      const id = `ses_child_${++seq}`
      const record: MockChildRecord = {
        id,
        parentID: input.parentID,
        title: input.title,
        prompts: [],
        streamPromises: [],
      }
      children.push(record)
      byId.set(id, record)
      return { id }
    },
    async startMirrorTurn(input: { sessionID: string; text: string; isFollowUp?: boolean }) {
      const record = byId.get(input.sessionID)
      if (!record) return
      record.prompts.push({ text: input.text, isFollowUp: input.isFollowUp })
      const p = (async () => {
        const res = await getModel().doStream({
          headers: { "x-acp-session": input.sessionID, "x-acp-mirror-child": "1" },
          prompt: [{ role: "user", content: [{ type: "text", text: input.text }] }],
        })
        return readAllParts(res.stream)
      })()
      record.streamPromises.push(p)
    },
    async updateTitle(sessionID: string, title: string) {
      const record = byId.get(sessionID)
      if (record) record.title = title
    },
  }

  return { bridge, children, byId }
}

function collectText(parts: LanguageModelV3StreamPart[]): string {
  return parts
    .filter((p): p is Extract<LanguageModelV3StreamPart, { type: "text-delta" }> => p.type === "text-delta")
    .map((p) => p.delta)
    .join("")
}

function collectReasoning(parts: LanguageModelV3StreamPart[]): string {
  return parts
    .filter((p): p is Extract<LanguageModelV3StreamPart, { type: "reasoning-delta" }> => p.type === "reasoning-delta")
    .map((p) => p.delta)
    .join("")
}

describe("Native OpenCode subagent mirroring (zero MCP)", () => {
  test("helper parsers unwrap agy tool args, parse spawned subagents, and recognize mirror completion notices", () => {
    expect(
      unwrapAgyToolArgs({
        Path: '"/repo/src/app.ts"',
        StartLine: "12",
        Overwrite: "true",
        steps: '[{"title":"Inspect","status":"done"}]',
      }),
    ).toEqual({
      Path: "/repo/src/app.ts",
      StartLine: 12,
      Overwrite: true,
      steps: [{ title: "Inspect", status: "done" }],
    })

    const parsed = parseSpawnedSubagents(
      'Created the following subagent:\n{\n  "conversationId": "11111111-2222-3333-4444-555555555555",\n  "logAbsoluteUri": "file:///tmp/brain/11111111/transcript.jsonl"\n}',
      "/tmp/brain",
    )
    expect(parsed).toEqual([
      {
        conversationId: "11111111-2222-3333-4444-555555555555",
        logPath: "/tmp/brain/11111111/transcript.jsonl",
      },
    ])

    const known = new Set(["ses_child_99"])
    expect(
      isMirroredChildCompletionMessage(
        { text: '<background-result kind="subagent" sessionID="ses_child_99">Done</background-result>' },
        (id) => known.has(id),
      ),
    ).toBe(true)
    expect(
      isMirroredChildCompletionMessage(
        { metadata: { source: "subagent", childID: "ses_child_99" }, text: "completed" },
        (id) => known.has(id),
      ),
    ).toBe(true)
    expect(
      isMirroredChildCompletionMessage({ text: "Normal user follow-up message" }, (id) => known.has(id)),
    ).toBe(false)
  })

  test("mirrors parallel agy invoke_subagent runs live from transcripts, handles follow-ups, skips historical subagents, and suppresses parent mirror wakes", async () => {
    const cwd = await makeTempDir("acp-agy-sub-")
    const brainRoot = await makeTempDir("acp-agy-brain-")
    const parentAcpId = "parent-agy-conv-1"
    const childAId = "child-agy-core-1"
    const childBId = "child-agy-ux-2"
    const historicalId = "historical-old-sub-0"

    const parentLog = agyTranscriptPath(brainRoot, parentAcpId)
    const childALog = agyTranscriptPath(brainRoot, childAId)
    const childAFullLog = join(dirname(childALog), "transcript_full.jsonl")
    const childBLog = agyTranscriptPath(brainRoot, childBId)

    // Pre-populate parent transcript with an old historical subagent from a prior session.
    await writeJsonl(parentLog, [
      {
        step_index: 0,
        source: "MODEL",
        type: "GENERIC",
        status: "DONE",
        created_at: "2024-01-01T00:00:00Z",
        content: `Created the following subagent:\n{\n  "conversationId": "${historicalId}",\n  "logAbsoluteUri": "file://${agyTranscriptPath(brainRoot, historicalId)}"\n}`,
      },
    ])

    const fakeAgentScript = `
      const readline = require("node:readline");
      const rl = readline.createInterface({ input: process.stdin });
      const write = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");
      let promptCount = 0;
      rl.on("line", (line) => {
        if (!line.trim()) return;
        const msg = JSON.parse(line);
        if (msg.method === "initialize") {
          write({
            jsonrpc: "2.0",
            id: msg.id,
            result: {
              protocolVersion: 1,
              agentInfo: { name: "Antigravity ACP Server", version: "1.5.25" },
              agentCapabilities: {}
            }
          });
        } else if (msg.method === "session/new") {
          write({ jsonrpc: "2.0", id: msg.id, result: { sessionId: ${JSON.stringify(parentAcpId)} } });
        } else if (msg.method === "session/prompt") {
          promptCount++;
          if (promptCount === 1) {
            // Two parallel invoke_subagent calls that complete immediately (async launch ack with empty output).
            write({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: ${JSON.stringify(parentAcpId)},
                update: {
                  sessionUpdate: "tool_call",
                  toolCallId: "call_sub_a",
                  title: "Run invoke_subagent",
                  kind: "other",
                  status: "in_progress",
                  rawInput: { TypeName: "self", Role: "Core Engine Engineer", Prompt: "Fix core rhythm engine math in score.ts" }
                }
              }
            });
            write({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: ${JSON.stringify(parentAcpId)},
                update: {
                  sessionUpdate: "tool_call_update",
                  toolCallId: "call_sub_a",
                  title: "Run invoke_subagent",
                  kind: "other",
                  status: "completed"
                }
              }
            });
            write({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: ${JSON.stringify(parentAcpId)},
                update: {
                  sessionUpdate: "tool_call",
                  toolCallId: "call_sub_b",
                  title: "Run invoke_subagent",
                  kind: "other",
                  status: "in_progress",
                  rawInput: { TypeName: "self", Role: "UX Engineer", Prompt: "Polish keyboard shortcuts in TouchPads.tsx" }
                }
              }
            });
            write({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: ${JSON.stringify(parentAcpId)},
                update: {
                  sessionUpdate: "tool_call_update",
                  toolCallId: "call_sub_b",
                  title: "Run invoke_subagent",
                  kind: "other",
                  status: "completed"
                }
              }
            });
            write({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: ${JSON.stringify(parentAcpId)},
                update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Launched 2 parallel subagents." } }
              }
            });
            write({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
          } else {
            const text = msg.params.prompt[0]?.text || "";
            write({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: ${JSON.stringify(parentAcpId)},
                update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "prompt#" + promptCount + ":" + text } }
              }
            });
            write({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
          }
        }
      });
    `

    const registry = new AgentRegistry(makeFakeAgentConfig(fakeAgentScript))
    let model!: ReturnType<ReturnType<typeof createAcpProviderSdk>["languageModel"]>
    const mock = createMockBridge(() => model)
    const subagentHub = new SubagentMirrorHub({ bridge: mock.bridge })
    const agyWatcher = new AgySubagentWatcher(subagentHub, {
      brainRoot,
      pollIntervalMs: 25,
      settleMs: 40,
      unmatchedLaunchTimeoutMs: 5_000,
    })
    const sdk = createAcpProviderSdk(registry, { cwd, subagentHub, agyWatcher })
    model = sdk.languageModel("fake")

    try {
      // Turn 1: parent launches 2 parallel subagents and finishes its initial turn.
      const res1 = await model.doStream({
        headers: { "x-acp-session": "ses_parent_agy" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Fix engine and UX in parallel" }] }],
      })
      const parentParts1 = await readAllParts(res1.stream)
      expect(collectText(parentParts1)).toBe("Launched 2 parallel subagents.")

      // Two real OpenCode child sessions were created immediately (historical one ignored!).
      expect(mock.children.map((c) => ({ parentID: c.parentID, title: c.title }))).toEqual([
        { parentID: "ses_parent_agy", title: "Core Engine Engineer" },
        { parentID: "ses_parent_agy", title: "UX Engineer" },
      ])

      // Simulate agy writing the two child transcripts in REVERSE order vs tool calls to verify prompt matching!
      await writeJsonl(childBLog, [
        {
          step_index: 0,
          source: "SYSTEM",
          type: "SYSTEM_MESSAGE",
          status: "DONE",
          content: `<SYSTEM_MESSAGE>\n[Message] sender=${parentAcpId} content=Polish keyboard shortcuts in TouchPads.tsx\n</SYSTEM_MESSAGE>`,
        },
        {
          step_index: 1,
          source: "MODEL",
          type: "PLANNER_RESPONSE",
          status: "DONE",
          thinking: "Checking keyboard handlers",
          tool_calls: [{ name: "read_file", args: { Path: '"/repo/TouchPads.tsx"' } }],
        },
        {
          step_index: 2,
          source: "MODEL",
          type: "GENERIC",
          status: "DONE",
          content: "Created At: 2026-12-05T20:48:00Z\nCompleted At: 2026-12-05T20:48:01Z\nexport function TouchPads() {}",
        },
        {
          step_index: 3,
          source: "MODEL",
          type: "PLANNER_RESPONSE",
          status: "DONE",
          content: "Updated keyboard shortcuts in TouchPads.tsx.",
        },
      ])

      const fullCoreReport = "CORE_ENGINE_FULL_REPORT: Fixed triplet swing math and verified 10/10 unit tests."
      await writeJsonl(childALog, [
        {
          step_index: 0,
          source: "SYSTEM",
          type: "SYSTEM_MESSAGE",
          status: "DONE",
          content: `<SYSTEM_MESSAGE>\n[Message] sender=${parentAcpId} content=Fix core rhythm engine math in score.ts\n</SYSTEM_MESSAGE>`,
        },
        {
          step_index: 1,
          source: "MODEL",
          type: "PLANNER_RESPONSE",
          status: "DONE",
          thinking: "Inspecting swing math",
          tool_calls: [{ name: "run_command", args: { CommandLine: '"bun test"', toolSummary: '"Run tests"' } }],
        },
        {
          step_index: 2,
          source: "MODEL",
          type: "GENERIC",
          status: "RUNNING",
          content: "Running...",
        },
      ])
      await writeJsonl(parentLog, [
        {
          step_index: 0,
          source: "MODEL",
          type: "GENERIC",
          status: "DONE",
          created_at: "2024-01-01T00:00:00Z",
          content: `Created the following subagent:\n{\n  "conversationId": "${historicalId}",\n  "logAbsoluteUri": "file://${agyTranscriptPath(brainRoot, historicalId)}"\n}`,
        },
        {
          step_index: 1,
          source: "MODEL",
          type: "GENERIC",
          status: "DONE",
          created_at: new Date().toISOString(),
          content: `Created the following subagent:\n{\n  "conversationId": "${childBId}",\n  "logAbsoluteUri": "file://${childBLog}"\n}`,
        },
        {
          step_index: 2,
          source: "MODEL",
          type: "GENERIC",
          status: "DONE",
          created_at: new Date().toISOString(),
          content: `Created the following subagent:\n{\n  "conversationId": "${childAId}",\n  "logAbsoluteUri": "file://${childALog}"\n}`,
        },
      ])

      // Now update child A's RUNNING step -> DONE and add truncated send_message + untruncated full log!
      await new Promise((r) => setTimeout(r, 80))
      const childAFinalRows = [
        {
          step_index: 0,
          source: "SYSTEM",
          type: "SYSTEM_MESSAGE",
          status: "DONE",
          content: `<SYSTEM_MESSAGE>\n[Message] sender=${parentAcpId} content=Fix core rhythm engine math in score.ts\n</SYSTEM_MESSAGE>`,
        },
        {
          step_index: 1,
          source: "MODEL",
          type: "PLANNER_RESPONSE",
          status: "DONE",
          thinking: "Inspecting swing math",
          tool_calls: [{ name: "run_command", args: { CommandLine: '"bun test"', toolSummary: '"Run tests"' } }],
        },
        {
          step_index: 2,
          source: "MODEL",
          type: "GENERIC",
          status: "DONE",
          content: "Created At: 2026-12-05T20:48:00Z\nCompleted At: 2026-12-05T20:48:02Z\n10 pass, 0 fail",
        },
        {
          step_index: 3,
          source: "MODEL",
          type: "PLANNER_RESPONSE",
          status: "DONE",
          tool_calls: [
            {
              name: "send_message",
              args: { Recipient: JSON.stringify(parentAcpId), Message: JSON.stringify("CORE_ENGINE_TRUNCATED...") },
            },
          ],
          truncated_fields: ["tool_calls"],
        },
        {
          step_index: 4,
          source: "MODEL",
          type: "GENERIC",
          status: "DONE",
          content: `Message sent to "${parentAcpId}".`,
        },
        {
          step_index: 5,
          source: "MODEL",
          type: "PLANNER_RESPONSE",
          status: "DONE",
          content: "Reported to coordinator.",
        },
      ]
      const childAFullRows = childAFinalRows.map((row) =>
        row.step_index === 3
          ? {
              step_index: 3,
              source: "MODEL",
              type: "PLANNER_RESPONSE",
              status: "DONE",
              tool_calls: [
                {
                  name: "send_message",
                  args: { Recipient: JSON.stringify(parentAcpId), Message: JSON.stringify(fullCoreReport) },
                },
              ],
            }
          : row,
      )
      await writeJsonl(childAFullLog, childAFullRows)
      await writeJsonl(childALog, childAFinalRows)
      // Also append a parent SYSTEM_MESSAGE reply from childA to ensure #parentSawReply
      // never starves the settle timer even when pollIntervalMs (25ms) < 600ms.
      await writeJsonl(parentLog, [
        {
          step_index: 0,
          source: "MODEL",
          type: "GENERIC",
          status: "DONE",
          created_at: "2024-01-01T00:00:00Z",
          content: `Created the following subagent:\n{\n  "conversationId": "${historicalId}",\n  "logAbsoluteUri": "file://${agyTranscriptPath(brainRoot, historicalId)}"\n}`,
        },
        {
          step_index: 1,
          source: "MODEL",
          type: "GENERIC",
          status: "DONE",
          created_at: new Date().toISOString(),
          content: `Created the following subagent:\n{\n  "conversationId": "${childBId}",\n  "logAbsoluteUri": "file://${childBLog}"\n}`,
        },
        {
          step_index: 2,
          source: "MODEL",
          type: "GENERIC",
          status: "DONE",
          created_at: new Date().toISOString(),
          content: `Created the following subagent:\n{\n  "conversationId": "${childAId}",\n  "logAbsoluteUri": "file://${childALog}"\n}`,
        },
        {
          step_index: 3,
          source: "SYSTEM",
          type: "SYSTEM_MESSAGE",
          status: "DONE",
          created_at: new Date().toISOString(),
          content: `<SYSTEM_MESSAGE>\n[Message] timestamp=2026-12-05T20:48:03Z sender=${childAId} priority=MESSAGE_PRIORITY_HIGH content=${fullCoreReport}\n</SYSTEM_MESSAGE>`,
        },
      ])

      const coreChild = mock.children.find((c) => c.title === "Core Engine Engineer")!
      const uxChild = mock.children.find((c) => c.title === "UX Engineer")!

      const [coreParts, uxParts] = await Promise.all([coreChild.streamPromises[0]!, uxChild.streamPromises[0]!])

      // Core Engine Engineer received its matched reasoning, shell tool, and FULL untruncated send_message report!
      expect(collectReasoning(coreParts)).toContain("Inspecting swing math")
      expect(collectText(coreParts)).toContain(fullCoreReport)
      const coreTools = coreParts.filter(
        (p): p is Extract<LanguageModelV3StreamPart, { type: "tool-call" }> => p.type === "tool-call",
      )
      expect(coreTools.some((t) => t.toolName === "shell")).toBe(true)

      // UX Engineer received its matched reasoning, read tool, and text!
      expect(collectReasoning(uxParts)).toContain("Checking keyboard handlers")
      expect(collectText(uxParts)).toContain("Updated keyboard shortcuts in TouchPads.tsx.")
      const uxTools = uxParts.filter(
        (p): p is Extract<LanguageModelV3StreamPart, { type: "tool-call" }> => p.type === "tool-call",
      )
      expect(uxTools.some((t) => t.toolName === "read")).toBe(true)

      // Follow-up message sent to Core Engine Engineer opens round 2 on the SAME child session!
      await writeJsonl(childALog, [
        ...childAFinalRows,
        {
          step_index: 6,
          source: "SYSTEM",
          type: "SYSTEM_MESSAGE",
          status: "DONE",
          content: `<SYSTEM_MESSAGE>\n[Message] sender=${parentAcpId} content=Also double check edge cases\n</SYSTEM_MESSAGE>`,
        },
        {
          step_index: 7,
          source: "MODEL",
          type: "PLANNER_RESPONSE",
          status: "DONE",
          content: "Edge cases verified clean.",
        },
      ])
      await new Promise((r) => setTimeout(r, 120))
      expect(coreChild.prompts.length).toBe(2)
      expect(coreChild.prompts[1]?.isFollowUp).toBe(true)
      const round2Parts = await coreChild.streamPromises[1]!
      expect(collectText(round2Parts)).toContain("Edge cases verified clean.")

      // Auxiliary title request on a mirrored child returns its title directly without hitting ACP.
      const titleGen = await model.doGenerate({
        headers: { "x-acp-session": coreChild.id, "x-acp-kind": "title" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Generate a title" }] }],
      })
      expect(titleGen.content).toEqual([{ type: "text", text: "Core Engine Engineer" }])

      // OpenCode automatic `<background-result>` parent wake for a mirrored child MUST NOT send a prompt to ACP!
      const wakeRes = await model.doStream({
        headers: { "x-acp-session": "ses_parent_agy" },
        prompt: [
          { role: "user", content: [{ type: "text", text: "Fix engine and UX in parallel" }] },
          { role: "assistant", content: [{ type: "text", text: "Launched 2 parallel subagents." }] },
          {
            role: "user",
            content: [
              {
                type: "text",
                text: `<background-result kind="subagent" sessionID="${coreChild.id}">\n${fullCoreReport}\n</background-result>`,
              },
            ],
          },
        ],
      })
      const wakeParts = await readAllParts(wakeRes.stream)
      expect(collectText(wakeParts)).toBe("")
      const wakeFinish = wakeParts.find((p) => p.type === "finish")
      expect(wakeFinish?.type === "finish" && wakeFinish.finishReason.raw).toBe("subagent_mirror_complete")

      // Next real user message reaches the ACP agent as prompt#2 (proving mirror wake sent nothing to ACP!).
      const turn2Res = await model.doStream({
        headers: { "x-acp-session": "ses_parent_agy" },
        prompt: [
          { role: "user", content: [{ type: "text", text: "Fix engine and UX in parallel" }] },
          { role: "assistant", content: [{ type: "text", text: "Launched 2 parallel subagents." }] },
          {
            role: "user",
            content: [
              {
                type: "text",
                text: `<background-result kind="subagent" sessionID="${coreChild.id}">\n${fullCoreReport}\n</background-result>`,
              },
            ],
          },
          { role: "user", content: [{ type: "text", text: "Now commit everything" }] },
        ],
      })
      const turn2Parts = await readAllParts(turn2Res.stream)
      expect(collectText(turn2Parts)).toContain("prompt#2:")
      expect(collectText(turn2Parts)).toContain("Now commit everything")
      expect(collectText(turn2Parts)).not.toContain("background-result")
    } finally {
      agyWatcher.dispose()
      subagentHub.dispose()
      await registry.dispose()
    }
  })

  test("routes opencode/child-session updates into a native OpenCode child session without leaking into the parent", async () => {
    const cwd = await makeTempDir("acp-oc-child-")
    const fakeAgentScript = `
      const readline = require("node:readline");
      const rl = readline.createInterface({ input: process.stdin });
      const write = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");
      rl.on("line", (line) => {
        if (!line.trim()) return;
        const msg = JSON.parse(line);
        if (msg.method === "initialize") {
          write({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentCapabilities: { _meta: { "opencode/child-session-updates": true } } } });
        } else if (msg.method === "session/new") {
          write({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "remote-parent-1" } });
        } else if (msg.method === "session/prompt") {
          const childMeta = { "opencode/child-session": { id: "remote-child-1", parentID: "remote-parent-1", depth: 1, title: "Explore codebase" } };
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "remote-parent-1",
              update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Scanning src/" }, _meta: childMeta }
            }
          });
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "remote-parent-1",
              update: {
                sessionUpdate: "tool_call",
                toolCallId: "remote-child-1:tc1",
                title: "Explore codebase: Read src/index.ts",
                kind: "read",
                status: "completed",
                locations: [{ path: "/repo/src/index.ts" }],
                rawOutput: "export default {}",
                _meta: childMeta
              }
            }
          });
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "remote-parent-1",
              update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Found 5 source files." }, _meta: childMeta }
            }
          });
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "remote-parent-1",
              update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Parent summary done." } }
            }
          });
          write({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
        }
      });
    `

    const registry = new AgentRegistry(makeFakeAgentConfig(fakeAgentScript))
    let model!: ReturnType<ReturnType<typeof createAcpProviderSdk>["languageModel"]>
    const mock = createMockBridge(() => model)
    const subagentHub = new SubagentMirrorHub({ bridge: mock.bridge })
    const sdk = createAcpProviderSdk(registry, { cwd, subagentHub })
    model = sdk.languageModel("fake")

    try {
      const res = await model.doStream({
        headers: { "x-acp-session": "ses_oc_parent" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Explore repo" }] }],
      })
      const parentParts = await readAllParts(res.stream)

      // Parent receives ONLY its own message — no child text or child tool calls leaked!
      expect(collectText(parentParts)).toBe("Parent summary done.")
      expect(parentParts.filter((p) => p.type === "tool-call")).toHaveLength(0)

      // Child OpenCode session received all child thoughts, stripped tool titles, and child text!
      expect(mock.children).toHaveLength(1)
      expect(mock.children[0]!.parentID).toBe("ses_oc_parent")
      expect(mock.children[0]!.title).toBe("Explore codebase")

      const childParts = await mock.children[0]!.streamPromises[0]!
      expect(collectReasoning(childParts)).toBe("Scanning src/")
      expect(collectText(childParts)).toBe("Found 5 source files.")
      const childToolStart = childParts.find((p) => p.type === "tool-input-start")
      expect(childToolStart?.type === "tool-input-start" && childToolStart.title).toBe("Read src/index.ts")
    } finally {
      subagentHub.dispose()
      await registry.dispose()
    }
  })

  test("mirrors ACP v2 subagent_update and generic synchronous Agent tool calls into OpenCode child sessions", async () => {
    const cwd = await makeTempDir("acp-v2-generic-")
    const fakeAgentScript = `
      const readline = require("node:readline");
      const rl = readline.createInterface({ input: process.stdin });
      const write = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");
      rl.on("line", (line) => {
        if (!line.trim()) return;
        const msg = JSON.parse(line);
        if (msg.method === "initialize") {
          write({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentCapabilities: {} } });
        } else if (msg.method === "session/new") {
          write({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "v2-parent-1" } });
        } else if (msg.method === "session/prompt") {
          // 1. ACP subagent_update + updates on child sessionId
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "v2-parent-1",
              update: {
                sessionUpdate: "subagent_update",
                sessionId: "v2-child-1",
                title: "Security Auditor",
                description: "Audit authentication paths",
                state: { state: "running" }
              }
            }
          });
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "v2-child-1",
              update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Zero vulnerabilities found." } }
            }
          });
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "v2-parent-1",
              update: {
                sessionUpdate: "subagent_update",
                sessionId: "v2-child-1",
                state: { state: "idle", stopReason: "end_turn" }
              }
            }
          });
          // 2. Generic ACP v1 synchronous Agent tool call (e.g. Claude Code ACP)
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "v2-parent-1",
              update: {
                sessionUpdate: "tool_call",
                toolCallId: "tc-claude-agent",
                title: "Agent",
                kind: "other",
                status: "in_progress",
                rawInput: { description: "Docs Reviewer", prompt: "Verify README accuracy" }
              }
            }
          });
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "v2-parent-1",
              update: {
                sessionUpdate: "tool_call_update",
                toolCallId: "tc-claude-agent",
                title: "Agent",
                kind: "other",
                status: "completed",
                rawOutput: "README matches all exported options."
              }
            }
          });
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "v2-parent-1",
              update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "All reviews done." } }
            }
          });
          write({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
        }
      });
    `

    const registry = new AgentRegistry(makeFakeAgentConfig(fakeAgentScript))
    let model!: ReturnType<ReturnType<typeof createAcpProviderSdk>["languageModel"]>
    const mock = createMockBridge(() => model)
    const subagentHub = new SubagentMirrorHub({ bridge: mock.bridge })
    const sdk = createAcpProviderSdk(registry, { cwd, subagentHub })
    model = sdk.languageModel("fake")

    try {
      const res = await model.doStream({
        headers: { "x-acp-session": "ses_v2_parent" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Run audits" }] }],
      })
      const parentParts = await readAllParts(res.stream)
      expect(collectText(parentParts)).toBe("All reviews done.")

      expect(mock.children.map((c) => c.title).sort()).toEqual(["Docs Reviewer", "Security Auditor"])
      const secChild = mock.children.find((c) => c.title === "Security Auditor")!
      const docsChild = mock.children.find((c) => c.title === "Docs Reviewer")!

      const [secParts, docsParts] = await Promise.all([secChild.streamPromises[0]!, docsChild.streamPromises[0]!])
      expect(collectText(secParts)).toBe("Zero vulnerabilities found.")
      expect(collectText(docsParts)).toBe("README matches all exported options.")
    } finally {
      subagentHub.dispose()
      await registry.dispose()
    }
  })
})
