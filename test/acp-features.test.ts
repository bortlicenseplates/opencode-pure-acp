import { describe, expect, test } from "bun:test"
import { promises as fs } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import type { LanguageModelV3StreamPart } from "@ai-sdk/provider"
import { AgentRegistry } from "../src/agents"
import type { AcpConfig } from "../src/config"
import {
  answersToElicitationResponse,
  extractQuestionAnswers,
  translateElicitationForm,
} from "../src/elicitation"
import { createAcpProviderSdk } from "../src/provider"
import { mirrorOpenCodeSkills } from "../src/skills"

async function collectStream(stream: ReadableStream<LanguageModelV3StreamPart>): Promise<LanguageModelV3StreamPart[]> {
  const parts: LanguageModelV3StreamPart[] = []
  const reader = stream.getReader()
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    parts.push(value)
  }
  return parts
}

describe("ACP standard features (no MCP)", () => {
  test("mirrorOpenCodeSkills writes portable skills, skips .agents/skills and disabled ones, and cleans up", async () => {
    const mirrored = await mirrorOpenCodeSkills([
      {
        id: "deploy-check",
        name: "Deploy Check",
        description: "Verify production deploy checklist",
        path: "/Users/example/.config/opencode/skills/deploy-check/SKILL.md",
        content: "# Deploy Check\nRun smoke tests.",
      },
      {
        id: "already-has-fm",
        description: "Preserves existing frontmatter",
        path: "/Users/example/.config/opencode/skills/already-has-fm/SKILL.md",
        content: "---\nname: already-has-fm\ndescription: Custom\n---\nBody here.",
      },
      {
        id: "native-agent-skill",
        description: "Already lives in .agents/skills",
        path: "/Users/example/.agents/skills/native-agent-skill/SKILL.md",
        content: "Already discovered natively",
      },
      {
        id: "manual-only",
        description: "Disabled autoinvoke",
        autoinvoke: false,
        path: "/Users/example/.config/opencode/skills/manual-only/SKILL.md",
        content: "Manual",
      },
      {
        id: "no-desc",
        description: "",
        path: "/Users/example/.config/opencode/skills/no-desc/SKILL.md",
        content: "Missing description",
      },
      {
        id: "Invalid Space ID",
        description: "Non-portable id",
        path: "/Users/example/.config/opencode/skills/bad/SKILL.md",
        content: "Bad",
      },
    ])

    expect(mirrored.mirroredCount).toBe(2)
    expect(mirrored.dir).toBeDefined()
    expect(mirrored.skillIds.has("deploy-check")).toBe(true)
    expect(mirrored.skillIds.has("native-agent-skill")).toBe(true)

    const deployMd = await fs.readFile(join(mirrored.dir!, ".agents", "skills", "deploy-check", "SKILL.md"), "utf8")
    expect(deployMd).toContain('name: "Deploy Check"')
    expect(deployMd).toContain('description: "Verify production deploy checklist"')
    expect(deployMd).toContain("Run smoke tests.")

    const fmMd = await fs.readFile(join(mirrored.dir!, ".agents", "skills", "already-has-fm", "SKILL.md"), "utf8")
    expect(fmMd).toBe("---\nname: already-has-fm\ndescription: Custom\n---\nBody here.")

    // Native .agents/skills entry should not be duplicated in mirror
    const nativeExists = await fs
      .stat(join(mirrored.dir!, ".agents", "skills", "native-agent-skill", "SKILL.md"))
      .then(() => true)
      .catch(() => false)
    expect(nativeExists).toBe(false)

    await mirrored.dispose()
    const dirExists = await fs
      .stat(mirrored.dir!)
      .then(() => true)
      .catch(() => false)
    expect(dirExists).toBe(false)
  })

  test("translateElicitationForm & answersToElicitationResponse convert enum, multi-select, boolean, and integer fields", () => {
    const request = {
      sessionId: "sess-1",
      mode: "form" as const,
      message: "Configure deployment",
      requestedSchema: {
        type: "object" as const,
        properties: {
          env: {
            type: "string" as const,
            title: "Environment",
            oneOf: [
              { const: "staging", title: "Staging", description: "Pre-prod cluster" },
              { const: "prod", title: "Production", description: "Live traffic" },
            ],
          },
          features: {
            type: "array" as const,
            title: "Features",
            items: {
              anyOf: [
                { const: "canary", title: "Canary rollout" },
                { const: "metrics", title: "Extra metrics" },
              ],
            },
          },
          dryRun: {
            type: "boolean" as const,
            title: "Dry run",
            default: true,
          },
          replicas: {
            type: "integer" as const,
            title: "Replicas",
            default: 3,
          },
        },
        required: ["env", "dryRun"],
      },
    }

    const translated = translateElicitationForm(request)
    expect(translated).toBeDefined()
    expect(translated!.questions).toHaveLength(4)
    expect(translated!.questions[0]!.options.map((o) => o.label)).toEqual(["Staging", "Production"])
    expect(translated!.questions[1]!.multiple).toBe(true)
    expect(translated!.questions[2]!.options.map((o) => o.label)).toEqual(["Yes", "No"])

    const extracted = extractQuestionAnswers(
      { metadata: { answers: [["Production"], ["Canary rollout", "Extra metrics"], ["No"], ["5"]] } },
      4,
    )
    expect(extracted).toEqual([["Production"], ["Canary rollout", "Extra metrics"], ["No"], ["5"]])

    const response = answersToElicitationResponse(translated!, extracted!)
    expect(response).toEqual({
      action: "accept",
      content: {
        env: "prod",
        features: ["canary", "metrics"],
        dryRun: false,
        replicas: 5,
      },
    })

    // Missing required field declines cleanly
    const missingRequired = answersToElicitationResponse(translated!, [[], [], ["Yes"], []])
    expect(missingRequired).toEqual({ action: "decline" })
  })

  test("end-to-end stdio ACP agent receives additionalDirectories, advertises slash commands, streams plans, and completes elicitation", async () => {
    const dir = await fs.mkdtemp(join(tmpdir(), "opencode-pure-acp-features-"))
    const scriptPath = join(dir, "fake-agent.cjs")
    const recordPath = join(dir, "recorded.json")

    const mirrored = await mirrorOpenCodeSkills(
      [
        {
          id: "my-custom-skill",
          description: "Custom OpenCode skill",
          path: join(dir, "opencode-skills", "my-custom-skill", "SKILL.md"),
          content: "Follow the custom workflow.",
        },
      ],
      { parentDir: dir },
    )

    const fakeAgentScript = `
      const fs = require("node:fs");
      const readline = require("node:readline");
      const rl = readline.createInterface({ input: process.stdin });
      const write = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");
      const recorded = { clientCapabilities: null, newSessionParams: null, elicitationResponse: null };
      let pendingPromptId = null;

      rl.on("line", (line) => {
        if (!line.trim()) return;
        const msg = JSON.parse(line);
        if (msg.method === "initialize") {
          recorded.clientCapabilities = msg.params.clientCapabilities;
          write({
            jsonrpc: "2.0",
            id: msg.id,
            result: {
              protocolVersion: 1,
              agentCapabilities: {
                sessionCapabilities: { additionalDirectories: {} }
              },
              agentInfo: { name: "fake-acp", version: "1.0.0" }
            }
          });
          return;
        }
        if (msg.method === "session/new") {
          recorded.newSessionParams = msg.params;
          write({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "sess-feat-1" } });
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "sess-feat-1",
              update: {
                sessionUpdate: "available_commands_update",
                availableCommands: [
                  { name: "compact", description: "Compact remote context" },
                  { name: "my-custom-skill", description: "Duplicate of mirrored skill" }
                ]
              }
            }
          });
          return;
        }
        if (msg.method === "session/prompt") {
          pendingPromptId = msg.id;
          // Emit a structured ACP plan
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "sess-feat-1",
              update: {
                sessionUpdate: "plan",
                entries: [
                  { content: "Inspect repository", priority: "high", status: "completed" },
                  { content: "Ask user for confirmation", priority: "medium", status: "in_progress" }
                ]
              }
            }
          });
          // Send a standard ACP elicitation/create form request
          write({
            jsonrpc: "2.0",
            id: "elicit-1",
            method: "elicitation/create",
            params: {
              sessionId: "sess-feat-1",
              mode: "form",
              message: "Pick a target branch",
              requestedSchema: {
                type: "object",
                properties: {
                  branch: {
                    type: "string",
                    title: "Branch",
                    enum: ["main", "develop"]
                  }
                },
                required: ["branch"]
              }
            }
          });
          return;
        }
        if (msg.id === "elicit-1" && msg.result) {
          recorded.elicitationResponse = msg.result;
          fs.writeFileSync(${JSON.stringify(recordPath)}, JSON.stringify(recorded));
          const chosen = msg.result.action === "accept" ? msg.result.content?.branch : "declined";
          write({
            jsonrpc: "2.0",
            method: "session/update",
            params: {
              sessionId: "sess-feat-1",
              update: {
                sessionUpdate: "agent_message_chunk",
                content: { type: "text", text: "Deploying to " + chosen }
              }
            }
          });
          write({
            jsonrpc: "2.0",
            id: pendingPromptId,
            result: { stopReason: "end_turn" }
          });
        }
      });
    `
    await fs.writeFile(scriptPath, fakeAgentScript, "utf8")

    const observedCommands: Array<{ agent: string; names: string[] }> = []
    const config: AcpConfig = {
      agents: [
        {
          name: "fake",
          command: process.execPath,
          args: [scriptPath],
          env: {},
          permission: "allow",
        },
      ],
      defaultAgent: "fake",
      timeout: 5_000,
      discoverModels: false,
      sessionTtlMs: 0,
      skills: true,
      commands: true,
      elicitation: true,
      provider: { enabled: true, port: 0, host: "127.0.0.1" },
    }

    const registry = new AgentRegistry(config, undefined, {
      skillsDir: mirrored.dir,
      advertiseElicitation: true,
      onAvailableCommands: (agent, commands) => {
        observedCommands.push({ agent, names: commands.map((c) => c.name) })
      },
    })

    const elicitationSessions: string[] = []
    const sdk = createAcpProviderSdk(registry, {
      cwd: dir,
      onElicitation: async ({ sessionID, request }) => {
        if (sessionID) elicitationSessions.push(sessionID)
        const translated = translateElicitationForm(request)
        expect(translated).toBeDefined()
        return answersToElicitationResponse(translated!, [["main"]])
      },
    })

    try {
      const model = sdk.languageModel("fake")
      const { stream } = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Deploy please" }] }],
        headers: { "x-acp-session": "oc-session-99", "x-acp-kind": "primary" },
      })
      const parts = await collectStream(stream)

      // 1. Elicitation answer made it back into the ACP turn
      const text = parts
        .filter((p): p is Extract<LanguageModelV3StreamPart, { type: "text-delta" }> => p.type === "text-delta")
        .map((p) => p.delta)
        .join("")
      expect(text).toBe("Deploying to main")
      expect(elicitationSessions).toEqual(["oc-session-99"])

      // 2. Plan was rendered as provider-executed todowrite tool-call + tool-result
      const planCall = parts.find(
        (p): p is Extract<LanguageModelV3StreamPart, { type: "tool-call" }> =>
          p.type === "tool-call" && p.toolName === "todowrite",
      )
      expect(planCall).toBeDefined()
      expect(planCall!.providerExecuted).toBe(true)
      expect(JSON.parse(planCall!.input)).toEqual({
        todos: [
          { id: "default-1", content: "Inspect repository", status: "completed", priority: "high" },
          { id: "default-2", content: "Ask user for confirmation", status: "in_progress", priority: "medium" },
        ],
      })
      const planResult = parts.find(
        (p): p is Extract<LanguageModelV3StreamPart, { type: "tool-result" }> =>
          p.type === "tool-result" && p.toolName === "todowrite",
      )
      expect(planResult?.result).toBe("[x] Inspect repository\n[~] Ask user for confirmation")

      // 3. Available commands were captured and surfaced
      expect(observedCommands.length).toBeGreaterThan(0)
      expect(observedCommands[0]!.names).toEqual(["compact", "my-custom-skill"])
      expect(registry.resolve("fake").availableCommands.map((c) => c.name)).toEqual(["compact", "my-custom-skill"])

      // 4. Client advertised elicitation.form and passed additionalDirectories with mirrored skills dir
      const recorded = JSON.parse(await fs.readFile(recordPath, "utf8"))
      expect(recorded.clientCapabilities.elicitation).toEqual({ form: {} })
      expect(recorded.newSessionParams.additionalDirectories).toEqual([mirrored.dir])
      expect(recorded.elicitationResponse).toEqual({ action: "accept", content: { branch: "main" } })
    } finally {
      await registry.dispose()
      await mirrored.dispose()
      await fs.rm(dir, { recursive: true, force: true })
    }
  })
})
