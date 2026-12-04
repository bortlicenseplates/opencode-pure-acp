#!/usr/bin/env bun
/**
 * Talk to a configured ACP agent directly, without going through an OpenCode model.
 *
 *   bun bin/acp.ts "summarize this repo" --session review
 *   bun bin/acp.ts --agent claude "fix the failing test"
 *   bun bin/acp.ts -i                 # interactive REPL, Ctrl+C cancels a turn
 */
import { createInterface } from "node:readline"
import { isAbsolute, resolve } from "node:path"
import { AgentRegistry, type PromptEvent } from "../src/agents"
import { loadConfig } from "../src/config"

interface Args {
  prompt: string[]
  agent?: string
  session: string
  cwd: string
  files: string[]
  model?: string
  thoughtLevel?: string
  listModels: boolean
  timeout?: number
  newSession: boolean
  json: boolean
  interactive: boolean
  help: boolean
}

function parseArgs(argv: string[]): Args {
  const args: Args = {
    prompt: [],
    session: "default",
    cwd: process.cwd(),
    files: [],
    listModels: false,
    newSession: false,
    json: false,
    interactive: false,
    help: false,
  }
  for (let index = 0; index < argv.length; index++) {
    const arg = argv[index]!
    switch (arg) {
      case "--agent":
      case "-a":
        args.agent = argv[++index]
        break
      case "--session":
      case "-s":
        args.session = argv[++index] ?? args.session
        break
      case "--cwd":
      case "-C":
        args.cwd = argv[++index] ?? args.cwd
        break
      case "--file":
      case "-f":
        args.files.push(argv[++index]!)
        break
      case "--model":
      case "-m":
        args.model = argv[++index]
        break
      case "--thinking":
      case "--thought-level":
      case "-t":
        args.thoughtLevel = argv[++index]
        break
      case "--models":
        args.listModels = true
        break
      case "--timeout":
        args.timeout = Number(argv[++index])
        break
      case "--new":
        args.newSession = true
        break
      case "--json":
        args.json = true
        break
      case "--interactive":
      case "-i":
        args.interactive = true
        break
      case "--help":
      case "-h":
        args.help = true
        break
      default:
        if (arg.startsWith("-")) {
          console.error(`Unknown flag: ${arg}`)
          process.exit(2)
        }
        args.prompt.push(arg)
    }
  }
  return args
}

const HELP = `Usage: bun bin/acp.ts [options] [prompt]

Options:
  -a, --agent <name>     Configured ACP agent (see acp.json); defaults to the default agent
  -s, --session <label>  Conversation label, keeps ACP context across calls (default: "default")
  -C, --cwd <dir>        Working directory for the ACP session (default: current directory)
  -f, --file <path>      Attach a file to the prompt (repeatable)
  -m, --model <value>    ACP model value to use for the session
  -t, --thinking <level> ACP thinking / effort level to use for the session
      --models           List the models advertised by the agent and exit
      --timeout <ms>     Prompt turn timeout
      --new              Start a fresh ACP session for this label
      --json             Print a JSON summary instead of plain text
  -i, --interactive      Read prompts line by line; Ctrl+C cancels the current turn
  -h, --help             Show this help

Config: acp.json next to package.json (same shape as the plugin options).
  { "defaultAgent": "opencode", "agents": { "opencode": { "command": "opencode", "args": ["acp"] } } }
`

const args = parseArgs(process.argv.slice(2))
if (args.help) {
  process.stdout.write(HELP)
  process.exit(0)
}

const config = loadConfig(undefined)
const registry = new AgentRegistry(config, (level, message) => {
  if (level !== "info") console.error(`[${level}] ${message}`)
})
const runtime = registry.resolve(args.agent)
const cwd = isAbsolute(args.cwd) ? args.cwd : resolve(process.cwd(), args.cwd)

if (args.listModels) {
  const agentConfig = config.agents.find((item) => item.name === runtime.name)
  const models = await runtime.discoverModels(agentConfig?.cwd ?? cwd)
  if (models.length === 0) {
    process.stderr.write(`Agent "${runtime.name}" did not advertise any selectable models.\n`)
  } else {
    const current = runtime.defaultModel
    for (const model of models) {
      const levels = runtime.thoughtLevelsForModel(model.value)
      const thinking = levels.length > 0 ? ` [thinking: ${levels.map((level) => level.value).join(", ")}]` : ""
      process.stdout.write(`${model.value}${model.value === current ? " (current)" : ""} — ${model.name}${thinking}\n`)
    }
  }
  await registry.dispose()
  process.exit(0)
}

let inThought = false

function handleEvent(event: PromptEvent): void {
  if (args.json) {
    if (event.type === "tool") {
      process.stderr.write(`[${event.status}] ${event.title}${event.kind ? ` (${event.kind})` : ""}\n`)
    }
    return
  }
  if (event.type === "thought") {
    const dim = process.stderr.isTTY ? "\x1b[2m" : ""
    const reset = process.stderr.isTTY ? "\x1b[0m" : ""
    if (!inThought) {
      process.stderr.write(`${dim}Thinking:\n${reset}`)
      inThought = true
    }
    process.stderr.write(`${dim}${event.text}${reset}`)
    return
  }
  if (inThought) {
    process.stderr.write("\n")
    inThought = false
  }
  if (event.type === "text") process.stdout.write(event.text)
  else if (event.type === "tool") process.stderr.write(`\n[${event.status}] ${event.title}${event.kind ? ` (${event.kind})` : ""}\n`)
  else if (event.type === "queue") process.stderr.write(`[queued: ${event.position} ahead]\n`)
}

async function runPrompt(text: string): Promise<number> {
  const controller = new AbortController()
  const onSigint = () => controller.abort()
  process.on("SIGINT", onSigint)
  try {
    const outcome = await runtime.prompt({
      prompt: text,
      session: args.session,
      cwd,
      files: args.files,
      model: args.model,
      thoughtLevel: args.thoughtLevel,
      timeout: args.timeout,
      newSession: args.newSession,
      signal: controller.signal,
      permission: async () => (process.env.OPENCODE_ACP_PERMISSION === "deny" ? "deny" : "allow"),
      onEvent: handleEvent,
    })
    args.newSession = false

    if (args.json) {
      process.stdout.write(
        `${JSON.stringify(
          {
            agent: outcome.agent,
            session: outcome.session,
            sessionId: outcome.sessionId,
            stopReason: outcome.stopReason,
            model: outcome.model,
            ...(outcome.thoughtLevel ? { thoughtLevel: outcome.thoughtLevel } : {}),
            durationMs: outcome.durationMs,
            ...(outcome.thought ? { thought: outcome.thought } : {}),
            text: outcome.text,
            toolCalls: outcome.toolCalls,
            usage: outcome.usage,
          },
          null,
          2,
        )}\n`,
      )
    } else {
      process.stdout.write("\n")
      if (outcome.stopReason !== "end_turn") {
        process.stderr.write(`[stop reason: ${outcome.stopReason}]\n`)
        return 1
      }
    }
    return 0
  } catch (error) {
    process.stderr.write(`\nACP error: ${error instanceof Error ? error.message : String(error)}\n`)
    return 1
  } finally {
    inThought = false
    process.off("SIGINT", onSigint)
  }
}

if (!args.interactive) {
  const prompt = args.prompt.join(" ").trim()
  if (!prompt) {
    process.stderr.write(HELP)
    process.exit(2)
  }
  const code = await runPrompt(prompt)
  await registry.dispose()
  process.exit(code)
}

const rl = createInterface({ input: process.stdin, output: process.stdout, prompt: "acp> " })
process.stdout.write(`Talking to "${runtime.name}" in ${cwd}. Type a message, or "exit".\n`)
rl.prompt()
for await (const line of rl) {
  const text = line.trim()
  if (!text) {
    rl.prompt()
    continue
  }
  if (text === "exit" || text === "quit") break
  await runPrompt(text)
  rl.prompt()
}
await registry.dispose()
