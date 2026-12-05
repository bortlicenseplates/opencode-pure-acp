# opencode-pure-acp

Pure **Agent Client Protocol (ACP)** client plugin for OpenCode — no MCP bridge,
no agent tool overrides. Lets OpenCode talk to standard
[ACP](https://agentclientprotocol.com) agents such as Claude Code, Gemini CLI,
Antigravity (`agy`), or another OpenCode instance, powered by the official
`@agentclientprotocol/sdk`.

The plugin registers an `acp` tool namespace in the OpenCode server:

| Tool | Purpose |
| --- | --- |
| `acp_prompt` | Send a prompt to an external ACP agent and return its final answer. |
| `acp_agents` | List configured agents, their command, status, remote info, and sessions. |
| `acp_models` | List the models and thinking levels advertised by an ACP agent. |
| `acp_model` | Select the ACP model and/or thinking level for a conversation. |
| `acp_sessions` | List live conversations and their ACP session IDs. |
| `acp_cancel` | Cancel the running turn, or `reset` a conversation. |

`acp_prompt` keeps one ACP session per `session` label, so follow-up calls
continue the same remote conversation.

## Requirements

An ACP-speaking command. Examples:

- `opencode acp` (another OpenCode instance, no extra install)
- `claude-code-acp` (Claude Code adapter)
- `gemini --experimental-acp`
- any agent that implements [ACP over stdio](https://agentclientprotocol.com/protocol/v1/overview)

## Installation

Install via OpenCode's plugin CLI (from npm or GitHub):

```sh
opencode plugin add opencode-pure-acp
```

Or from GitHub:

```sh
opencode plugin add github:bortlicenseplates/opencode-pure-acp
```

Or clone directly into OpenCode's plugins directory:

```sh
git clone https://github.com/bortlicenseplates/opencode-pure-acp.git ~/.config/opencode/plugins/opencode-pure-acp
cd ~/.config/opencode/plugins/opencode-pure-acp
npm install
```

## Configuration

Once installed in `~/.config/opencode/plugins/opencode-pure-acp`, the plugin is
auto-discovered. Configure it in `~/.config/opencode/opencode.jsonc`:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [
    {
      "package": "./plugins/opencode-pure-acp",
      "options": {
        "defaultAgent": "claude",
        "permission": "allow",
        "timeout": 600000,
        "maxTimeout": 0,
        "discoverModels": true,
        "modelCacheTtlMs": 86400000,
        "agents": {
          "claude": {
            "command": "claude-code-acp",
            "args": [],
            "env": { "ANTHROPIC_API_KEY": "${ANTHROPIC_API_KEY}" },
            "permission": "allow",
            "models": ["claude-sonnet-4-5", "claude-opus-4-1"]
          },
          "opencode": {
            "command": "opencode",
            "args": ["acp"],
            "model": "opencode/big-pickle"
          }
        }
      }
    }
  ]
}
```

`acp.json` beside `package.json` accepts the same fields and is overridden by
plugin options. With no configuration at all, the plugin offers a single
`opencode` agent that runs `opencode acp`.

### Agent fields

| Field | Description |
| --- | --- |
| `command` | Executable, or `["executable", ...args]`. |
| `args` | Extra arguments appended to the command. |
| `env` | Extra environment variables; `${VAR}` expands from OpenCode's environment. |
| `cwd` | Working directory for the agent process. Defaults to the OpenCode workspace. |
| `permission` | `allow`, `deny`, or `opencode` (route requests through OpenCode's permission rules). |
| `authMethod` | ACP auth method ID to call after `initialize`. |
| `systemPrompt` | Text sent as an `append` system prompt when the agent supports it. |
| `model` | ACP model value to select for every new session. |
| `models` | Optional allow-list of advertised model values to expose for this agent. |
| `thoughtLevel` | Default ACP thinking / effort level value for sessions (aliases: `thinking`, `thinkingLevel`, `reasoningEffort`). |
| `mode` | Default ACP session mode value (via `category: "mode"` configOption or `session/set_mode`). |
| `additionalDirectories` | Extra directories passed via ACP `additionalDirectories` when the agent advertises support. |
| `allowPathsOutsideCwd` | Allow agent `fs/read_text_file` & `fs/write_text_file` outside session roots (`true` by default; set `false` to sandbox). |
| `steerMode` | Mid-turn steering behavior: `auto` (default, steers when requested without cancelling subagents), `steer` (always steer), or `queue` (always queue). |
| `skills` | Override global OpenCode skill mirroring for this agent (`true` or `false`). |
| `commands` | Override global ACP slash-command registration for this agent (`true` or `false`). |

Global options sitting next to `agents`:

- `permission` — fallback permission policy for agents that don't set one.
- `timeout` — prompt inactivity timeout in ms (default 10 minutes; `0` disables; automatically paused while waiting on user permission or elicitation prompts).
- `maxTimeout` — optional hard wall-clock cap per turn in ms (`0` disables).
- `discoverModels` — set to `false` to skip startup model/thinking-level discovery and expose only `acp/<agent>`.
- `modelCacheTtlMs` — cache TTL in ms for discovered models and thinking levels (default 24h; `0` disables).
- `sessionTtlMs` — how long in ms to persist ACP session IDs and conversation offsets on disk for `session/resume` across plugin reloads and restarts (default 7d; `0` disables).
- `sessionStorePath` — optional custom path for persisted session state (defaults to `~/.cache/opencode-pure-acp/sessions.json`).
- `maxSessions` — maximum live idle ACP sessions kept open per agent before LRU eviction via `session/close` (default `20`; `0` disables).
- `maxReplayChars` — character budget for fallback history replay when starting a fresh ACP session, preserving the latest user turn verbatim (default `48000`; `0` disables).
- `skills` — mirror OpenCode skills into a temporary `.agents/skills` directory passed via ACP `additionalDirectories` (`true` by default, `false` to disable, or an array of skill IDs to allowlist).
- `commands` — register advertised ACP slash commands (`available_commands_update`) in OpenCode's palette as `/<agent>:<command>` (`true` by default).
- `elicitation` — advertise standard ACP form elicitation (`elicitation/create`) and route structured agent questions (including `qN`/`qN_other` forms and `interaction_*` permission questions) to OpenCode's native `question` UI (`true` by default).
- `unsolicitedWake` — automatically wake idle OpenCode sessions when an ACP agent emits unsolicited background updates such as finishing subagents or scheduled wakes (`true` by default).
- `mirrorSubagents` — mirror external ACP subagents into real OpenCode child sessions (`parentID`) so pressing `Down` (`session.child.first`), `Left`/`Right`, and `Up` (`session.parent`) lets you inspect live subagent output just like native OpenCode subagents (`true` by default).

### Permission policies

- `allow` — automatically pick the agent's `allow_*` option. The remote agent
  can read/write files and run commands through this OpenCode process.
- `deny` — always pick `reject_*`; the remote agent can still answer, but its
  tool calls are refused.
- `opencode` — ask OpenCode's permission system (`read`/`edit`/`bash` rules),
  using the ACP tool call's kind and file locations. Falls back to `deny` if the
  request is rejected.

## What the client supports

- `initialize` with `fs.readTextFile`, `fs.writeTextFile`, `terminal`, and
  `elicitation.form` capabilities
- `session/new`, `session/resume` (with `session/load` fallback), `session/prompt`,
  `session/cancel`, `session/set_config_option`, `session/set_mode`, `session/close` (with `systemPrompt` and `additionalDirectories` when advertised)
- `fs/read_text_file`, `fs/write_text_file` (with optional `allowPathsOutsideCwd: false` workspace root sandboxing)
- `terminal/create`, `terminal/output`, `terminal/wait_for_exit`,
  `terminal/kill`, `terminal/release` (with embedded terminal output snapshots rendered in tool results)
- `session/request_permission` (including `interaction_*` user-choice questions routed to OpenCode's `question` UI and `_meta` security warnings)
- `elicitation/create` (standard ACP form elicitation routed to OpenCode's native `question` UI, with `qN`/`qN_other` folding and numeric ordering)
- streamed `agent_message_chunk`, `agent_thought_chunk`, `tool_call`,
  `tool_call_update`, `plan`, `plan_update`, `available_commands_update`, `current_mode_update`, and `usage_update`
- unsolicited background wakeup buffering & auto-delivery for async subagents/tasks that outlive a `session/prompt` turn
- mid-turn prompt steering (`delivery: "steer"`) without killing running subagents, plus automatic pause of inactivity timeouts while awaiting human input
- native subagent/swarm (`invoke_subagent`, `swarm add`), `update_steps` checklist, diff preview, and terminal output rendering in OpenCode's TUI
- live OpenCode child-session mirroring for ACP subagents (press `Down` to inspect subagent output, `Left`/`Right` to cycle siblings, `Up` to return to parent) via standard ACP `subagent_update`, `opencode/child-session` updates, generic `Agent`/`Task` tool calls, and live local transcript tailing for Antigravity (`agy`) — with zero MCP bridge and automatic parent `<background-result>` wake deduplication
- native `/compact` hook forwarding to agents that advertise a `compact` slash command
- image, audio, and embedded/linked document attachments (capability-gated)
- OpenCode skill mirroring via standard ACP `additionalDirectories` (no MCP bridge)
- ACP slash commands registered in OpenCode's command palette as `/<agent>:<command>`
- graceful drain on plugin reload (in-flight turns finish on the old connection while new turns route to the reloaded plugin and resume the same ACP session)
- automatic reconnect, resume, bounded history-replay fallback, and LRU idle session eviction

Not implemented: URL-mode elicitation, MCP server injection/pass-through, and `authenticate`
beyond the configured `authMethod`.

### Model and thinking-level selection

OpenCode reads the ACP `session/new` `configOptions` and finds select options
with `category: "model"` (or `id: "model"`) and `category: "thought_level"`
(for example `thought_level` or `effort`). Use `acp_models` to list the
advertised values. `acp_model` selects a model and/or thinking level for a
conversation by calling ACP `session/set_config_option`; it takes effect on the
next remote prompt. `acp_prompt` also accepts `model` and `thoughtLevel`.

When the ACP agent is another OpenCode process, the plugin sets
`OPENCODE_ACP_CLIENT=1` on it. The nested plugin then skips model discovery and
provider registration, preventing recursive `opencode acp` spawning.

## Usage

From an OpenCode session, just ask:

> Use the acp agent to review this repo's error handling.

### ACP as a provider (normal models)

The plugin registers each configured ACP agent as an in-process AI SDK v3
provider (`aisdk:opencode-pure-acp`) emitting native reasoning, text, and
provider-executed tool-call / tool-result stream parts directly into OpenCode
(no HTTP proxy). Models appear in `/models` in two forms:

- `acp/<agent>` — use the agent's current/default model.
- `acp/<agent>::<remote model>` — select a specific model advertised by that
  agent, for example `acp/opencode::anthropic/claude-opus-5`. The `::` separator
  keeps remote model IDs containing `/` intact.

Advertised thinking levels are registered as OpenCode model variants so they can
be selected in the TUI or CLI.

With the default `opencode` agent:

```sh
opencode run --model acp/opencode "Review this repo's error handling."
opencode run --model acp/opencode::anthropic/claude-opus-5 "Now use Opus."
```

Disable provider registration while keeping the `acp_*` tools with:

```jsonc
{
  "plugins": [
    {
      "package": "./plugins/opencode-pure-acp",
      "options": {
        "provider": { "enabled": false }
      }
    }
  ]
}
```

Because the remote ACP agent has its own tools, OpenCode tool calling is
disabled for `acp/*` models and standard ACP `ToolCall` updates (`kind`,
`title`, `locations`, `content`) are mapped directly onto OpenCode's TUI tool
widgets. OpenCode session IDs and variants are forwarded via `x-acp-session`,
`x-acp-kind`, and `x-acp-thought-level` headers so follow-ups in the same
OpenCode session continue the remote conversation, while auxiliary requests
(such as title generation) use isolated ephemeral sessions.

### Direct tool calls (Code Mode)

Inside OpenCode, Code Mode calls the ACP client directly, with no model deciding
what to do with the answer:

```js
await tools.acp.prompt({ prompt: "Summarize the architecture", session: "review" })
await tools.acp.agents()
await tools.acp.models({ agent: "opencode" })
await tools.acp.model({ agent: "opencode", session: "review", model: "opencode/big-pickle", thoughtLevel: "high" })
await tools.acp.sessions({})
await tools.acp.cancel({ agent: "opencode", session: "review", reset: true })
```

### Direct CLI (no OpenCode model, own ACP session)

```sh
cd ~/.config/opencode/plugins/opencode-pure-acp

bun bin/acp.ts "Summarize this repo" --session review
bun bin/acp.ts --agent opencode --file README.md "Critique this text"
bun bin/acp.ts --models               # list remote model values and thinking levels
bun bin/acp.ts --model opencode/big-pickle --thinking high "Reply with OK"
bun bin/acp.ts --json "Reply with OK"
bun bin/acp.ts -i                    # REPL; Ctrl+C cancels the running turn
```

Flags: `--agent/-a`, `--session/-s`, `--cwd/-C`, `--file/-f`, `--model/-m`,
`--thinking/-t`, `--models`, `--timeout`, `--new`, `--json`, `--interactive/-i`.
`OPENCODE_ACP_PERMISSION=deny` makes the CLI reject remote tool calls.

The CLI reads `acp.json` for agents. The server plugin reads its options from
`opencode.jsonc` (with `acp.json` as defaults), and each front end keeps its own
session map, so a REPL label and an OpenCode session label are independent even
when the text matches.

## Development

```sh
cd ~/.config/opencode/plugins/opencode-pure-acp
npm install
npx tsc --noEmit
bun test
```

Plugin logs are prefixed with `[opencode-pure-acp]` in
`~/.local/share/opencode/log/opencode.log`.
