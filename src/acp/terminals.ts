import { spawn, type ChildProcess } from "node:child_process"

const DEFAULT_OUTPUT_LIMIT = 1_000_000

interface ExitStatus {
  exitCode?: number | null
  signal?: string | null
}

interface Terminal {
  proc: ChildProcess
  buffer: string
  bytes: number
  truncated: boolean
  limit: number
  status?: ExitStatus
  exit: Promise<ExitStatus>
  finish: (status: ExitStatus) => void
}

export interface TerminalCreateInput {
  command: string
  args?: string[]
  env?: Array<{ name: string; value: string }>
  cwd?: string
  outputByteLimit?: number
}

/**
 * Implements the client side `terminal/*` methods of ACP. Agents use these to run
 * commands through the client instead of spawning them themselves.
 */
export class TerminalManager {
  #next = 1
  #terminals = new Map<string, Terminal>()
  #releasedSnapshots = new Map<string, { output: string; truncated: boolean; exitStatus?: ExitStatus }>()

  create(input: TerminalCreateInput): { terminalId: string } {
    const terminalId = `term_${this.#next++}_${Math.random().toString(36).slice(2, 8)}`
    const limit = input.outputByteLimit && input.outputByteLimit > 0 ? input.outputByteLimit : DEFAULT_OUTPUT_LIMIT
    const env = { ...process.env, ...envArrayToObject(input.env) }

    const proc = spawn(input.command, input.args ?? [], {
      cwd: input.cwd,
      env,
      shell: false,
      detached: process.platform !== "win32",
      stdio: ["ignore", "pipe", "pipe"],
    })

    let finish!: (status: ExitStatus) => void
    const exit = new Promise<ExitStatus>((resolve) => {
      finish = resolve
    })

    const terminal: Terminal = { proc, buffer: "", bytes: 0, truncated: false, limit, exit, finish }
    this.#terminals.set(terminalId, terminal)

    const append = (chunk: Buffer) => {
      if (!this.#terminals.has(terminalId)) return
      terminal.bytes += chunk.byteLength
      terminal.buffer += chunk.toString("utf8")
      if (terminal.bytes > limit) {
        terminal.truncated = true
        // Keep the tail so the most recent output (usually the error) survives.
        const keep = Math.max(1024, Math.floor(limit / 2))
        terminal.buffer = terminal.buffer.slice(-keep)
        terminal.bytes = Buffer.byteLength(terminal.buffer)
      }
    }

    proc.stdout?.on("data", append)
    proc.stderr?.on("data", append)
    proc.on("error", (error) => {
      append(Buffer.from(`\n[terminal error] ${error.message}\n`))
      terminal.status = { exitCode: 1, signal: null }
      terminal.finish(terminal.status)
    })
    proc.on("exit", (code, signal) => {
      terminal.status = { exitCode: code, signal }
      terminal.finish(terminal.status)
    })

    return { terminalId }
  }

  output(terminalId: string): { output: string; truncated: boolean; exitStatus?: ExitStatus } {
    const terminal = this.#require(terminalId)
    return {
      output: terminal.buffer,
      truncated: terminal.truncated,
      ...(terminal.status ? { exitStatus: terminal.status } : {}),
    }
  }

  /** Non-throwing read of live or recently released terminal output for UI rendering. */
  peek(terminalId: string): { output: string; truncated: boolean; exitStatus?: ExitStatus } | undefined {
    const terminal = this.#terminals.get(terminalId)
    if (terminal) {
      return {
        output: terminal.buffer,
        truncated: terminal.truncated,
        ...(terminal.status ? { exitStatus: terminal.status } : {}),
      }
    }
    return this.#releasedSnapshots.get(terminalId)
  }

  async waitForExit(terminalId: string): Promise<ExitStatus> {
    return this.#require(terminalId).exit
  }

  kill(terminalId: string): void {
    const terminal = this.#require(terminalId)
    this.#signal(terminal, "SIGTERM")
  }

  release(terminalId: string): void {
    const terminal = this.#terminals.get(terminalId)
    if (!terminal) return
    this.#signal(terminal, "SIGTERM")
    // Keep a bounded snapshot so embedded terminal tool results can still display output after release.
    const snapshotOutput = terminal.buffer.length > 32_000 ? terminal.buffer.slice(-32_000) : terminal.buffer
    this.#releasedSnapshots.set(terminalId, {
      output: snapshotOutput,
      truncated: terminal.truncated || terminal.buffer.length > 32_000,
      ...(terminal.status ? { exitStatus: terminal.status } : {}),
    })
    if (this.#releasedSnapshots.size > 64) {
      const oldest = this.#releasedSnapshots.keys().next().value
      if (oldest) this.#releasedSnapshots.delete(oldest)
    }
    this.#terminals.delete(terminalId)
  }

  dispose(): void {
    for (const terminalId of [...this.#terminals.keys()]) this.release(terminalId)
    this.#releasedSnapshots.clear()
  }

  #require(terminalId: string): Terminal {
    const terminal = this.#terminals.get(terminalId)
    if (!terminal) throw new Error(`Unknown terminal: ${terminalId}`)
    return terminal
  }

  #signal(terminal: Terminal, signal: NodeJS.Signals): void {
    if (terminal.status || terminal.proc.exitCode !== null) return
    const pid = terminal.proc.pid
    try {
      if (pid && process.platform !== "win32") {
        // Kill the whole process group so child shells do not survive.
        process.kill(-pid, signal)
        return
      }
    } catch {
      // fall through to killing the direct child
    }
    try {
      terminal.proc.kill(signal)
    } catch {
      // already gone
    }
  }
}

function envArrayToObject(env?: Array<{ name: string; value: string }>): Record<string, string> {
  const result: Record<string, string> = {}
  for (const entry of env ?? []) result[entry.name] = entry.value
  return result
}
