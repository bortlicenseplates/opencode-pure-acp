import { promises as fs } from "node:fs"
import { homedir } from "node:os"
import { dirname, join } from "node:path"

export interface PersistedSession {
  sessionId: string
  cwd: string
  turns: number
  createdAt: string
  updatedAt: number
  model?: string
  thoughtLevel?: string
  mode?: string
}

export interface PersistedConversation {
  count: number
  prefix: string
  updatedAt: number
}

interface StoreFile {
  sessions: Record<string, PersistedSession>
  conversations: Record<string, PersistedConversation>
}

export const DEFAULT_SESSION_STORE_PATH = join(homedir(), ".cache", "opencode-pure-acp", "sessions.json")

const writeQueues = new Map<string, Promise<void>>()
let tempSeq = 0

function enqueueWrite(path: string, work: () => Promise<void>): Promise<void> {
  const previous = writeQueues.get(path) ?? Promise.resolve()
  const next = previous.then(work, work)
  const cleanup = () => {
    if (writeQueues.get(path) === tracked) writeQueues.delete(path)
  }
  const tracked = next.then(cleanup, cleanup)
  writeQueues.set(path, tracked)
  return next
}

/**
 * Best-effort atomic JSON store for ACP session IDs and provider conversation
 * offsets, allowing sessions to resume across plugin reloads and restarts.
 */
export class SessionStore {
  readonly path: string
  readonly ttlMs: number

  constructor(options: { path?: string; ttlMs: number }) {
    this.path = options.path ?? DEFAULT_SESSION_STORE_PATH
    this.ttlMs = options.ttlMs
  }

  get enabled(): boolean {
    return this.ttlMs > 0
  }

  async getSession(key: string): Promise<PersistedSession | undefined> {
    if (!this.enabled) return undefined
    const data = await this.#read()
    const entry = data.sessions[key]
    if (!entry || typeof entry.sessionId !== "string" || !entry.sessionId) return undefined
    if (this.#isExpired(entry.updatedAt)) return undefined
    return entry
  }

  async setSession(key: string, session: Omit<PersistedSession, "updatedAt">): Promise<void> {
    if (!this.enabled) return
    await this.#mutate((data, now) => {
      data.sessions[key] = { ...session, updatedAt: now }
    })
  }

  async deleteSession(key: string): Promise<void> {
    if (!this.enabled) return
    await this.#mutate((data) => {
      delete data.sessions[key]
    })
  }

  async getConversation(key: string): Promise<PersistedConversation | undefined> {
    if (!this.enabled) return undefined
    const data = await this.#read()
    const entry = data.conversations[key]
    if (!entry || typeof entry.count !== "number" || typeof entry.prefix !== "string") return undefined
    if (this.#isExpired(entry.updatedAt)) return undefined
    return entry
  }

  async setConversation(key: string, conversation: Omit<PersistedConversation, "updatedAt">): Promise<void> {
    if (!this.enabled) return
    await this.#mutate((data, now) => {
      data.conversations[key] = { ...conversation, updatedAt: now }
    })
  }

  async deleteConversation(key: string): Promise<void> {
    if (!this.enabled) return
    await this.#mutate((data) => {
      delete data.conversations[key]
    })
  }

  #isExpired(updatedAt: number): boolean {
    return typeof updatedAt !== "number" || Date.now() - updatedAt > this.ttlMs
  }

  async #read(): Promise<StoreFile> {
    try {
      const raw = await fs.readFile(this.path, "utf8")
      const parsed = JSON.parse(raw) as Partial<StoreFile>
      return {
        sessions: isRecord(parsed?.sessions) ? (parsed.sessions as Record<string, PersistedSession>) : {},
        conversations: isRecord(parsed?.conversations)
          ? (parsed.conversations as Record<string, PersistedConversation>)
          : {},
      }
    } catch {
      return { sessions: {}, conversations: {} }
    }
  }

  async #mutate(fn: (data: StoreFile, now: number) => void): Promise<void> {
    await enqueueWrite(this.path, async () => {
      try {
        const data = await this.#read()
        const now = Date.now()
        this.#prune(data, now)
        fn(data, now)
        await fs.mkdir(dirname(this.path), { recursive: true })
        const tmpPath = `${this.path}.${process.pid}.${++tempSeq}.tmp`
        await fs.writeFile(tmpPath, JSON.stringify(data, null, 2), "utf8")
        try {
          await fs.rename(tmpPath, this.path)
        } catch (error) {
          await fs.unlink(tmpPath).catch(() => {})
          throw error
        }
      } catch {
        // Best-effort persistence; never fail a prompt because of disk state.
      }
    })
  }

  #prune(data: StoreFile, now: number): void {
    for (const [key, entry] of Object.entries(data.sessions)) {
      if (!entry || typeof entry.updatedAt !== "number" || now - entry.updatedAt > this.ttlMs) {
        delete data.sessions[key]
      }
    }
    for (const [key, entry] of Object.entries(data.conversations)) {
      if (!entry || typeof entry.updatedAt !== "number" || now - entry.updatedAt > this.ttlMs) {
        delete data.conversations[key]
      }
    }
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}
