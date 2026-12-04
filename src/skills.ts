import { promises as fs } from "node:fs"
import { tmpdir } from "node:os"
import { join, sep } from "node:path"

export interface OpenCodeSkillLike {
  id: string
  name?: string
  description?: string
  autoinvoke?: boolean
  path?: string
  content?: string
}

export interface MirroredSkills {
  /** Temporary root containing `.agents/skills/<id>/SKILL.md`, passed via ACP `additionalDirectories`. */
  dir?: string
  /** Set of skill IDs that were mirrored (or already live under `.agents/skills`). */
  skillIds: Set<string>
  /** Number of skills written to the mirror directory. */
  mirroredCount: number
  /** Clean up the temporary mirror directory. */
  dispose: () => Promise<void>
}

const PORTABLE_SKILL_ID = /^[a-z0-9][a-z0-9._-]*$/

/**
 * Mirrors OpenCode-registered skills into a temporary `.agents/skills/<id>/SKILL.md`
 * directory so ACP agents that advertise `sessionCapabilities.additionalDirectories`
 * can discover them with their native skill loader — without injecting any MCP server.
 */
export async function mirrorOpenCodeSkills(
  skills: ReadonlyArray<OpenCodeSkillLike>,
  options?: {
    allowlist?: string[]
    parentDir?: string
  },
): Promise<MirroredSkills> {
  const skillIds = new Set<string>()
  const allow = options?.allowlist ? new Set(options.allowlist) : undefined
  const toMirror: Array<{ id: string; content: string }> = []

  for (const skill of skills) {
    const id = typeof skill.id === "string" ? skill.id.trim() : ""
    if (!id) continue
    skillIds.add(id)

    if (allow && !allow.has(id)) continue
    if (skill.autoinvoke === false) continue
    const description = typeof skill.description === "string" ? skill.description.trim() : ""
    if (!description) continue
    if (!PORTABLE_SKILL_ID.test(id)) continue
    if (isAlreadyAgentsSkillPath(skill.path)) continue

    let rawContent = typeof skill.content === "string" ? skill.content : ""
    if (!rawContent && skill.path) {
      try {
        rawContent = await fs.readFile(skill.path, "utf8")
      } catch {
        continue
      }
    }
    if (!rawContent.trim()) continue

    toMirror.push({
      id,
      content: ensureFrontmatter(rawContent, id, skill.name?.trim() || id, description),
    })
  }

  if (toMirror.length === 0) {
    return {
      skillIds,
      mirroredCount: 0,
      dispose: async () => {},
    }
  }

  const base = options?.parentDir ?? tmpdir()
  await fs.mkdir(base, { recursive: true })
  const root = await fs.mkdtemp(join(base, "opencode-pure-acp-skills-"))
  const skillsRoot = join(root, ".agents", "skills")

  try {
    for (const entry of toMirror) {
      const skillDir = join(skillsRoot, entry.id)
      await fs.mkdir(skillDir, { recursive: true })
      await fs.writeFile(join(skillDir, "SKILL.md"), entry.content, "utf8")
    }
  } catch (error) {
    await fs.rm(root, { recursive: true, force: true }).catch(() => {})
    throw error
  }

  let disposed = false
  return {
    dir: root,
    skillIds,
    mirroredCount: toMirror.length,
    dispose: async () => {
      if (disposed) return
      disposed = true
      await fs.rm(root, { recursive: true, force: true }).catch(() => {})
    },
  }
}

function isAlreadyAgentsSkillPath(skillPath: string | undefined): boolean {
  if (!skillPath) return false
  const normalized = skillPath.replaceAll("\\", "/")
  return normalized.includes("/.agents/skills/") || normalized.endsWith("/.agents/skills") || skillPath.includes(`${sep}.agents${sep}skills${sep}`)
}

function ensureFrontmatter(content: string, id: string, name: string, description: string): string {
  if (/^---\r?\n[\s\S]*?\r?\n---(?:\r?\n|$)/.test(content)) {
    return content
  }
  const safeName = yamlScalar(name || id)
  const safeDescription = yamlScalar(description)
  return `---\nname: ${safeName}\ndescription: ${safeDescription}\n---\n\n${content}`
}

function yamlScalar(value: string): string {
  const singleLine = value.replace(/\s+/g, " ").trim()
  return JSON.stringify(singleLine)
}
