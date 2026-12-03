# skills.py - folder-based skills (skills/<name>/SKILL.md + optional scripts/).
import json
from pathlib import Path

SKILLS_DIR = Path("skills")


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    """Minimal YAML-frontmatter parser (no external dependencies)."""
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta = {}
    for line in parts[1].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return meta, parts[2].strip()


def discover_skills() -> dict[str, dict]:
    """Scan skills/*/SKILL.md at runtime. Deleting a folder removes the skill."""
    found = {}
    if not SKILLS_DIR.exists():
        return found
    for skill_file in sorted(SKILLS_DIR.glob("*/SKILL.md")):
        folder = skill_file.parent
        meta, body = _parse_frontmatter(skill_file.read_text(encoding="utf-8"))
        name = meta.get("name", folder.name)
        desc = meta.get("description", "No description provided.")
        scripts = [p.name for p in sorted((folder / "scripts").glob("*")) if p.is_file()] \
            if (folder / "scripts").exists() else []
        found[name] = {
            "name": name,
            "description": desc,
            "body": body,
            "scripts": scripts,
            "path": str(folder),
        }
    return found


def skills_index_prompt() -> str:
    """Compact one-line-per-skill index placed in the system prompt."""
    skills = discover_skills()
    if not skills:
        return ""
    lines = ["Available skills (call load_skill(name) when a task matches):"]
    for s in skills.values():
        lines.append(f"- {s['name']}: {s['description']}")
    return "\n".join(lines)


def load_skill(name: str) -> str:
    skills = discover_skills()
    if name not in skills:
        return json.dumps({
            "ok": False,
            "error_type": "not_found",
            "message": f"Unknown skill '{name}'. Available: {sorted(skills)}",
        })
    s = skills[name]
    return json.dumps({
        "ok": True,
        "name": s["name"],
        "instructions": s["body"],
        "scripts": s["scripts"],
    }, ensure_ascii=False)