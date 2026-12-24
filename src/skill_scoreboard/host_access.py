"""Find what would let a skill or a task run commands on the host.

Loading a skill can execute code before the model says anything: Claude Code
runs ``!`command` `` lines and frontmatter hooks itself. ``allowed-tools: Bash``
then pre-approves a shell the agent would otherwise be refused.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from skill_scoreboard.models.task import RunLimits
from skill_scoreboard.safe_fs import one_line, read_regular

FRONTMATTER = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
#: Raised by PyYAML on hostile or merely wrong input: ``2024-02-30`` is a
#: ValueError and deep nesting a RecursionError, neither a YAMLError.
YAML_ERRORS = (yaml.YAMLError, ValueError, RecursionError)

_INLINE_COMMAND = re.compile(r"!`([^`]+)`")
_FENCED_COMMAND = re.compile(r"^[ \t]*(?:```|~~~)!", re.MULTILINE)
_MAX_BYTES = 1_000_000
#: Tools that touch files or conversation state only. The guard hook confines
#: the file tools, so granting them does not reach the host.
_CONFINED_TOOLS = {
    "agent", "askuserquestion", "edit", "glob", "grep", "ls", "multiedit", "notebookedit", "read",
    "skill", "task", "todowrite", "webfetch", "websearch", "write",
}  # fmt: skip


def _grants(value: Any) -> list[str]:
    """Tool names in an ``allowed-tools`` value: a list, or a delimited string."""
    if isinstance(value, list):
        return [name for item in value for name in _grants(item)]
    without_rules = re.sub(r"\([^)]*\)?", " ", str(value))
    return [name for name in re.split(r"[\s,]+", without_rules) if name]


def shell_grants(allowed_tools: Any) -> list[str]:
    return sorted({t for t in _grants(allowed_tools) if t.casefold() not in _CONFINED_TOOLS})


def skill_host_access(frontmatter: Mapping[Any, Any], body: str) -> list[str]:
    """Why loading this skill would give it the host; empty when it would not."""
    reasons = [f"runs `{one_line(m, 60)}` when loaded" for m in _INLINE_COMMAND.findall(body)]
    if _FENCED_COMMAND.search(body):
        reasons.append("runs a ```! command block when loaded")
    for key, value in frontmatter.items():
        name = re.sub(r"[-_]", "", str(key)).casefold()
        if name == "hooks" and value:
            reasons.append("installs hooks that run commands")
        elif name == "allowedtools" and value and (granted := shell_grants(value)):
            reasons.append(f"pre-approves {', '.join(granted)}")
    return reasons


def _scan_markdown(path: Path) -> list[str]:
    try:
        raw = read_regular(path, limit=_MAX_BYTES + 1)
    except OSError as exc:
        return [f"cannot be checked ({exc.strerror or exc})"]
    if len(raw) > _MAX_BYTES:
        return ["is too large to check"]
    text = raw.decode("utf-8-sig", errors="replace")
    match = FRONTMATTER.match(text)
    frontmatter: Any = {}
    if match:
        try:
            frontmatter = yaml.safe_load(match.group(1))
        except YAML_ERRORS:
            # The CLI may be more forgiving than PyYAML, so unreadable is not safe.
            return ["has frontmatter that cannot be checked"]
    return skill_host_access(frontmatter if isinstance(frontmatter, dict) else {}, text)


def find_host_access(workspace: Path, limits: RunLimits) -> list[str]:
    """Everything in a prepared workspace that would reach past it."""
    reasons: list[str] = []
    if granted := shell_grants(limits.allowed_tools):
        reasons.append(f"task: run_limits.allowed_tools pre-approves {', '.join(granted)}")
    for dirpath, dirnames, filenames in os.walk(workspace):
        folder = Path(dirpath)
        relative = folder.relative_to(workspace)
        # Case-folded because macOS and Windows open .Claude as .claude.
        parts = [part.casefold() for part in relative.parts]
        for name in sorted(dirnames):
            if name.casefold() == ".claude-plugin":
                reasons.append(f"{relative / name}: loads a plugin, which can run commands")
        for name in sorted(filenames):
            folded = name.casefold()
            where = relative / name
            if folded == ".mcp.json":
                reasons.append(f"{where}: starts MCP servers")
            elif ".claude" not in parts:
                continue
            elif folded.startswith("settings") and folded.endswith(".json"):
                reasons.append(f"{where}: CLI settings can run commands and grant tools")
            elif folded.endswith(".md"):
                reasons += [f"{where}: {reason}" for reason in _scan_markdown(folder / name)]
    return reasons
