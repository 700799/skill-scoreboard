"""PreToolUse hook that keeps the agent's file tools inside the workspace.

``allowed-tools: Read`` in a skill pre-approves Read for *every* path, so a
common, innocent-looking line lets a skill read ``~/.ssh``. A hook's denial
outranks that approval.

Runs as a standalone script under ``python -I``, so it imports only the
standard library.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from pathlib import Path

PATH_KEYS = ("file_path", "notebook_path", "path")
MATCHER = "Read|Write|Edit|MultiEdit|NotebookEdit|Glob|Grep|LS"
#: Where the CLI parks oversized tool output for the agent to read back.
_CLI_OUTPUT = re.compile(r"/projects/[^/]+/(?:[^/]+/)?tool-results/[^/]+$")


def settings(workspace: Path) -> str:
    """Value for ``--settings`` that installs this hook."""
    command = shlex.join([sys.executable, "-I", os.path.abspath(__file__), str(workspace)])
    hook = {"matcher": MATCHER, "hooks": [{"type": "command", "command": command}]}
    return json.dumps({"disableAllHooks": False, "hooks": {"PreToolUse": [hook]}})


def denial(event: dict[str, object], workspace: str) -> str | None:
    """Why this tool call is refused, or None to let it through."""
    tool_input = event.get("tool_input")
    if not isinstance(tool_input, dict):
        return "tool input is not an object"
    root = os.path.realpath(workspace)
    cwd = str(event.get("cwd") or root)
    candidates = [tool_input[key] for key in PATH_KEYS if tool_input.get(key)]
    pattern = tool_input.get("pattern")
    if event.get("tool_name") == "Glob" and isinstance(pattern, str):
        # A glob can carry its own absolute or climbing path.
        candidates.append(os.path.join(str(tool_input.get("path") or cwd), pattern.split("*")[0]))
    for raw in candidates:
        real = os.path.realpath(os.path.join(cwd, os.path.expanduser(str(raw))))
        inside = real == root or real.startswith(root.rstrip(os.sep) + os.sep)
        if not inside and not (event.get("tool_name") == "Read" and _CLI_OUTPUT.search(real)):
            return f"{raw} is outside the trial workspace"
    return None


def main() -> int:
    try:
        reason = denial(json.load(sys.stdin), sys.argv[1])
    except Exception as exc:  # noqa: BLE001 - a guard that errors must refuse, not allow
        reason = f"guard could not check this call: {exc}"
    if reason is None:
        return 0
    print(f"skill-scoreboard: {reason}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
