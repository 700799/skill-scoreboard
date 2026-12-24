"""Live runner: drives `claude -p` as a subprocess and captures the event stream.

The Control arm passes ``--disable-slash-commands``, which is what actually
turns skills off: ``--bare`` only skips hooks, LSP, and plugin credentials —
its own help notes that "Skills still resolve via /skill-name", so it would
leak the very thing the baseline is meant to exclude. Treatment loads the skill
injected into the workspace's ``.claude/skills/`` by
:func:`skill_scoreboard.runner.workspace.inject_skill`.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from skill_scoreboard.host_access import find_host_access
from skill_scoreboard.isolation import (
    IsolationError,
    IsolationMode,
    isolated_agent,
    run_process,
    should_isolate,
)
from skill_scoreboard.models.task import RunLimits
from skill_scoreboard.models.trajectory import Trajectory
from skill_scoreboard.runner import guard
from skill_scoreboard.runner.ndjson import parse_events
from skill_scoreboard.safe_fs import write_new


def refuse_host_access(workspace: Path, limits: RunLimits) -> None:
    """Raise if anything in ``workspace`` would get a shell on this machine."""
    if reasons := find_host_access(workspace, limits):
        raise IsolationError(
            "refusing to run: this would execute commands on your machine, as you.\n"
            + "".join(f"  - {reason}\n" for reason in reasons)
            + "Pass --isolation strict to run it contained, or --isolation off if you trust it."
        )


def _skill_grants(workspace: Path) -> list[str]:
    """Permission to load each skill installed in ``workspace``.

    The CLI asks before running a skill that has ``allowed-tools``, and headless
    there is nobody to answer, so without this the skill under test never loads.
    Names that could end the rule and start another are left ungranted.
    """
    installed = sorted((workspace / ".claude" / "skills").glob("*/SKILL.md"))
    names = [path.parent.name for path in installed]
    return [f"Skill({name})" for name in names if re.fullmatch(r"[\w.-]+( [\w.-]+)*", name)]


class ClaudeCliRunner:
    def __init__(
        self,
        *,
        claude_bin: str = "claude",
        permission_mode: str = "acceptEdits",
        extra_args: list[str] | None = None,
        isolation: IsolationMode = "auto",
    ) -> None:
        """``permission_mode`` defaults to ``acceptEdits`` so headless runs can
        edit files in their disposable sandbox without prompting.
        ``bypassPermissions`` is deliberately not the default: it maps to
        ``--dangerously-skip-permissions``, which the CLI refuses to run as
        root. Pass ``""`` to omit the flag entirely.

        ``isolation`` is described in :mod:`skill_scoreboard.isolation`.
        """
        self.isolation: IsolationMode = isolation
        self.claude_bin = claude_bin
        self.permission_mode = permission_mode
        self.extra_args = list(extra_args or [])

    def _build_argv(
        self, limits: RunLimits, workspace: Path, *, no_skills: bool, guarded: bool = False
    ) -> list[str]:
        """The command line, without the prompt: that goes to stdin.

        A prompt passed as an argument is parsed as an option when it starts
        with a dash. ``--flag=value`` keeps task-supplied values from being read
        as options for the same reason.
        """
        argv = [
            self.claude_bin,
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--max-turns",
            str(limits.max_turns),
            "--max-budget-usd",
            str(limits.max_budget_usd),
        ]
        if self.permission_mode:
            argv += ["--permission-mode", self.permission_mode]
        if limits.model:
            argv += [f"--model={limits.model}"]
        if no_skills:
            # Control arm: the only flag that genuinely stops skills loading.
            argv += ["--disable-slash-commands"]
        granted = [*limits.allowed_tools, *([] if no_skills else _skill_grants(workspace))]
        if granted:
            argv += [f"--allowedTools={','.join(granted)}"]
        if limits.disallowed_tools:
            argv += [f"--disallowedTools={','.join(limits.disallowed_tools)}"]
        if guarded:
            argv += [f"--settings={guard.settings(workspace)}"]
        argv += self.extra_args
        return argv

    def run(
        self,
        prompt: str,
        workspace: Path,
        limits: RunLimits,
        *,
        no_skills: bool = False,
        raw_out: Path | None = None,
    ) -> Trajectory:
        started = time.monotonic()
        timeout = limits.timeout_seconds
        try:
            if self.isolation == "strict" and should_isolate("strict"):
                argv = self._build_argv(limits, workspace, no_skills=no_skills)
                with isolated_agent(argv, workspace) as (command, env):
                    result = run_process(
                        command, cwd=workspace, timeout=timeout, env=env, stdin=prompt,
                        output_limit=None,
                    )  # fmt: skip
            else:
                guarded = self.isolation != "off"
                if guarded:
                    refuse_host_access(workspace, limits)
                argv = self._build_argv(limits, workspace, no_skills=no_skills, guarded=guarded)
                result = run_process(
                    argv, cwd=workspace, timeout=timeout, stdin=prompt, output_limit=None
                )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"claude CLI not found ({self.claude_bin!r}); install it or use --runner replay"
            ) from exc
        duration = time.monotonic() - started

        if raw_out is not None:
            write_new(raw_out, result.stdout)

        trajectory = parse_events(
            result.stdout.splitlines(),
            source="live",
            raw_path=str(raw_out) if raw_out else None,
        )
        trajectory.outcome.duration_seconds = duration
        if result.timed_out:
            trajectory.outcome.subtype = "error_timeout"
            trajectory.outcome.error = f"killed after {limits.timeout_seconds}s"
        elif trajectory.outcome.subtype == "missing_result" and result.returncode != 0:
            trajectory.outcome.subtype = "error_cli"
            trajectory.outcome.error = result.stderr.strip()[-2000:] or (
                f"claude exited {result.returncode} with no result event"
            )
        return trajectory
