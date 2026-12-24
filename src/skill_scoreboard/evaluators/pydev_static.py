"""Static quality gate: ruff and mypy over the final workspace state."""

from __future__ import annotations

import json
import os
import tempfile
import tomllib
from pathlib import Path

from skill_scoreboard.evaluators.base import EvalContext, register
from skill_scoreboard.isolation import run_grader
from skill_scoreboard.models.results import EvalResult
from skill_scoreboard.models.task import PydevStaticEval

_SUBPROCESS_TIMEOUT = 120
#: Files each linter would read from the workspace root, in its own precedence.
_CONFIG_FILES = {
    "ruff": (".ruff.toml", "ruff.toml", "pyproject.toml"),
    "mypy": ("mypy.ini", ".mypy.ini", "pyproject.toml", "setup.cfg"),
}


def _task_config(linter: str, ctx: EvalContext, into: Path) -> Path | None:
    """The linter config the *task* shipped, copied out of the agent's reach.

    The agent can edit the one in the workspace: a two-line ruff.toml turns every
    rule off, and a mypy.ini can name a plugin, which mypy imports and runs.
    """
    for name in _CONFIG_FILES[linter]:
        content = ctx.task.workspace.initial_files.get(name)
        if content is None:
            continue
        if name == "pyproject.toml":
            try:
                if linter not in tomllib.loads(content).get("tool", {}):
                    continue
            except tomllib.TOMLDecodeError:
                continue
        if name == "setup.cfg" and "[mypy" not in content:
            continue
        copy = into / name
        copy.write_text(content, encoding="utf-8")
        return copy
    return None


def _ruff_args(config: Path | None, strict: bool) -> list[str]:
    # --no-cache keeps the graded workspace free of .ruff_cache artifacts.
    args = ["ruff", "check", "--no-cache", "--output-format", "json", "--exclude", ".claude"]
    args += ["--config", str(config)] if config else ["--isolated"]
    if strict:
        args += ["--select", "E,W,F,I,N,UP,B,SIM,C4"]
    return args


def _mypy_args(config: Path | None, strict: bool) -> list[str]:
    # Missing third-party stubs are tolerated: eval workspaces have no venv of
    # their own, so import resolution errors would swamp real findings.
    args = ["mypy", "--no-error-summary", "--ignore-missing-imports", "--exclude", r"\.claude"]
    args += [f"--config-file={config or ''}", f"--cache-dir={os.devnull}"]
    return [*args, "--strict"] if strict else args


def _ruff_messages(stdout: str) -> list[str] | None:
    try:
        diagnostics = json.loads(stdout or "[]")
    except json.JSONDecodeError:
        return None
    return [
        f"{d.get('filename', '?')}:{(d.get('location') or {}).get('row', '?')} "
        f"{d.get('code', '?')} {d.get('message', '')}"
        for d in diagnostics
        if isinstance(d, dict)
    ]


def _issues(linter: str, spec: PydevStaticEval, ctx: EvalContext) -> list[str] | str:
    """The issues found, or a string saying why the linter did not run."""
    with tempfile.TemporaryDirectory(prefix="skill-scoreboard-lint-") as scratch:
        config = _task_config(linter, ctx, Path(scratch))
        build = _ruff_args if linter == "ruff" else _mypy_args
        try:
            result = run_grader(
                [*build(config, spec.strict), "--", *spec.paths],
                workspace=ctx.workspace,
                mode=ctx.isolation,
                timeout=_SUBPROCESS_TIMEOUT,
                safe_path=True,
                read_only=[Path(scratch)],
            )
        except OSError as exc:
            return str(exc)
    if result.timed_out:
        return f"did not finish within {_SUBPROCESS_TIMEOUT}s"
    if linter == "ruff":
        messages = _ruff_messages(result.stdout)
    else:
        messages = [line for line in result.stdout.splitlines() if ": error:" in line]
    # A non-zero exit that names no issue means the linter failed, which must not
    # read as "no issues".
    if messages is None or (result.returncode != 0 and not messages):
        output = (result.stderr or result.stdout).strip()
        return output[-300:] or f"exited {result.returncode}"
    return messages


@register("pydev_static")
def evaluate(spec: PydevStaticEval, ctx: EvalContext) -> EvalResult:
    details: dict[str, object] = {}
    total_issues = 0
    failures: list[str] = []
    for linter in spec.linters:
        outcome = _issues(linter, spec, ctx)
        if isinstance(outcome, str):
            failures.append(linter)
            details[linter] = {"error": outcome}
            continue
        total_issues += len(outcome)
        details[linter] = {"issues": len(outcome), "messages": outcome[:10]}

    if failures:
        return EvalResult(
            name="pydev_static",
            passed=False,
            score=0.0,
            required=spec.required,
            details=details,
        )
    return EvalResult(
        name="pydev_static",
        passed=total_issues == 0,
        score=1.0 if total_issues == 0 else max(0.0, 1.0 - 0.1 * total_issues),
        required=spec.required,
        details=details,
    )
