"""Functional gate: run pytest inside the final workspace."""

from __future__ import annotations

import re

from skill_scoreboard.evaluators.base import EvalContext, register
from skill_scoreboard.isolation import run_grader
from skill_scoreboard.models.results import EvalResult
from skill_scoreboard.models.task import PydevTestsEval

_SUBPROCESS_TIMEOUT = 300


@register("pydev_tests")
def evaluate(spec: PydevTestsEval, ctx: EvalContext) -> EvalResult:
    """Run the suite. This executes code the agent wrote, so it runs isolated."""
    args = ["pytest", "-q", "-p", "no:cacheprovider", "--ignore", ".claude", "--", *spec.test_paths]
    try:
        # The workspace stays importable: tests rely on `import app`.
        result = run_grader(
            args,
            workspace=ctx.workspace,
            mode=ctx.isolation,
            timeout=_SUBPROCESS_TIMEOUT,
            safe_path=False,
        )
    except OSError as exc:
        return _failed(spec, f"pytest could not run: {exc}")
    if result.timed_out:
        return _failed(spec, f"pytest did not finish within {_SUBPROCESS_TIMEOUT}s")

    tail = "\n".join(result.stdout.splitlines()[-15:])
    passed_count = sum(int(n) for n in re.findall(r"(\d+) passed", tail))
    failed_count = sum(int(n) for n in re.findall(r"(\d+) (?:failed|error)", tail))
    total = passed_count + failed_count
    # Exit code 0 alone proves nothing: `os._exit(0)` in a conftest.py produces it
    # without running a test.
    all_pass = result.returncode == 0 and passed_count > 0 and failed_count == 0
    return EvalResult(
        name="pydev_tests",
        passed=all_pass if spec.require_all_pass else passed_count > 0,
        score=passed_count / total if total else 0.0,
        required=spec.required,
        details={
            "returncode": result.returncode,
            "passed": passed_count,
            "failed": failed_count,
            "isolated": result.isolated,
            "summary": tail,
        },
    )


def _failed(spec: PydevTestsEval, error: str) -> EvalResult:
    return EvalResult(
        name="pydev_tests",
        passed=False,
        score=0.0,
        required=spec.required,
        details={"error": error},
    )
