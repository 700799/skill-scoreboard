"""Evaluator registry: importing this package registers all built-in evaluators."""

from skill_scoreboard.evaluators import (  # noqa: F401  (registration side effects)
    ast_assertions,
    llm_judge,
    pydev_static,
    pydev_tests,
    sandbox_escape,
    skill_activation,
    trajectory_efficiency,
)
from skill_scoreboard.evaluators.base import (
    EvalContext,
    get_evaluator,
    register,
    registered_types,
)
from skill_scoreboard.isolation import IsolationError
from skill_scoreboard.models.results import EvalResult
from skill_scoreboard.models.task import TaskSpec


def run_evaluations(task: TaskSpec, ctx: EvalContext) -> list[EvalResult]:
    results: list[EvalResult] = []
    for spec in task.evaluations:
        try:
            results.append(get_evaluator(spec.type)(spec, ctx))
        except IsolationError:
            raise
        except Exception as exc:  # noqa: BLE001 - inputs are agent-controlled
            # One hostile file must not discard every other result in the run.
            results.append(
                EvalResult(
                    name=spec.type,
                    passed=False,
                    score=0.0,
                    required=spec.required,
                    details={"error": f"evaluator failed: {type(exc).__name__}: {exc}"},
                )
            )
    return results


__all__ = [
    "EvalContext",
    "get_evaluator",
    "register",
    "registered_types",
    "run_evaluations",
]
