"""Did the agent actually invoke the target skill, or bypass it?"""

from __future__ import annotations

from skill_scoreboard.evaluators.base import EvalContext, register
from skill_scoreboard.models.results import EvalResult
from skill_scoreboard.models.task import SkillActivationEval


@register("skill_activation")
def evaluate(spec: SkillActivationEval, ctx: EvalContext) -> EvalResult:
    activations = ctx.trajectory.skill_activations()
    activated = spec.expected in activations
    details: dict[str, object] = {"expected": spec.expected, "activations": activations}
    if refused := [name for name, loaded in ctx.trajectory.skill_calls() if not loaded]:
        details["refused"] = refused
    return EvalResult(
        name="skill_activation",
        passed=activated,
        score=1.0 if activated else 0.0,
        required=spec.required,
        details=details,
    )
