"""`skill-scoreboard` — command-line entry point for skill-scoreboard."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from skill_scoreboard import __version__, config
from skill_scoreboard.ab import DEFAULT_TRIALS, run_ab, utc_now
from skill_scoreboard.isolation import (
    ISOLATION_MODES,
    IsolationMode,
    bwrap_path,
    container_exposure,
    container_kind,
    should_isolate,
)
from skill_scoreboard.llm import JsonCaller, default_caller
from skill_scoreboard.models.portfolio import (
    AuditReport,
    CriticReport,
    MiningReport,
    SkillMeta,
    TriggerReport,
)
from skill_scoreboard.models.results import ABReport, TaskReport
from skill_scoreboard.models.task import LoadedTask, RunLimits, load_task
from skill_scoreboard.portfolio import (
    build_scorecard,
    cluster_overlaps,
    critique_all,
    lint_all,
    load_probes,
    mine_sessions,
    run_triggers,
)
from skill_scoreboard.portfolio.skills import parse_skill, scan_library
from skill_scoreboard.portfolio.triggers import cross_activation_pairs
from skill_scoreboard.report import render_ab_report, render_leaderboard, render_task_report
from skill_scoreboard.runner.base import AgentRunner
from skill_scoreboard.runner.claude_cli import ClaudeCliRunner, refuse_host_access
from skill_scoreboard.runner.replay import ReplayRunner
from skill_scoreboard.runner.workspace import sandbox
from skill_scoreboard.runs import new_run_dir, save_json, save_meta
from skill_scoreboard.safe_fs import printable
from skill_scoreboard.trial import run_trial

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2


def _say(text: str = "", *, file: TextIO | None = None) -> None:
    """Print, without the terminal escapes a skill name or agent output can carry."""
    print(printable(text), file=file)


def _make_runner(
    kind: str, fixtures: list[str] | None, claude_bin: str, isolation: IsolationMode
) -> AgentRunner:
    if kind == "replay":
        if not fixtures:
            raise SystemExit("--runner replay needs at least one --fixture")
        return ReplayRunner([Path(f) for f in fixtures])
    return ClaudeCliRunner(claude_bin=claude_bin, isolation=isolation)


def _preflight(loaded: LoadedTask, args: argparse.Namespace) -> None:
    """Settle isolation before the first trial, so a refusal costs nothing."""
    isolated = should_isolate(args.isolation)
    if args.runner == "claude" and args.isolation == "auto":
        with sandbox(loaded.spec.workspace, skill_path=loaded.skill_path) as workspace:
            refuse_host_access(workspace, loaded.spec.run_limits)
    runs_tests = any(spec.type == "pydev_tests" for spec in loaded.spec.evaluations)
    if runs_tests and not isolated:
        _say(
            f"warning: {loaded.spec.id}: tests written by the agent will run as you, without "
            "isolation. Install bubblewrap (Linux) or run in a locked-down container.",
            file=sys.stderr,
        )
    if not isolated and (exposure := container_exposure()):
        _say(
            "warning: nothing isolates untrusted code here but the surrounding container, and it "
            "is not a strong boundary: " + "; ".join(exposure) + ". Lock it down or install "
            "bubblewrap; run 'skill-scoreboard doctor' for detail.",
            file=sys.stderr,
        )


def _discover(root: str) -> list[SkillMeta]:
    skills, skipped = scan_library(root)
    for reason in skipped:
        _say(f"skipped: {reason}", file=sys.stderr)
    return skills


def _resolve_llm(no_llm: bool) -> JsonCaller | None:
    return None if no_llm else default_caller()


def _task_paths(target: str) -> list[Path]:
    path = Path(target)
    if path.is_dir():
        return sorted(p for p in path.glob("*.y*ml"))
    return [path]


# --------------------------------------------------------------------------- validate


def cmd_validate(args: argparse.Namespace) -> int:
    errors = 0
    for raw in args.paths:
        path = Path(raw)
        if not path.exists():
            _say(f"MISSING  {path}")
            errors += 1
            continue
        kind = args.kind
        if kind == "auto":
            name = path.name.lower()
            if "probe" in name:
                kind = "probes"
            elif path.suffix.lower() == ".md":
                kind = "skill"
            else:
                kind = "task"
        try:
            if kind == "task":
                loaded = load_task(path)
                evals = ", ".join(e.type for e in loaded.spec.evaluations)
                _say(f"OK       {path}  [task {loaded.spec.id}] evaluations: {evals}")
            elif kind == "probes":
                probes = load_probes(path)
                total = sum(len(p.should_trigger) for p in probes.probes)
                _say(
                    f"OK       {path}  [probes] {len(probes.probes)} skills, "
                    f"{total} positive probes, {len(probes.shared_negatives)} shared negatives"
                )
            else:
                meta = parse_skill(path)
                _say(f"OK       {path}  [skill {meta.name}] ~{meta.token_estimate} tokens")
        except Exception as exc:  # noqa: BLE001 - report, don't traceback at the CLI
            _say(f"INVALID  {path}\n         {exc}")
            errors += 1
    return EXIT_FAILED if errors else EXIT_OK


# --------------------------------------------------------------------------- run / ab


def _apply_overrides(limits: RunLimits, args: argparse.Namespace) -> RunLimits:
    updates: dict[str, Any] = {}
    if getattr(args, "model", None):
        updates["model"] = args.model
    if getattr(args, "max_turns", None):
        updates["max_turns"] = args.max_turns
    if getattr(args, "max_budget_usd", None):
        updates["max_budget_usd"] = args.max_budget_usd
    return limits.model_copy(update=updates) if updates else limits


def cmd_run(args: argparse.Namespace) -> int:
    loaded = load_task(args.task)
    loaded.spec.run_limits = _apply_overrides(loaded.spec.run_limits, args)
    runner = _make_runner(args.runner, args.fixture, args.claude_bin, args.isolation)
    _preflight(loaded, args)
    out_dir = new_run_dir(Path(args.out_dir), loaded.spec.id)
    save_meta(
        out_dir,
        {
            "command": "run",
            "arm": args.arm,
            "runner": args.runner,
            "isolation": args.isolation,
        },
    )

    trials = [
        run_trial(
            loaded,
            runner,
            args.arm,
            index,
            llm=_resolve_llm(args.no_llm),
            out_dir=out_dir,
            keep_workspace=args.keep_workspace,
            isolation=args.isolation,
        )
        for index in range(args.trials)
    ]
    report = TaskReport(
        task_id=loaded.spec.id,
        skill_name=loaded.skill_name,
        arm=args.arm,
        trials=trials,
        generated_at=utc_now(),
    )
    save_json(report, out_dir / "run_report.json")
    markdown = render_task_report(report)
    (out_dir / "report.md").write_text(markdown, encoding="utf-8")
    _say(markdown)
    _say(f"\nArtifacts: {out_dir}")
    return EXIT_OK if all(t.passed for t in trials) else EXIT_FAILED


def cmd_ab(args: argparse.Namespace) -> int:
    llm = _resolve_llm(args.no_llm)
    overall_ok = True
    tasks = [load_task(task_path) for task_path in _task_paths(args.task)]
    for loaded in tasks:
        loaded.spec.run_limits = _apply_overrides(loaded.spec.run_limits, args)
        _preflight(loaded, args)
    for loaded in tasks:
        runners: dict[str, AgentRunner] = {
            "control": _make_runner(
                args.runner, args.control_fixture, args.claude_bin, args.isolation
            ),
            "treatment": _make_runner(
                args.runner, args.treatment_fixture, args.claude_bin, args.isolation
            ),
        }
        out_dir = new_run_dir(Path(args.out_dir), loaded.spec.id)
        save_meta(
            out_dir,
            {
                "command": "ab",
                "runner": args.runner,
                "trials": args.trials,
                "isolation": args.isolation,
            },
        )
        report = run_ab(
            loaded,
            runners,  # type: ignore[arg-type]
            trials=args.trials,
            llm=llm,
            out_dir=out_dir,
            keep_workspace=args.keep_workspace,
            isolation=args.isolation,
        )
        save_json(report, out_dir / "ab_report.json")
        markdown = render_ab_report(report)
        (out_dir / "report.md").write_text(markdown, encoding="utf-8")
        if args.json:
            Path(args.json).write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        if args.md:
            Path(args.md).write_text(markdown, encoding="utf-8")
        _say(markdown)
        _say(f"\nArtifacts: {out_dir}")
        overall_ok &= report.deltas.get("pass_rate_delta", 0.0) >= 0
    return EXIT_OK if overall_ok else EXIT_FAILED


def cmd_report(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    ab_path, run_path = run_dir / "ab_report.json", run_dir / "run_report.json"
    if ab_path.is_file():
        report: ABReport | TaskReport = ABReport.model_validate_json(
            ab_path.read_text(encoding="utf-8")
        )
        markdown = render_ab_report(report)  # type: ignore[arg-type]
    elif run_path.is_file():
        report = TaskReport.model_validate_json(run_path.read_text(encoding="utf-8"))
        markdown = render_task_report(report)
    else:
        _say(f"no ab_report.json or run_report.json under {run_dir}", file=sys.stderr)
        return EXIT_USAGE
    _say(report.model_dump_json(indent=2) if args.format == "json" else markdown)
    return EXIT_OK


# --------------------------------------------------------------------------- portfolio


def cmd_audit(args: argparse.Namespace) -> int:
    skills = _discover(args.skills_dir)
    if not skills:
        _say(f"no skills found under {args.skills_dir}", file=sys.stderr)
        return EXIT_USAGE
    lint_reports = lint_all(skills)
    clusters = cluster_overlaps(skills, threshold=args.similarity_threshold)

    trigger_reports: list[TriggerReport] = []
    confusion: dict[str, dict[str, int]] | None = None
    if args.probes:
        probes = load_probes(args.probes)
        mode = args.trigger_mode or probes.defaults.mode
        runner = (
            ClaudeCliRunner(claude_bin=args.claude_bin, isolation=args.isolation)
            if mode == "headless"
            else None
        )
        trigger_reports, confusion = run_triggers(
            probes,
            skills,
            mode=mode,
            llm=_resolve_llm(args.no_llm),
            runner=runner,
            trusted=args.isolation == "off",
        )

    critics: list[CriticReport] = []
    if args.critic:
        llm = _resolve_llm(args.no_llm)
        if llm is None:
            _say("--critic needs API credentials (or drop --critic)", file=sys.stderr)
            return EXIT_USAGE
        critics = critique_all(
            skills, llm, model=args.critic_model, lint_by_skill={r.skill: r for r in lint_reports}
        )

    audit = AuditReport(
        skills_dir=str(args.skills_dir),
        lint=lint_reports,
        clusters=clusters,
        triggers=trigger_reports,
        confusion=confusion,
        critics=critics,
        generated_at=utc_now(),
    )
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(audit.model_dump_json(indent=2) + "\n", encoding="utf-8")

    _say(f"# Audit: {args.skills_dir}  ({len(skills)} skills)\n")
    for lint_report in sorted(lint_reports, key=lambda r: r.score):
        _say(f"{lint_report.score:.2f}  {lint_report.skill}")
        for finding in lint_report.findings:
            _say(f"        [{finding.severity}] {finding.check}: {finding.message}")
    if clusters:
        _say("\n## Overlap clusters")
        for cluster in clusters:
            _say(f"  {', '.join(cluster.skills)}  (similarity {cluster.max_similarity:.2f})")
    if trigger_reports:
        _say("\n## Trigger accuracy")
        for trigger_report in trigger_reports:
            _say(
                f"  {trigger_report.skill}: F1 {trigger_report.f1:.2f} "
                f"(precision {trigger_report.precision:.2f}, "
                f"recall {trigger_report.recall:.2f}, tp={trigger_report.tp} "
                f"fp={trigger_report.fp} fn={trigger_report.fn})"
            )
    if critics:
        _say("\n## Critic")
        for critic in critics:
            _say(f"  {critic.score:.2f}  {critic.skill}")
            for issue in critic.issues[:5]:
                _say(f"        - {issue}")
    if args.json:
        _say(f"\nWrote {args.json}")
    return EXIT_OK


def cmd_mine(args: argparse.Namespace) -> int:
    known = None
    if args.skills_dir:
        known = [s.name for s in _discover(args.skills_dir)]
    report = mine_sessions(list(args.paths), known_skills=known)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    _say(f"# Mined {report.sessions_scanned} session transcript(s)\n")
    _say(f"{'skill':<32} {'uses':>6} {'sessions':>9} {'est tokens':>12} {'est cost':>10}")
    for usage in report.skills:
        _say(
            f"{usage.skill:<32} {usage.activations:>6} {usage.sessions:>9} "
            f"{usage.est_tokens:>12,} {usage.est_cost_usd:>10.4f}"
        )
    if args.json:
        _say(f"\nWrote {args.json}")
    return EXIT_OK


def _parse_weights(raw: str | None) -> dict[str, float] | None:
    if not raw:
        return None
    weights = dict(config.DEFAULT_WEIGHTS)
    for pair in raw.split(","):
        key, _, value = pair.partition("=")
        key = key.strip()
        if key not in weights:
            raise SystemExit(f"unknown weight {key!r}; expected one of {sorted(weights)}")
        weights[key] = float(value)
    return weights


def cmd_rank(args: argparse.Namespace) -> int:
    skills = _discover(args.skills_dir)
    if not skills:
        # An empty leaderboard with exit 0 reads to a CI gate as a clean
        # library; it almost always means the path is wrong.
        _say(f"no skills found under {args.skills_dir}", file=sys.stderr)
        return EXIT_USAGE
    lint_reports = lint_all(skills)
    clusters = cluster_overlaps(skills, threshold=args.similarity_threshold)
    trigger_reports: list[TriggerReport] = []
    critics: list[CriticReport] = []
    cross: list[tuple[str, str, float]] = []

    if args.audit:
        audit = AuditReport.model_validate_json(Path(args.audit).read_text(encoding="utf-8"))
        lint_reports = audit.lint or lint_reports
        clusters = audit.clusters or clusters
        trigger_reports = audit.triggers
        critics = audit.critics
        if audit.confusion:
            cross = cross_activation_pairs(audit.confusion)

    ab_reports: list[ABReport] = []
    if args.runs:
        from skill_scoreboard.runs import load_ab_reports

        ab_reports = load_ab_reports(Path(args.runs))

    mining = None
    if args.mine:
        mining = MiningReport.model_validate_json(Path(args.mine).read_text(encoding="utf-8"))

    report = build_scorecard(
        skills,
        lint_reports=lint_reports,
        trigger_reports=trigger_reports,
        ab_reports=ab_reports,
        critic_reports=critics,
        mining=mining,
        clusters=clusters,
        cross_activation=cross,
        weights=_parse_weights(args.weights),
    )
    if args.audit and trigger_reports:
        audit_confusion = AuditReport.model_validate_json(
            Path(args.audit).read_text(encoding="utf-8")
        ).confusion
        report.confusion = audit_confusion

    markdown = render_leaderboard(report)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(markdown, encoding="utf-8")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    _say(markdown)
    if args.md:
        _say(f"Wrote {args.md}")
    return EXIT_OK


# --------------------------------------------------------------------------- parser


def cmd_doctor(args: argparse.Namespace) -> int:
    """Report what, if anything, will contain untrusted code here.

    Exit status is 0 when something will (bubblewrap, or a container with no
    escape exposure) and non-zero when nothing reliable will, so CI can gate on
    it: ``skill-scoreboard doctor --isolation off``.
    """
    mode: IsolationMode = args.isolation
    bwrap = bwrap_path() is not None
    kind = container_kind()
    exposure = container_exposure()
    _say(f"isolation mode: {mode}")
    _say(f"bubblewrap:     {'available' if bwrap else 'NOT available'}")
    _say(f"container:      {kind or 'none recognised (bare host, or an unknown runtime)'}")
    if exposure:
        _say("boundary:       WEAK")
        for finding in exposure:
            _say(f"  - {finding}")
    else:
        _say("boundary:       no container-escape exposure detected")

    if mode == "strict" and not bwrap:
        _say("\nverdict: --isolation strict will FAIL here; bubblewrap is required but missing.")
        return EXIT_FAILED
    if bwrap and mode != "off":
        _say("\nverdict: bubblewrap will isolate untrusted code. Good.")
        return EXIT_OK
    if exposure:
        _say(
            "\nverdict: the container is the only boundary and it is not a strong one (above). "
            "Drop --privileged and CAP_SYS_ADMIN, do not mount the Docker socket, or install "
            "bubblewrap."
        )
        return EXIT_FAILED
    tail = "" if kind else " If this is not a container, untrusted code runs on the bare host."
    _say(
        "\nverdict: relying on the surrounding container as the boundary; no escape exposure "
        f"found. Not a sandbox against kernel bugs.{tail}"
    )
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skill-scoreboard",
        description="Evaluate Claude Code skills: A/B differentials, token waste, "
        "skill adherence, and whole-library ranking.",
    )
    parser.add_argument("--version", action="version", version=f"skill-scoreboard {__version__}")
    parser.add_argument(
        "--out-dir", default="runs", help="where run artifacts land (default: runs)"
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="never call the API: skips llm_judge, critic, and classifier triggers",
    )
    parser.add_argument(
        "--isolation",
        choices=ISOLATION_MODES,
        default="auto",
        help="auto: isolate graders if bubblewrap works, refuse skills that would run commands "
        "on this machine; strict: also isolate the agent, or fail; off: you trust the skill "
        "and task (default: auto)",
    )
    parser.add_argument("--claude-bin", default="claude", help="claude CLI binary name/path")
    sub = parser.add_subparsers(dest="command", required=True)

    p_validate = sub.add_parser("validate", help="schema-check task/probes/skill files")
    p_validate.add_argument("paths", nargs="+")
    p_validate.add_argument("--kind", choices=["auto", "task", "probes", "skill"], default="auto")
    p_validate.set_defaults(func=cmd_validate)

    def add_run_limits(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", help="override run_limits.model")
        p.add_argument("--max-turns", type=int, help="override run_limits.max_turns")
        p.add_argument("--max-budget-usd", type=float, help="override run_limits.max_budget_usd")
        p.add_argument("--runner", choices=["claude", "replay"], default="claude")
        p.add_argument("--keep-workspace", action="store_true")

    p_run = sub.add_parser("run", help="run one arm of a task (debugging)")
    p_run.add_argument("task")
    p_run.add_argument("--arm", choices=["control", "treatment"], default="treatment")
    p_run.add_argument("--trials", type=int, default=1)
    p_run.add_argument("--fixture", action="append", help="replay NDJSON (repeatable)")
    add_run_limits(p_run)
    p_run.set_defaults(func=cmd_run)

    p_ab = sub.add_parser("ab", help="A/B a task: control (no skill) vs treatment")
    p_ab.add_argument("task", help="task.yaml or a directory of them")
    p_ab.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    p_ab.add_argument("--control-fixture", action="append")
    p_ab.add_argument("--treatment-fixture", action="append")
    p_ab.add_argument("--json", help="also write the ABReport JSON here")
    p_ab.add_argument("--md", help="also write the Markdown report here")
    add_run_limits(p_ab)
    p_ab.set_defaults(func=cmd_ab)

    p_report = sub.add_parser("report", help="re-render a stored run directory")
    p_report.add_argument("run_dir")
    p_report.add_argument("--format", choices=["md", "json"], default="md")
    p_report.set_defaults(func=cmd_report)

    p_audit = sub.add_parser("audit", help="Tier 0/1 audit of a skill library")
    p_audit.add_argument("skills_dir")
    p_audit.add_argument("--probes", help="probes.yaml enables trigger accuracy (Tier 1)")
    p_audit.add_argument("--trigger-mode", choices=["classifier", "headless"])
    p_audit.add_argument("--critic", action="store_true", help="add LLM critique (costs tokens)")
    p_audit.add_argument("--critic-model", default=config.DEFAULT_CRITIC_MODEL)
    p_audit.add_argument(
        "--similarity-threshold", type=float, default=config.DEFAULT_SIMILARITY_THRESHOLD
    )
    p_audit.add_argument("--json", help="write the AuditReport JSON here")
    p_audit.set_defaults(func=cmd_audit)

    p_mine = sub.add_parser("mine", help="mine real session transcripts for skill usage")
    p_mine.add_argument("paths", nargs="+")
    p_mine.add_argument("--skills-dir", help="restrict to skills found in this library")
    p_mine.add_argument("--json")
    p_mine.set_defaults(func=cmd_mine)

    p_rank = sub.add_parser("rank", help="compose stored artifacts into a leaderboard")
    p_rank.add_argument("skills_dir")
    p_rank.add_argument("--audit", help="audit.json from `skill-scoreboard audit`")
    p_rank.add_argument("--runs", help="runs/ directory holding ab_report.json files")
    p_rank.add_argument("--mine", help="mine.json from `skill-scoreboard mine`")
    p_rank.add_argument("--weights", help="e.g. lint=0.1,trigger=0.2,ab=0.5,critic=0.2")
    p_rank.add_argument(
        "--similarity-threshold", type=float, default=config.DEFAULT_SIMILARITY_THRESHOLD
    )
    p_rank.add_argument("--md")
    p_rank.add_argument("--json")
    p_rank.set_defaults(func=cmd_rank)

    p_doctor = sub.add_parser("doctor", help="report whether untrusted code will be contained")
    p_doctor.set_defaults(func=cmd_doctor)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        result: int = args.func(args)
    except (OSError, ValueError, RuntimeError) as exc:
        _say(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    return result


if __name__ == "__main__":
    raise SystemExit(main())
