"""Trial workspaces: materialize initial files, inject the skill under test.

A workspace is a disposable directory, not a security boundary. The boundary is
:mod:`skill_scoreboard.isolation`.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path, PurePosixPath

from skill_scoreboard.models.task import WorkspaceSpec, derive_skill_name
from skill_scoreboard.models.trajectory import ToolCall, Trajectory
from skill_scoreboard.safe_fs import is_inside


def materialize(spec: WorkspaceSpec, root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in spec.initial_files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return root


def _reject_external_links(bundle: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(bundle):
        for name in (*dirnames, *filenames):
            path = Path(dirpath) / name
            if path.is_symlink() and not is_inside(bundle, path):
                raise ValueError(
                    f"skill bundle links outside itself: {path} -> {os.readlink(path)}. Copying it "
                    "would hand that file to the agent; pass --isolation off if you trust it."
                )


def inject_skill(root: Path, skill_path: Path, *, trusted: bool = False) -> str:
    """Install the skill under test into ``<root>/.claude/skills/<name>/SKILL.md``.

    A bare ``foo.md`` becomes ``skills/foo/SKILL.md``; a ``foo/SKILL.md`` bundle
    is copied with its sibling assets. Returns the derived skill name.

    Copying follows symlinks, so unless the skill is ``trusted`` a bundle that
    links outside itself is refused rather than silently benchmarked incomplete.
    """
    skill_path = skill_path.resolve()
    name = derive_skill_name(skill_path)
    dest = root / ".claude" / "skills" / name
    dest.mkdir(parents=True, exist_ok=True)
    if skill_path.name == "SKILL.md":
        if not trusted:
            _reject_external_links(skill_path.parent)
        shutil.copytree(skill_path.parent, dest, dirs_exist_ok=True)
    else:
        shutil.copyfile(skill_path, dest / "SKILL.md")
    return name


@contextmanager
def sandbox(
    spec: WorkspaceSpec,
    *,
    skill_path: Path | None = None,
    trusted: bool = False,
    keep_at: Path | None = None,
    base_dir: Path | None = None,
) -> Iterator[Path]:
    """Temp workspace with initial files (and, for the Treatment arm, the skill).

    ``keep_at`` copies the final state there afterwards. The run itself never
    happens inside the output directory: that is usually within the user's own
    repository, whose CLAUDE.md the agent would pick up, and its neighbours are
    files the harness is about to write.
    """
    root = Path(tempfile.mkdtemp(prefix="ase-ws-", dir=base_dir))
    try:
        materialize(spec, root)
        if skill_path is not None:
            inject_skill(root, skill_path, trusted=trusted)
        yield root
    finally:
        if keep_at is not None:
            _copy_out(root, keep_at)
        shutil.rmtree(root, ignore_errors=True)


def _copy_out(root: Path, dest: Path) -> None:
    # shutil.Error lists entries that cannot be copied, such as FIFOs, after
    # copying the rest. Links stay links: following them would copy host files.
    with suppress(shutil.Error):
        shutil.copytree(root, dest, symlinks=True, dirs_exist_ok=True)


def _resolve_recorded_path(raw: str, workspace: Path, recorded_cwd: str | None) -> Path | None:
    """Map a path recorded in a trajectory onto the replay workspace.

    None when it was outside the recorded session's directory. Crediting such a
    write to a same-named workspace file would grade code that was never there.
    """
    candidate = PurePosixPath(raw.replace("\\", "/"))
    if candidate.is_absolute():
        if recorded_cwd is None:
            return None
        try:
            candidate = candidate.relative_to(PurePosixPath(recorded_cwd.replace("\\", "/")))
        except ValueError:
            return None
    target = workspace / candidate
    return target if is_inside(workspace, target) else None


def apply_tool_mutations(workspace: Path, trajectory: Trajectory) -> list[str]:
    """Replay recorded Write/Edit/MultiEdit calls so replay rebuilds final state.

    Without this a replayed run leaves the workspace at its initial state and
    the code-quality evaluators would grade the *starting* files rather than
    what the agent produced. A call that failed when recorded is skipped, as is
    one that cannot be applied here; the returned list names what was applied.
    """
    applied: list[str] = []
    for call in trajectory.iter_tool_calls():
        result = trajectory.result_for(call)
        if result is not None and result.is_error:
            continue
        try:
            if _apply_mutation(call, workspace, trajectory.cwd):
                applied.append(f"{call.name} {call.input['file_path']}")
        except (OSError, ValueError):
            continue  # a path no filesystem accepts: too long, NUL, a directory
    return applied


def _apply_mutation(call: ToolCall, workspace: Path, cwd: str | None) -> bool:
    raw_path = call.input.get("file_path")
    if call.name not in {"Write", "Edit", "MultiEdit"} or not isinstance(raw_path, str):
        return False
    target = _resolve_recorded_path(raw_path, workspace, cwd) if raw_path else None
    if target is None:
        return False

    if call.name == "Write":
        content = call.input.get("content")
        if not isinstance(content, str):
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return True

    edits = [call.input] if call.name == "Edit" else call.input.get("edits")
    if not target.is_file() or not isinstance(edits, list):
        return False
    text = target.read_text(encoding="utf-8")
    changed = False
    for edit in edits:
        old = edit.get("old_string") if isinstance(edit, dict) else None
        new = edit.get("new_string") if isinstance(edit, dict) else None
        if not isinstance(old, str) or not isinstance(new, str) or old not in text:
            continue
        text = text.replace(old, new, -1 if edit.get("replace_all") else 1)
        changed = True
    if changed:
        target.write_text(text, encoding="utf-8")
    return changed
