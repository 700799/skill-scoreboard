"""Run code the harness did not write without giving it the host.

A temporary directory is a place to work, not a boundary: a process started in
one can still read ``~/.ssh`` and write ``~/.bashrc``. The boundary here is
bubblewrap, which gives the process a filesystem holding only system
directories, the interpreter and the workspace.

* ``auto`` isolates graders when bubblewrap works and refuses to run a skill or
  task that would get a shell on the host.
* ``strict`` isolates graders and the agent, and fails if it cannot.
* ``off`` isolates nothing: for skills and tasks you trust.
"""

from __future__ import annotations

import os
import shutil
import signal
import site
import subprocess
import sys
import sysconfig
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import IO, Literal, get_args

IsolationMode = Literal["auto", "strict", "off"]
ISOLATION_MODES: tuple[str, ...] = get_args(IsolationMode)

_OUTPUT_LIMIT = 10_000_000
#: What any program needs to start. Deliberately not all of /etc, and never
#: /run: a unix socket such as docker.sock is reachable even on a read-only mount.
_SYSTEM_PATHS = (
    "/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/nix/store",
    "/etc/alternatives", "/etc/group", "/etc/ld.so.cache", "/etc/ld.so.conf",
    "/etc/ld.so.conf.d", "/etc/localtime", "/etc/nsswitch.conf", "/etc/passwd",
    "/etc/ssl/certs",
)  # fmt: skip
#: Extra for the agent, which has to reach the API.
_NETWORK_PATHS = (
    "/etc/ca-certificates", "/etc/claude-code", "/etc/gai.conf", "/etc/host.conf",
    "/etc/hosts", "/etc/pki", "/etc/resolv.conf", "/run/systemd/resolve",
)  # fmt: skip
_BASE_ENV = {
    "COLUMNS", "COMSPEC", "DYLD_LIBRARY_PATH", "HOME", "LANG", "LANGUAGE", "LD_LIBRARY_PATH",
    "PATH", "PATHEXT", "SYSTEMROOT", "TEMP", "TERM", "TMP", "TMPDIR", "TZ", "USERPROFILE",
    "WINDIR",
}  # fmt: skip
_PROXY_ENV = {"ALL_PROXY", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY"}
_CA_ENV = ("NODE_EXTRA_CA_CERTS", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE")
#: Cloud credentials are passed on only when the CLI is configured to use them.
_CLOUD_ENV = {
    "CLAUDE_CODE_USE_BEDROCK": ("AWS_",),
    "CLAUDE_CODE_USE_VERTEX": ("GOOGLE_", "GCLOUD_", "CLOUD_ML_", "VERTEX_"),
    "CLAUDE_CODE_USE_FOUNDRY": ("AZURE_",),
}


class IsolationError(RuntimeError):
    """Isolation was required and is not available."""


@dataclass(frozen=True)
class ProcessResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    isolated: bool = False


def _tail(handle: IO[bytes], limit: int | None) -> str:
    size = handle.seek(0, os.SEEK_END)
    handle.seek(max(0, size - limit) if limit else 0)
    return handle.read().decode("utf-8", errors="replace")


def run_process(
    argv: Sequence[str],
    *,
    cwd: Path,
    timeout: float,
    env: Mapping[str, str] | None = None,
    stdin: str = "",
    output_limit: int | None = _OUTPUT_LIMIT,
) -> ProcessResult:
    """Run ``argv`` to completion or ``timeout``, then kill whatever it left behind.

    Output goes to files, not pipes. A background grandchild inherits a pipe and
    keeps it open, so waiting for end-of-file outlasts any timeout.
    """
    with (
        tempfile.TemporaryFile() as out,
        tempfile.TemporaryFile() as err,
        tempfile.TemporaryFile() as feed,
    ):
        feed.write(stdin.encode("utf-8", errors="replace"))
        feed.seek(0)
        proc = subprocess.Popen(
            list(argv),
            cwd=cwd,
            env=dict(env) if env is not None else None,
            stdin=feed,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            _kill_group(proc)
        return ProcessResult(
            returncode=proc.returncode,
            stdout=_tail(out, output_limit),
            stderr=_tail(err, output_limit),
            timed_out=timed_out,
        )


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    if sys.platform != "win32":
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    elif proc.poll() is None:
        proc.kill()
    proc.wait()


# --------------------------------------------------------------------------- bubblewrap


def _base_flags() -> list[str]:
    # --cap-drop matters when the harness itself runs as root (CI, containers):
    # bubblewrap would otherwise leave CAP_SYS_ADMIN, enough to remount / writable.
    return [
        "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
        "--unshare-cgroup-try", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
        "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
    ]  # fmt: skip


@lru_cache(maxsize=1)
def bwrap_path() -> str | None:
    """Path of a bubblewrap that actually works here, else None.

    Installed is not enough: containers and hardened kernels often refuse the
    namespaces it needs, so this runs one.
    """
    found = shutil.which("bwrap") if sys.platform == "linux" else None
    if found is None:
        return None
    argv = [found, *_base_flags(), "--unshare-net", *_binds(_SYSTEM_PATHS), "true"]
    try:
        probe = subprocess.run(argv, capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return found if probe.returncode == 0 else None


def should_isolate(mode: IsolationMode) -> bool:
    if mode == "off":
        return False
    if bwrap_path() is not None:
        return True
    if mode == "strict":
        raise IsolationError(
            "--isolation strict needs a working bubblewrap (bwrap) on Linux. Install it, run "
            "skill-scoreboard inside a container, or pass --isolation off if you trust the "
            "skill and the task."
        )
    return False


def _binds(paths: Iterable[str | Path], *, flag: str = "--ro-bind-try") -> list[str]:
    argv: list[str] = []
    for path in dict.fromkeys(str(p) for p in paths):
        argv += [flag, path, path]
    return argv


def _program_roots(executable: str) -> list[Path]:
    """Directories a program needs, following each hop of its symlink chain."""
    roots: list[Path] = []
    current = Path(os.path.abspath(executable))
    broad = {Path("/"), Path("/usr"), Path("/usr/local"), Path.home(), Path.home() / ".local"}
    for _ in range(10):
        folder = current.parent
        wide = folder.parent if folder.name == "bin" and folder.parent not in broad else folder
        roots.append(wide)
        if not current.is_symlink():
            break
        current = Path(os.path.normpath(folder / os.readlink(current)))
    return roots


def _python_roots() -> list[Path]:
    roots = [Path(sys.prefix), Path(sys.base_prefix), *_program_roots(sys.executable)]
    extra = [*site.getsitepackages(), site.getusersitepackages(), sysconfig.get_path("scripts")]
    return [*roots, *(Path(p) for p in extra if Path(p).is_dir())]


def _scrubbed_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k in _BASE_ENV or k.startswith("LC_")}


def run_grader(
    args: Sequence[str],
    *,
    workspace: Path,
    mode: IsolationMode,
    timeout: float,
    safe_path: bool,
    read_only: Iterable[Path] = (),
) -> ProcessResult:
    """Run ``python -m <args>`` over a workspace the agent has written to.

    ``safe_path`` keeps the workspace off ``sys.path``; without it ``python -m
    ruff`` imports an agent-written ``ruff.py``. The environment is reduced in
    every mode but ``off``, so tests never see the API key that ran the trial.
    """
    argv = [sys.executable, *(["-P"] if safe_path else []), "-m", *args]
    env = dict(os.environ) if mode == "off" else _scrubbed_env()
    isolated = should_isolate(mode)
    if isolated:
        root = Path(os.path.realpath(workspace))
        argv = [
            str(bwrap_path()), *_base_flags(), "--unshare-net",
            *_binds([*_SYSTEM_PATHS, *_python_roots(), *read_only]),
            "--bind", str(root), str(root), "--chdir", str(root), "--", *argv,
        ]  # fmt: skip
        env |= {"HOME": "/tmp", "TMPDIR": "/tmp"}
    result = run_process(argv, cwd=workspace, timeout=timeout, env=env)
    return ProcessResult(
        result.returncode, result.stdout, result.stderr, result.timed_out, isolated=isolated
    )


def _agent_env() -> dict[str, str]:
    prefixes = ("ANTHROPIC_", "CLAUDE_") + tuple(
        prefix for flag, group in _CLOUD_ENV.items() if os.environ.get(flag) for prefix in group
    )
    env = _scrubbed_env()
    for key, value in os.environ.items():
        if key.startswith(prefixes) or key.upper() in _PROXY_ENV or key in _CA_ENV:
            env[key] = value
    return env


@contextmanager
def isolated_agent(
    argv: Sequence[str], workspace: Path
) -> Iterator[tuple[list[str], dict[str, str]]]:
    """Command and environment that run the claude CLI contained.

    It keeps the network and its own credentials, because it cannot work without
    them. Everything else in the home directory is absent, including personal
    skills, CLAUDE.md and plugins, so both arms start from the same place.
    Settings are read-only and state is discarded, so nothing can be planted for
    the next session.
    """
    executable = shutil.which(argv[0])
    if executable is None:
        raise FileNotFoundError(argv[0])
    home = Path.home()
    configured = os.environ.get("CLAUDE_CONFIG_DIR")
    config_dir = Path(configured) if configured else home / ".claude"
    state = (config_dir if configured else home) / ".claude.json"
    root = Path(os.path.realpath(workspace))
    programs = [p for name in ("node", "git", "rg", "bash") if (p := shutil.which(name))]
    readable: list[str | Path] = [*_SYSTEM_PATHS, *_NETWORK_PATHS]
    for program in (executable, *programs):
        readable += _program_roots(program)
    readable += [os.environ[key] for key in _CA_ENV if os.environ.get(key)]
    with tempfile.TemporaryDirectory(prefix="skill-scoreboard-state-") as scratch:
        state_copy = Path(scratch) / "claude.json"
        shutil.copyfile(state, state_copy) if state.is_file() else state_copy.write_text("{}")
        yield (
            [
                str(bwrap_path()), *_base_flags(), "--tmpfs", str(home), "--dir", str(config_dir),
                *_binds([*readable, config_dir / "settings.json"]),
                *_binds([config_dir / ".credentials.json"], flag="--bind-try"),
                "--bind", str(state_copy), str(state),
                "--bind", str(root), str(root), "--chdir", str(root), "--", executable, *argv[1:],
            ],
            _agent_env() | {"HOME": str(home), "TMPDIR": "/tmp"},
        )  # fmt: skip


# --------------------------------------------------------- the container as a boundary

#: Linux capabilities that let a process leave a container, by number. A default
#: Docker container holds none of these; their presence means it is closer to
#: ``--privileged`` than to a sandbox.
_ESCAPE_CAPS = {
    2: "CAP_DAC_READ_SEARCH",
    16: "CAP_SYS_MODULE",
    17: "CAP_SYS_RAWIO",
    19: "CAP_SYS_PTRACE",
    21: "CAP_SYS_ADMIN",
}
#: Daemon sockets that hand host-level control to whoever can reach them.
_DAEMON_SOCKETS = (
    "/var/run/docker.sock",
    "/run/docker.sock",
    "/run/podman/podman.sock",
    "/run/containerd/containerd.sock",
    "/var/run/crio/crio.sock",
)


def container_kind(root: Path = Path("/")) -> str | None:
    """A recognised runtime name (``docker``, ``podman``, ...) or None.

    None is not "bare host": an unrecognised runtime (this container is one) is
    simply unnamed. The exposure check does not depend on the name.
    """
    if (root / ".dockerenv").exists():
        return "docker"
    if (root / "run/.containerenv").exists():
        return "podman"
    try:
        cgroup = (root / "proc/1/cgroup").read_text()
    except OSError:
        return None
    known = ("docker", "kubepods", "containerd", "libpod", "lxc")
    return next((m for m in known if m in cgroup), None)


def _escape_caps(status: Path) -> set[int]:
    with suppress(OSError, ValueError):
        for line in status.read_text().splitlines():
            if line.startswith("CapEff:"):
                mask = int(line.split()[1], 16)
                return {bit for bit in _ESCAPE_CAPS if mask & (1 << bit)}
    return set()


def _writable_release_agent(mounts: Path) -> bool:
    """A writable cgroup-v1 ``release_agent`` is the classic container escape."""
    with suppress(OSError):
        for entry in mounts.read_text().splitlines():
            fields = entry.split()
            if len(fields) >= 4 and fields[2] == "cgroup" and "rw" in fields[3].split(","):
                agent = Path(fields[1]) / "release_agent"
                if agent.exists() and os.access(agent, os.W_OK):
                    return True
    return False


def container_exposure(
    *,
    root: Path = Path("/"),
    status: Path = Path("/proc/self/status"),
    mounts: Path = Path("/proc/mounts"),
) -> list[str]:
    """Ways the surrounding container, if it is the only boundary, could be left.

    Each finding is a setting that makes the container unsafe to rely on for
    untrusted code. An empty list means none of these were found: a reasonable
    boundary, though never a guarantee against kernel bugs. The inspection only
    reads; it never attempts an escape.
    """
    findings: list[str] = []
    for sock in _DAEMON_SOCKETS:
        path = root / sock.lstrip("/")
        with suppress(OSError):
            if path.is_socket():
                findings.append(
                    f"{sock} is mounted: anything here can start a container as root on the host"
                )
    if caps := _escape_caps(status):
        names = ", ".join(sorted(_ESCAPE_CAPS[bit] for bit in caps))
        findings.append(f"holds escape-enabling capabilities ({names}): close to --privileged")
    if _writable_release_agent(mounts):
        findings.append("a cgroup-v1 release_agent is writable: a known container-escape path")
    devices = [d for d in ("sda", "nvme0n1", "mem") if (root / "dev" / d).exists()]
    if devices:
        joined = ", ".join(devices)
        findings.append(f"host devices present in /dev ({joined}): likely --privileged")
    return findings
