"""The per-host dispatcher: one lock, one loop, one runner per job.

Started idempotently by every enqueue. Holds an flock on an open fd (released
by the kernel if it dies) *and* touches a heartbeat file, so a second
dispatcher can tell "already running" from "wedged" and take over.
"""

from __future__ import annotations

import contextlib
import fcntl
import functools
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from gpuc._version import is_other_build
from gpuc.host import (
    cleanup,
    gpus,
    jobs,
    owner,
    paths,
    plan,
    queue,
    scope,
    sync,
    terminate,
)
from gpuc.host.gpus import SmiRunner
from gpuc.host.jobs import Outcome
from gpuc.host.procs import (
    KILL_GRACE_S,
    JobProcesses,
    boot_id,
    cmdline,
    init_start,
    is_gpuc_process,
    recorded_process_alive,
    runner_alive,
    runner_from_another_boot,
    starttime,
)
from gpuc.host.terminate import TerminateCall

HEARTBEAT_INTERVAL_S = 5.0
REQUEUE_SCAN_S = 30.0
REQUEUE_WINDOW_S = 600.0
"""How long after a takeover to keep looking for jobs the old machine
claimed late: its runners check the owner record every few seconds and
before every claim, so anything it could still claim is long settled."""
HEARTBEAT_STALE_S = owner.STALE_S
LOOP_INTERVAL_S = 2.0
SYNC_STOP_PATIENCE_S = 1800.0
"""How long a stop request waits on a runner in its final sync before the
escalation ladder starts. A checkpoint upload can legitimately take this long;
an upload that is still going half an hour after somebody asked for the job
to stop is hung, and the cards it holds are wanted."""
TERMINATE_RETRY_S = 600.0
MAX_CONSECUTIVE_FAILURES = 20
RETENTION_INTERVAL_S = 3600.0
"""How often a dispatcher with `retention_days` or `workdir_days` set reclaims.

Once at startup and then hourly: deleting day-old venvs is not urgent, and
on a non-ephemeral host the dispatcher only lives while there is work, so the
startup pass is the one that usually fires.
"""
SMI_PATIENCE_S = 300.0
"""How long nvidia-smi may fail to answer before the host is taken to have no
cards and the jobs that need some are failed. A pass it times out on says
nothing about the cards, and one slow call should not empty the queue; one
that never answers is a broken driver, and holding jobs for it is a rental that
never idles out (#69)."""
OUTPUT_RETRY_INTERVAL_S = 60.0
"""How often the dispatcher looks for finished jobs whose outputs are only on
this host, and how long it waits before retrying one whose upload failed.
Each further failure doubles the wait, up to `OUTPUT_RETRY_MAX_INTERVAL_S`:
credentials that are wrong on a persistent host stay wrong until somebody
fixes them, and an `aws` call a minute per job for days is a log nobody can
read."""
OUTPUT_RETRY_MAX_INTERVAL_S = 3600.0
DRAIN_BUDGET_S = 300.0
"""How long a draining rental waits for its pending uploads before it marks
them `outputs_lost` and terminates anyway. Uploads have been retried since
each job ended, so this is the last few tries, not the first: a pod that
cannot reach its bucket is billing while it waits."""


def log_line(message: str, now: datetime | None = None) -> None:
    """Append one stamped line to the dispatcher log.

    Never raises: a log we cannot write is not a reason to lose a job.
    """
    stamp = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    with contextlib.suppress(OSError), paths.dispatcher_log().open("a") as handle:
        handle.write(f"{stamp} {message}\n")


@dataclass
class LockBody:
    """Who holds the lock, in enough detail to tell them apart from a pid that
    was reused by an unrelated process (or by a process from an earlier boot)."""

    pid: int | None = None
    pgid: int | None = None
    starttime: str | None = None
    boot_id: str | None = None
    init_start: str | None = None
    pkg_commit: str | None = None
    """`config.pkg_commit` as it read when this dispatcher took the lock.

    A dispatcher runs the code it imported at exec and nothing re-imports it,
    so a long-lived one goes on dispatching last week's package however many
    times the host is re-bootstrapped underneath it. This is what lets the next
    one tell that it is another build and take over (`_is_another_build`).
    """

    def render(self) -> str:
        return json.dumps(asdict(self), sort_keys=True) + "\n"

    @staticmethod
    def parse(text: str) -> LockBody:
        try:
            document = json.loads(text)
        except json.JSONDecodeError:
            return LockBody()
        # Tolerant on purpose: this file is written by whichever build of gpuc
        # last took the lock, and a pid we cannot read means "no known holder"
        # -- which the caller already handles -- not a crash on the way to
        # taking over.
        return LockBody(
            pid=jobs.as_opt_int(document, "pid"),
            pgid=jobs.as_opt_int(document, "pgid"),
            starttime=jobs.as_opt_str(document, "starttime") or None,
            boot_id=jobs.as_opt_str(document, "boot_id") or None,
            init_start=jobs.as_opt_str(document, "init_start") or None,
            pkg_commit=jobs.as_opt_str(document, "pkg_commit") or None,
        )


def running_pkg_commit() -> str | None:
    """The commit of the package a dispatcher starting now would be running.

    `config.pkg_commit` is written by whoever shipped the package, *before* the
    dispatcher that serves it is started (`bootstrap.ensure_build`), so it
    names the code on disk. Read once, when the lock object is built -- which
    is the first thing a dispatcher does -- and then recorded rather than
    re-read: the point is to remember which build this process is, and a later
    ship must not silently rewrite that answer.

    What it cannot see is a *second* control machine shipping in the gap
    between the config write and this read, an ssh round trip wide: this
    dispatcher would then record that machine's commit while running the one it
    was started from, and nothing would evict it. The alternative is threading
    the shipped commit through the spawn, a second source of truth for the same
    fact, and the trade is deliberate.
    """
    with contextlib.suppress(RuntimeError, OSError, ValueError):
        return jobs.read_config().pkg_commit
    return None


def lock_holder() -> LockBody:
    """Whoever last took the lock, as its file says; empty if it says nothing.

    The file outlives the process that wrote it, so for `gpuc status` its
    `pkg_commit` answers "what was the last dispatcher here built from", and
    only a fresh heartbeat makes that a fact about now.
    """
    with contextlib.suppress(OSError, ValueError):
        return LockBody.parse(paths.lock_file().read_text())
    return LockBody()


def heartbeat_age(now: Callable[[], float] = time.time) -> float | None:
    """Seconds since a dispatcher last beat, or None if none ever has.

    A plain function: the age of a file is not something a caller should have
    to build (and half-initialise) a lock object to ask about.
    """
    try:
        return now() - paths.heartbeat_file().stat().st_mtime
    except FileNotFoundError:
        return None


class DispatcherLock:
    def __init__(
        self,
        *,
        heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S,
        now: Callable[[], float] = time.time,
    ) -> None:
        self.heartbeat_interval_s = heartbeat_interval_s
        self._now = now
        self._sleep: Callable[[float], None] = time.sleep
        self._fd: int | None = None
        self._last_beat = 0.0
        self._beat_stop = threading.Event()
        self._beat_thread: threading.Thread | None = None
        self.pkg_commit = running_pkg_commit()
        self.owner: str | None = None
        """The instance whose `owner.json` claim each beat renews, once the
        dispatcher has made one."""

    def holder_is_fresh(self) -> bool:
        age = heartbeat_age(self._now)
        return age is not None and age < HEARTBEAT_STALE_S

    def acquire(self, takeover_wait_s: float = 10.0, handoff_wait_s: float = 30.0) -> bool:
        paths.ensure_layout()
        fd = os.open(paths.lock_file(), os.O_RDWR | os.O_CREAT, 0o644)
        if self._try_flock(fd):
            self._adopt(fd)
            return True
        incumbent = lock_holder()
        if self.holder_is_fresh():
            if not self._is_another_build(incumbent):
                os.close(fd)
                return False
            if not self._ask_to_stand_down(incumbent):
                # Nothing we are allowed to signal, so nothing is going to
                # stand down: waiting out a handoff nobody was asked for would
                # cost every enqueue 40s for as long as that holder lives.
                os.close(fd)
                return False
            if self._take_over(fd, handoff_wait_s):
                return True
            if not self._still_held_by(incumbent):
                # Somebody else won the lock while we waited. Whatever it is,
                # it is not the process we asked to stand down, and killing the
                # dispatcher that just took over -- possibly the one running
                # exactly the code we wanted -- is the worst thing we could do
                # here. Two dispatchers start within seconds of each other on
                # every `gpuc submit` (resync starts one, the enqueue another),
                # so this is the ordinary case, not the exotic one.
                os.close(fd)
                return False
            # It would not go. A dispatcher running a build this host does not
            # have is worse than none at all -- it is the one thing nothing
            # else here can work around -- so it gets the same SIGKILL a wedged
            # one does, by the same rules about what may be signalled.
            self._signal_holder(signal.SIGKILL, incumbent, "it did not stand down when asked")
        else:
            self._evict_stale_holder()
        if self._take_over(fd, takeover_wait_s):
            return True
        os.close(fd)
        return False

    def _still_held_by(self, incumbent: LockBody) -> bool:
        """Is the lock still held by the process we were negotiating with?

        pid *and* start time: a pid alone is reused, and the whole question is
        whether the thing on the other end of our SIGTERM is the thing about to
        get our SIGKILL.
        """
        now = lock_holder()
        return now.pid == incumbent.pid and now.starttime == incumbent.starttime

    def _take_over(self, fd: int, wait_s: float) -> bool:
        deadline = self._now() + wait_s
        while self._now() < deadline:
            if self._try_flock(fd):
                self._adopt(fd)
                return True
            self._sleep(0.25)
        return False

    def _is_another_build(self, incumbent: LockBody) -> bool:
        """Is the dispatcher holding the lock running a build other than ours?

        The heartbeat says a dispatcher is *alive*, which was the whole test
        until the package underneath one could change while it ran. It can: a
        host is re-bootstrapped whenever `gpuc submit` finds it behind, and the
        incumbent re-imports nothing, so it serves the queue with whatever was
        on disk the day it started. That is not a stale lock and it is not a
        wedged process; it is the wrong code, and only a process starting from
        the package now on disk can tell.

        Other, not older -- see `is_other_build`. The code on disk is the code
        that should be running, whichever direction it moved.
        """
        return is_other_build(incumbent.pkg_commit, self.pkg_commit)

    def _ask_to_stand_down(self, incumbent: LockBody) -> bool:
        """SIGTERM the incumbent. False when there was nothing safe to signal."""
        was = incumbent.pkg_commit
        running = f"gpuc {was[:12]}" if was else "a build that recorded no commit"
        return self._signal_holder(
            signal.SIGTERM,
            incumbent,
            f"it is running {running} and this host now has "
            f"{(self.pkg_commit or 'unknown')[:12]} on disk",
        )

    def _signal_holder(self, sig: int, body: LockBody, why: str) -> bool:
        """Signal `body`'s process group if that is provably safe, and say so.

        The body is passed in rather than re-read: every caller has already
        decided something about a *particular* holder, and re-reading here
        would let the signal land on whichever process happened to hold the
        lock by the time it was sent.
        """
        pgid = self._signalable_pgid(body)
        if pgid is None:
            return False
        log_line(f"{signal.Signals(sig).name}ing dispatcher process group {pgid}: {why}")
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, sig)
        return True

    def _signalable_pgid(self, body: LockBody) -> int | None:
        """The incumbent's process group, if signalling it is provably safe.

        The pid in the lock file may belong to something else entirely by now,
        and signalling a process group we do not own would take out an innocent
        bystander's shell and its jobs. A runner is started in its own session,
        so the dispatcher's group holds the dispatcher and nothing that is
        running a job.
        """
        if body.pid is None:
            log_line("lock is held by a dispatcher that records no pid; signalling nothing")
            return None
        if not recorded_process_alive(body.pid, body.boot_id, body.starttime, body.init_start):
            log_line(f"lock holder pid {body.pid} is gone; taking over")
            return None
        if not is_gpuc_process(body.pid):
            log_line(
                f"pid {body.pid} holds the lock but is not a gpuc dispatcher "
                f"({cmdline(body.pid)!r}); signalling nothing"
            )
            return None
        pgid = body.pgid
        if pgid != body.pid or pgid is None:
            log_line(
                f"lock holder pid {body.pid} records pgid {pgid}; only a process group "
                f"led by the dispatcher itself is ever signalled"
            )
            return None
        if pgid in (os.getpgid(0), os.getpid()):
            return None
        return pgid

    def _evict_stale_holder(self) -> None:
        """Kill the incumbent only when it is provably a wedged gpuc dispatcher.

        A stale heartbeat on its own is not enough, which is what
        `_signalable_pgid` is for: nothing is signalled until the pid in the
        lock file has been shown to still be the dispatcher that wrote it.
        """
        self._signal_holder(
            signal.SIGKILL, lock_holder(), "its heartbeat is stale, so it is wedged"
        )

    def _try_flock(self, fd: int) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def _adopt(self, fd: int) -> None:
        self._fd = fd
        # Beat *before* the body: between writing our pid and our first beat, a
        # second dispatcher racing for this lock would read a fresh pid next to
        # a stale heartbeat, conclude we were wedged, and SIGKILL the process
        # that just won.
        self.beat(force=True)
        pid = os.getpid()
        pgid = os.getpgid(0)
        if pgid != pid:
            log_line(
                f"dispatcher pid {pid} is not its own process group leader (pgid {pgid}); "
                f"recording no pgid. Start it detached (`setsid nohup ... &`) so a takeover "
                f"can clean it up."
            )
        body = LockBody(
            pid=pid,
            pgid=pgid if pgid == pid else None,
            starttime=starttime(pid),
            boot_id=boot_id(),
            init_start=init_start(),
            pkg_commit=self.pkg_commit,
        )
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, body.render().encode())
        os.fsync(fd)

    def beat(self, force: bool = False) -> None:
        now = self._now()
        if not force and now - self._last_beat < self.heartbeat_interval_s:
            return
        self._last_beat = now
        beat = paths.heartbeat_file()
        beat.parent.mkdir(parents=True, exist_ok=True)
        beat.touch()
        os.utime(beat, (now, now))
        if self.owner is not None:
            owner.renew(self.owner)

    def start_heartbeat(self) -> None:
        """Beat from a thread, so a long drain or final sync in the main loop
        cannot make a healthy dispatcher look wedged to the next one."""
        if self._beat_thread is not None:
            return
        self._beat_stop.clear()
        self._beat_thread = threading.Thread(
            target=self._beat_loop, name="gpuc-heartbeat", daemon=True
        )
        self._beat_thread.start()

    def _beat_loop(self) -> None:
        while not self._beat_stop.wait(self.heartbeat_interval_s):
            with contextlib.suppress(OSError):
                self.beat(force=True)

    def stop_heartbeat(self) -> None:
        self._beat_stop.set()
        thread, self._beat_thread = self._beat_thread, None
        if thread is not None:
            thread.join(timeout=self.heartbeat_interval_s * 2)

    def release(self) -> None:
        self.stop_heartbeat()
        if self._fd is None:
            return
        try:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        finally:
            os.close(self._fd)
            self._fd = None


def _child_env(package_root: Path) -> dict[str, str]:
    """The environment every dispatcher-spawned process gets.

    PYTHONPATH so the rsynced package is importable, PATH so `uv` is findable
    (a pod's sshd PATH has no ~/.local/bin), and the host config's own `env`,
    which is how a host points a cache or a tool dir somewhere non-default.
    The dispatcher's environment is what the runner -- and through it every
    job -- inherits.
    """
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{package_root}{os.pathsep}{existing}" if existing else str(package_root)
    env[scope.ISOLATION_ENV] = scope.isolation()
    config = jobs.HostConfig()
    with contextlib.suppress(RuntimeError, OSError, ValueError):
        config = jobs.read_config()
    return config.apply_env(env)


def _spawn_host_process(*args: str, label: str) -> subprocess.Popen[bytes]:
    """`python -m gpuc.host <args>` in its own session -- and, where the host
    has user systemd, its own transient scope.

    A new session detaches from the terminal but not from the cgroup: a
    dispatcher started by `gpuc submit` from inside a systemd scope (an agent
    session, a `systemd-run --scope` wrapper, a CI job) stays in that scope,
    every runner it starts inherits it, and stopping the scope SIGTERMs them
    all -- which the runner reads as a stop and ends the job `terminated`,
    forty minutes into a run nobody asked to stop. `systemd-run --scope`
    execs the command in place, so the pid returned is still the process.

    The scope lives under the user's systemd instance, which is why
    `scope.isolation()` only says `cgroup` where that instance lingers.
    """
    package_root = Path(__file__).resolve().parents[2]
    paths.ensure_layout()
    argv = [sys.executable, "-m", "gpuc.host", *args]
    if scope.isolation() == scope.CGROUP:
        unit = f"gpuc-{label}-{os.getpid()}-{int(time.time())}.scope"
        argv = [
            "systemd-run",
            "--user",
            "--scope",
            "--collect",
            "--quiet",
            f"--unit={unit}",
            "--",
            *argv,
        ]
    with paths.dispatcher_log().open("ab", buffering=0) as log:
        return subprocess.Popen(
            argv,
            cwd=str(package_root),
            env=_child_env(package_root),
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )


def default_spawn_runner(
    job_id: str, assigned: Sequence[str], attempt: int
) -> subprocess.Popen[bytes]:
    """Start the runner for `job_id` on `assigned`, for `attempt`. Both travel
    on the command line: UUIDs and a number, not a secret, and the runner
    claims exactly that attempt with them as its first act."""
    return _spawn_host_process(
        "run",
        job_id,
        "--gpus",
        ",".join(assigned),
        "--attempt",
        str(attempt),
        label=f"run-{job_id}",
    )


def in_daemon_thread(work: Callable[[], None]) -> None:
    """Run `work` beside the loop. A daemon, so a dispatcher that exits --
    replaced, upgraded, terminating -- never waits on an upload: a destination's
    success is recorded only once its upload lands, and the next dispatcher
    retries one that was cut short."""
    threading.Thread(target=work, name="gpuc-upload", daemon=True).start()


def spawn_detached_dispatcher() -> int:
    """Start a dispatcher that outlives this process (and any SSH session).

    Always safe to call, so enqueue can fire it unconditionally: a second
    dispatcher exits silently when the incumbent is alive and was started from
    the same package. When it was not, this is the call that replaces it --
    see `DispatcherLock.acquire` -- which is why it is worth firing even on a
    host whose dispatcher is demonstrably healthy.
    """
    return _spawn_host_process("dispatch", label="dispatch").pid


@dataclass
class DispatcherDeps:
    smi: SmiRunner = gpus.run_nvidia_smi
    command_runner: sync.CommandRunner = sync.run_command
    terminate_call: TerminateCall | None = None
    spawn_runner: Callable[[str, Sequence[str], int], subprocess.Popen[bytes]] = (
        default_spawn_runner
    )
    monotonic: Callable[[], float] = time.monotonic
    utcnow: Callable[[], datetime] = lambda: datetime.now(UTC)
    sleep: Callable[[float], None] = time.sleep
    kill_grace_s: float = KILL_GRACE_S
    in_background: Callable[[Callable[[], None]], None] = in_daemon_thread


@dataclass
class _Running:
    """A job whose cards this dispatcher counts as taken: one it spawned a
    runner for, whether or not that runner has claimed the job yet, or one it
    adopted by the runner the job's state named."""

    job_id: str
    gpus: list[str]
    attempt: int
    """Which launch of the job this is, so a runner that died before claiming
    it can be told from one that queued the job again."""
    popen: subprocess.Popen[bytes] | None = None
    adopted_from: jobs.JobState | None = None
    """The state naming the runner, for one this dispatcher did not spawn."""

    @staticmethod
    def adopted(job_id: str, state: jobs.JobState) -> _Running:
        return _Running(job_id, list(state.gpus), state.attempt, adopted_from=state)

    @property
    def runner_pid(self) -> int | None:
        if self.popen is not None:
            return self.popen.pid
        return self.adopted_from.runner_pid if self.adopted_from else None

    def alive(self) -> bool:
        """Is the runner still there? A spawned one is asked directly; an
        adopted one by the identity its state recorded, since a bare pid is
        reused within a boot and from 1 again after one."""
        if self.popen is not None:
            return self.popen.poll() is None
        return self.adopted_from is not None and runner_alive(self.adopted_from)


@dataclass
class _Upload:
    """The one output upload in flight, run by `in_background`."""

    job_id: str
    done: threading.Event = field(default_factory=threading.Event)
    error: str | None = None


@dataclass
class _Retry:
    due: float
    interval: float
    error: str | None


@dataclass
class Dispatcher:
    deps: DispatcherDeps = field(default_factory=DispatcherDeps)
    running: dict[str, _Running] = field(default_factory=dict)
    _queue_empty_since: float | None = None
    _terminate_retry_at: float | None = None
    _drain_until: float | None = None
    """When a draining host stops waiting for its uploads; None while it is
    not draining."""
    _upload: _Upload | None = None
    _next_output_scan: float = 0.0
    _output_retry: dict[str, _Retry] = field(default_factory=dict)
    """When each job whose upload failed is tried again."""
    _last_reclaim_at: float | None = None
    _last_incoming_sweep_at: float | None = None
    instance: str = field(default_factory=owner.instance)
    """This machine as `owner.json` names it, taken once: see `owner.instance`."""
    replaced: str | None = None
    """The instance that took this queue over, once one has."""
    _last_requeue_scan: float | None = None
    _requeue_until: float | None = None
    _stop_sent: dict[str, float] = field(default_factory=dict)
    """When this dispatcher first saw each running job's stop intent, so the
    ladder in `escalate_stops` has a clock even for a request another process
    wrote."""
    _stop_escalated: set[str] = field(default_factory=set)
    _config: jobs.HostConfig | None = None
    _cards: gpus.Resolution | None = None
    """This pass's one resolution of `config.gpus` and `config.shared_gpus`
    against nvidia-smi. Reset every pass; see `owned_gpus`."""
    _owned: tuple[str, ...] | None = None
    """The owned cards the last readable pass found, to log when they change."""
    _unavailable: tuple[str, ...] = ()
    _shared_unavailable: tuple[str, ...] = ()
    _duplicates: tuple[str, ...] = ()
    _table_error: str | None = None
    _usage: dict[str, gpus.Usage] = field(default_factory=dict)
    """The shared cards' readings from the same nvidia-smi call as `_cards`."""
    _unreadable_since: float | None = None
    """When nvidia-smi started failing to answer, if it is failing now."""
    _borrowable: tuple[list[str], int] | None = None
    """This pass's one reading of the shared cards: the ones nobody else was
    on, and how many they were on. Reset every pass; see `borrowable_gpus`."""
    _queued: list[queue.QueueEntry] | None = None
    """This pass's one listing of the queue. Every state file is parsed to
    list it, and a pass asks three times."""
    _claimed: set[str] | None = None
    """This pass's one reading of the cards every `running` state on disk
    names; see `_busy_gpus`."""
    _shared_in_use: tuple[str, ...] | None = None
    """The shared cards somebody else was on, last time this was asked.

    None rather than `()` until the first reading, so that the first one is
    logged even when it is "all of them are free": that line is the record of
    a job being allowed onto somebody else's card, and it is the first thing
    anybody looks for when one was not.
    """
    _draining: bool | None = None
    """This pass's one reading of the draining marker; see `going_away`."""
    consecutive_failures: int = 0
    should_exit: bool = False

    @property
    def config(self) -> jobs.HostConfig:
        """The host config, read once per loop pass.

        One pass asks for it a dozen times (free GPUs, the idle timer,
        the drain); re-reading and re-parsing the file each time bought nothing
        but syscalls, and a mid-pass change is not something any of those
        decisions should straddle.
        """
        if self._config is None:
            self._config = jobs.read_config()
        return self._config

    def log(self, message: str) -> None:
        log_line(message, self.deps.utcnow())

    def queued(self) -> list[queue.QueueEntry]:
        if self._queued is None:
            self._queued = queue.list_queued()
        return self._queued

    @property
    def going_away(self) -> str | None:
        """Why this host will not be running anything else, or None. Read
        once per pass, like the config: a drain that starts mid-pass is the
        next pass's business."""
        if self._draining is None:
            self._draining = paths.draining_file().exists()
        return "draining" if self._draining else None

    def _fail_queued(self, job_id: str, reason: str) -> None:
        """End a queued job without a runner: a spec that cannot be read, a
        request this host can never meet, a runner that could not be spawned.
        The listing forgets the job with it, and its secrets go: the runner
        that would have deleted them will never exist."""
        if self._stand_down_if_replaced():
            return
        try:
            written = jobs.finish(job_id, Outcome("failed", reason, ran=False), expect="queued")
        except RuntimeError as exc:
            self.log(f"job {job_id}: could not fail it as {reason} ({exc}); left alone")
            return
        if written is None:
            return
        self.log(f"job {job_id} failed: {reason}")
        self._settle_secrets(job_id, written)
        if self._queued is not None:
            self._queued = [entry for entry in self._queued if entry.job_id != job_id]

    def _settle_secrets(self, job_id: str, state: jobs.JobState) -> None:
        """The runner's last act, done for it: it is the one process that
        would have deleted the file, and it is gone or never was."""
        kept = cleanup.settle_secrets(job_id, state)
        if kept:
            self.log(f"job {job_id}: {kept}; keeping its secrets file to retry the upload")

    # -- startup ---------------------------------------------------------
    def adopt_orphans(self) -> None:
        """Take over the jobs a previous dispatcher was running.

        A `running` state names the runner that claimed it, with the boot id
        and start time that make a pid an identity, so the question is only
        whether that process is still there: adopted if so, with nothing
        written, and `runner-died` if not. Nothing else is inferred. A runner
        from an earlier boot died with the machine, not on its own, so its job
        is queued again instead (`queue.requeue_after_restart`).
        """
        for job_id in jobs.list_job_ids():
            try:
                state = jobs.read_state(job_id)
            except RuntimeError as exc:
                self.log(f"job {job_id} has an unreadable state.json ({exc}); skipping")
                continue
            if state.status != "running" or job_id in self.running:
                continue
            if runner_from_another_boot(state):
                self._requeue_after_restart(job_id)
                continue
            if runner_alive(state):
                self.running[job_id] = _Running.adopted(job_id, state)
                self.log(f"adopted running job {job_id} (runner pid {state.runner_pid})")
            else:
                self._mark_runner_died(job_id, expect="running")

    def _requeue_after_restart(self, job_id: str) -> None:
        """Queue again, or end, a job whose runner the last boot took with it;
        an ended one's secrets go as for any job ended without its runner."""
        if self._stand_down_if_replaced():
            return
        try:
            written = queue.requeue_after_restart(job_id)
        except RuntimeError as exc:
            self.log(
                f"job {job_id}: ran before this host restarted, and could not be queued "
                f"again ({exc}); left alone"
            )
            return
        if written is None:
            return
        if written.status == "queued":
            self.log(
                f"job {job_id} ran before this host restarted; queued again as "
                f"attempt {written.attempt}"
            )
            return
        self.log(
            f"job {job_id} ran before this host restarted: {written.status} ({written.reason})"
        )
        self._settle_secrets(job_id, written)

    def _mark_runner_died(self, job_id: str, *, expect: str) -> None:
        """Fail the job whose runner is gone, after making sure nothing of it
        is left on the GPUs.

        The GPUs go back in the free pool the moment this returns, so a job
        process that outlived its runner has to die first; otherwise it keeps
        computing on a card the next job is about to be handed. The one
        verdict for a dead runner, whatever was asked of the job: a preempt
        needs its runner to queue the job again, and a runner that is gone
        queued nothing.
        """
        if self._stand_down_if_replaced():
            # A runner that stood down for the new owner exited without a
            # word; it did not die, and its job is not ours to fail.
            return
        try:
            state = jobs.read_state(job_id)
        except RuntimeError as exc:
            self.log(
                f"job {job_id}: its runner is gone and its state.json is unreadable ({exc}); "
                f"left alone"
            )
            return
        JobProcesses.of(state).kill(
            lambda m: self.log(f"job {job_id}: {m} before freeing its GPUs")
        )
        try:
            # `ran=False` here is not a claim that main never started: `finish`
            # keeps the `ran` the runner wrote as main began, and a runner that
            # died in setup must not have the checkout's files under
            # `outputs:` counted as pending and uploaded.
            written = jobs.finish(
                job_id,
                Outcome("failed", "runner-died", ran=False),
                expect=expect,
                forget_output_uploads=True,
            )
        except RuntimeError as exc:
            self.log(f"job {job_id}: could not record runner-died ({exc}); left alone")
            return
        if written is None:
            self.log(f"job {job_id}: its runner is gone but its state moved on; nothing written")
            return
        self.log(f"job {job_id} failed: runner died without writing final state")
        self._settle_secrets(job_id, written)

    # -- loop pieces -----------------------------------------------------
    def reap(self) -> None:
        for job_id, entry in list(self.running.items()):
            if entry.alive():
                continue
            self.running.pop(job_id, None)
            self._stop_sent.pop(job_id, None)
            self._stop_escalated.discard(job_id)
            self._settle(job_id, entry)
            # Its final upload may have failed, or never run.
            self._next_output_scan = 0.0

    def _settle(self, job_id: str, entry: _Running) -> None:
        """What became of a job whose runner is gone.

        The runner's last write says: a finished status, or `queued` at the
        next attempt for a preempt. A state still `running` under a live
        runner other than ours is a claim we lost -- the runner a dispatcher we
        took over from had already started -- and is adopted. Anything else
        is a runner that died: before claiming the job (still `queued` at the
        attempt we launched) or after.
        """
        try:
            state = jobs.read_state(job_id)
        except RuntimeError as exc:
            self.log(
                f"job {job_id}: its runner is gone and its state.json is unreadable ({exc}); "
                f"left alone"
            )
            return
        if state.finished:
            self.log(
                f"job {job_id} {state.status}"
                f"{f' ({state.reason})' if state.reason else ''} "
                f"exit={state.exit_code}"
            )
            return
        if state.status == "queued":
            if state.attempt > entry.attempt:
                self.log(f"job {job_id} was preempted; queued again as attempt {state.attempt}")
            else:
                self._mark_runner_died(job_id, expect="queued")
            return
        if state.runner_pid != entry.runner_pid and runner_alive(state):
            self.running[job_id] = _Running.adopted(job_id, state)
            self.log(f"job {job_id} is running under runner pid {state.runner_pid}; adopted")
            return
        self._mark_runner_died(job_id, expect="running")

    def escalate_stops(self) -> None:
        """Make a stop request stick when the runner never acts on it.

        The runner owns the kill: it polls its state, stops the job's
        processes, syncs and writes the final state. That is right when the
        runner is healthy and nothing at all when it is wedged, so a request
        it has not honoured within the grace period gets `JobProcesses.escalate`.
        A runner in its final sync is honouring it: the upload has no
        wall-clock cap by design, and a ladder that reached the runner there
        would kill the one upload that matters most, so while the phase is
        `sync` the ladder waits `SYNC_STOP_PATIENCE_S` instead.
        """
        now = self.deps.monotonic()
        grace = self.deps.kill_grace_s
        for job_id in list(self.running):
            state = self._state_or_empty(job_id)
            if state.intent is None:
                continue
            # A request another process wrote -- `gpuc cancel`, or a
            # dispatcher we took over from -- needs a clock of its own, or a
            # runner that never acts on it is never escalated either.
            elapsed = now - self._stop_sent.setdefault(job_id, now)
            # One *hung* in its final sync would hold the cards for ever, so
            # even there the ladder starts eventually.
            patience = SYNC_STOP_PATIENCE_S if state.phase == "sync" else grace
            if elapsed <= patience:
                continue
            first = job_id not in self._stop_escalated
            if first:
                self._stop_escalated.add(job_id)
                self.log(
                    f"job {job_id}: its runner has not stopped it {elapsed:.0f}s after the "
                    f"{state.intent} request; escalating"
                )
            JobProcesses.of(state).escalate(
                elapsed - patience + grace,
                grace,
                (lambda m, job_id=job_id: self.log(f"job {job_id}: {m}")) if first else None,
            )

    @staticmethod
    def _state_or_empty(job_id: str) -> jobs.JobState:
        try:
            return jobs.read_state(job_id)
        except RuntimeError:
            return jobs.JobState()

    def owned_gpus(self) -> list[str]:
        """The UUIDs of the cards this host owns *and* can see, this pass.

        `config.gpus` may name cards by nvidia-smi index, which only means
        anything against the host's current numbering, so the list is resolved
        here rather than trusted. Everything downstream -- assignment, free/busy
        accounting, `CUDA_VISIBLE_DEVICES` -- is UUIDs.
        """
        return self._resolution().owned

    def shared_gpus(self) -> list[str]:
        """The UUIDs of the cards this host may *borrow*, this pass.

        Resolved in the same call as `owned_gpus` -- a shared card is named by
        nvidia-smi index or UUID like any other -- and minus anything this host
        owns outright, which `gpus.resolve` decides: owning is the stronger
        claim, and a card in both lists would otherwise be handed out freely
        as owned and then have its usage second-guessed as shared.
        """
        return self._resolution().shared

    def _resolution(self) -> gpus.Resolution:
        """One nvidia-smi read per pass, both lists and the shared cards'
        readings against it; every change in what could not be resolved is
        logged once, not every two seconds. A driver that will not answer costs
        the pass its cards; jobs wait, for `SMI_PATIENCE_S` at most."""
        if self._cards is None:
            try:
                table, self._usage = gpus.snapshot(self.deps.smi)
                error = None
            except gpus.GpuError as exc:
                table, self._usage, error = [], {}, str(exc)
            if error != self._table_error:
                self._table_error = error
                if error:
                    self.log(f"nvidia-smi could not be read, so no card is handed out: {error}")
            self._cards = gpus.resolve(self.config.gpus, table, self.config.shared_gpus)
            described = gpus.describe_table(table)
            owned = tuple(self._cards.owned)
            if error is None and owned != self._owned:
                if self._owned is not None:
                    self.log(f"owned GPUs are now {', '.join(owned) or 'none'} ({described})")
                self._owned = owned
            for what, missing, seen in (
                ("config.gpus", self._cards.missing, "_unavailable"),
                ("config.shared_gpus", self._cards.shared_missing, "_shared_unavailable"),
            ):
                if tuple(missing) != getattr(self, seen):
                    setattr(self, seen, tuple(missing))
                    if missing:
                        self.log(
                            f"{what} lists {', '.join(missing)}, which nvidia-smi does not "
                            f"report on this host ({described}); those cards are not being "
                            f"{'handed out' if what == 'config.gpus' else 'borrowed'}"
                        )
            if tuple(self._cards.duplicates) != self._duplicates:
                self._duplicates = tuple(self._cards.duplicates)
                if self._duplicates:
                    self.log(
                        f"{', '.join(self._duplicates)} name a card already named (an index and "
                        f"its own UUID are one card, and owning beats sharing); each card is "
                        f"handed out once"
                    )
        return self._cards

    def _busy_gpus(self) -> set[str]:
        """Cards nothing may be handed this pass: those of every runner this
        dispatcher spawned or adopted, and those every `running` state on
        disk names.

        The first set covers the window before a claim, when nothing is on
        disk yet. The second covers a claim this dispatcher did not make: a
        runner the dispatcher we took over from had spawned, which claimed the
        job -- with the cards *it* was given -- after we launched our own for
        it. Until that lost claim is reaped and adopted, `running` names the
        cards we chose and the state names the ones actually in use, and
        counting only the former handed the latter to the next job in the
        queue.
        """
        return {
            uuid for entry in self.running.values() for uuid in entry.gpus
        } | self._claimed_gpus()

    def _claimed_gpus(self) -> set[str]:
        if self._claimed is None:
            claimed: set[str] = set()
            for job_id in jobs.list_job_ids():
                try:
                    state = jobs.read_state(job_id)
                except RuntimeError:
                    continue
                if state.status == "running":
                    claimed.update(state.gpus)
            self._claimed = claimed
        return self._claimed

    def free_gpus(self) -> list[str]:
        busy = self._busy_gpus()
        return [uuid for uuid in self.owned_gpus() if uuid not in busy]

    def borrowable_gpus(self) -> tuple[list[str], int]:
        """Shared cards nothing of ours holds *and* nobody else is using either,
        and how many shared cards somebody else *is* on.

        The pass's nvidia-smi read is the whole of the preflight, and it is the
        one thing standing between a borrowed card and somebody else's training
        run, so it is taken fresh each pass rather than inferred from anything
        longer-lived. Every job that pass is judged against that one reading,
        which is also what stops two of them being handed the same card, and
        what stops the preemption half of `launch_ready` disagreeing with its
        launches. The count comes from the same
        reading because it decides which short job is stepped over.

        The cards the reading found free are re-filtered on the way out: a job
        launched later in the same pass has taken its own, and those are not on
        offer twice.
        """
        busy = self._busy_gpus()
        if self._borrowable is None:
            mine_to_borrow = [uuid for uuid in self.shared_gpus() if uuid not in busy]
            unused, in_use = gpus.unused_gpus(mine_to_borrow, self._usage)
            self._borrowable = (unused, len(in_use))
            # Logged when the *set* changes, not when the numbers do: this is
            # sampled every pass a job is waiting, and somebody else's job moves
            # a utilization figure twice a second.
            if tuple(sorted(in_use)) != self._shared_in_use:
                self._shared_in_use = tuple(sorted(in_use))
                for uuid, why in sorted(in_use.items()):
                    self.log(f"shared GPU {uuid} is in use ({why}), so it is not being borrowed")
                if unused:
                    self.log(f"shared GPU(s) free to borrow: {', '.join(unused)}")
        unused, theirs = self._borrowable
        return [uuid for uuid in unused if uuid not in busy], theirs

    def _requests(self) -> list[tuple[queue.QueueEntry, plan.Request]]:
        """The queue as `plan` sees it: every queued job this dispatcher has
        not already started a runner for. A job whose spec cannot be read is
        failed here: it is the one thing about a queued job that only the
        dispatcher can decide."""
        requests: list[tuple[queue.QueueEntry, plan.Request]] = []
        for entry in self.queued():
            if entry.job_id in self.running:
                continue
            try:
                spec = jobs.read_spec(entry.job_id)
            except (RuntimeError, ValueError) as exc:
                self.log(f"job {entry.job_id} has an unreadable spec ({exc}); dropping from queue")
                self._fail_queued(entry.job_id, "bad-spec")
                continue
            requests.append(
                (
                    entry,
                    plan.Request(
                        entry.job_id,
                        spec.gpus,
                        self.config.may_borrow(spec),
                        priority=entry.priority,
                        fills=spec.auto_preempt,
                    ),
                )
            )
        return requests

    def _pool(self) -> plan.Pool:
        """This pass's cards: free, on their way back, and under jobs that may
        be stopped. A card that has dropped off nvidia-smi is in no list,
        since it is never handed out at all."""
        visible = {*self.owned_gpus(), *self.shared_gpus()}
        return plan.Pool(
            owned_free=self.free_gpus(),
            owned_present=len(self.owned_gpus()),
            shared_visible=len(self.shared_gpus()),
            owned_absent=self._unavailable,
            shared_absent=self._shared_unavailable,
            sample=self.borrowable_gpus,
            shared=frozenset(self.shared_gpus()),
            coming=[
                uuid
                for job_id, entry in self.running.items()
                if self._leaving(entry, job_id)
                for uuid in entry.gpus
                if uuid in visible
            ],
            preemptable=self.auto_preemptable(),
        )

    @staticmethod
    def _leaving(entry: _Running, job_id: str) -> bool:
        """Is this runner's attempt over, bar the runner exiting?

        Asked of the state and the attempt, not of the intent alone: a runner
        that has written its last state -- `queued` again, or finished -- is
        still alive for its mirror upload and its secrets, and its cards are
        busy until it is reaped. Counted as merely busy, the job waiting on
        them stopped being covered, a filler took the free card it held, and
        two fillers could take turns on a wide job's cards for ever. A runner
        not yet claimed (`queued` at the attempt it was launched for) is
        arriving, not leaving, and one whose state cannot be read is neither.
        """
        try:
            state = jobs.read_state(job_id)
        except RuntimeError:
            return False
        if state.status == "running":
            return state.intent is not None
        return not (state.status == "queued" and state.attempt == entry.attempt)

    def launch_ready(self) -> None:
        """Act on `plan`: start what fits, fail what never will, hold the rest,
        and stop `auto_preempt` jobs for the first job held short of cards.

        A job wider than the cards nvidia-smi reports fails on the first pass
        that sees it; while nvidia-smi is not answering, only once that has
        gone on for `SMI_PATIENCE_S`.
        """
        if self.going_away is not None:
            return
        requests = self._requests()
        attempts = {entry.job_id: entry.attempt for entry, _ in requests}
        pool = self._pool()
        now = self.deps.monotonic()
        if self._table_error is None:
            self._unreadable_since = None
        elif self._unreadable_since is None:
            self._unreadable_since = now
        patient = (
            self._unreadable_since is not None and now - self._unreadable_since < SMI_PATIENCE_S
        )
        decisions = plan.plan([request for _, request in requests], pool)
        for decision in decisions:
            job_id = decision.job_id
            if isinstance(decision, plan.Fails):
                if not patient:
                    self._fail_queued(job_id, decision.reason)
                continue
            if not isinstance(decision, plan.Assigned):
                continue
            self._launch(job_id, decision.gpus, attempts[job_id], decision.held_for)
        if self.replaced is not None:
            # A launch found the queue taken over: the stops this walk chose
            # are about jobs that may be the new owner's to run now.
            return
        self._preempt_for_waiting(decisions, requests, pool.preemptable)

    def _launch(
        self, job_id: str, assigned: list[str], attempt: int, held_for: Sequence[str] = ()
    ) -> None:
        """Start a runner for the job, and count its cards as taken from now.

        The state is not touched: the runner claims the job itself, as its
        first act, so a `running` state always names a live runner and a
        cancel that lands in between costs nothing but a runner that exits.
        Until that claim the job is still `queued` on disk, and the entry in
        `running` is what keeps the next pass from launching it twice.

        The on-disk claims are read again here, not trusted from the start of
        the pass: a runner the dispatcher we took over from started can claim
        one of these cards between the plan and this spawn, and a card two
        runners hold is the one thing the whole accounting exists to prevent.
        A card claimed since is left alone this pass; the next one plans
        around it.
        """
        self._claimed = None
        taken = set(assigned) & self._claimed_gpus()
        if taken:
            self.log(
                f"job {job_id}: {','.join(sorted(taken))} claimed by a runner since this "
                f"pass began; not launching it on those"
            )
            return
        if self._stand_down_if_replaced():
            return
        try:
            proc = self.deps.spawn_runner(job_id, assigned, attempt)
        except OSError as exc:
            self.log(f"job {job_id}: could not spawn a runner ({exc})")
            self._fail_queued(job_id, "spawn-failed")
            return
        self.running[job_id] = _Running(job_id, list(assigned), attempt, popen=proc)
        shared = set(self.shared_gpus())
        borrowed = [uuid for uuid in assigned if uuid in shared]
        note = f", borrowing {','.join(borrowed)}" if borrowed else ""
        if held_for:
            holders = ", ".join(held_for)
            note += f", on card(s) held for {holders}"
            queue.note(
                job_id,
                f"auto_preempt: started on card(s) held for job {holders}, and stopped "
                f"when that job can start",
            )
        self.log(f"launched {job_id} (pid {proc.pid}) on {','.join(assigned) or 'cpu'}{note}")

    # -- automatic preemption --------------------------------------------
    def _preempt_for_waiting(
        self,
        decisions: Sequence[plan.Decision],
        requests: Sequence[tuple[queue.QueueEntry, plan.Request]],
        preemptable: Sequence[plan.Preemptable],
    ) -> None:
        """Stop `auto_preempt` jobs when that starts a job ahead of them now.

        From the same walk as the launches, which already handed the free cards
        out, so everything still held is something they could not take, and the
        only question left is whether stopping a job that said it may be
        stopped would let one of them run. A launch that failed mid-pass leaves
        its cards free, and the next pass's walk sees them.

        **Exactly one queued job is asked that question**: the first one the
        queue is actually stuck on. Anything behind it is not a reason to stop
        anything, and the priorities are not why -- the queue is in priority
        order, so a candidate less important than a job back there is less
        important than this one too. It is the cards: a card handed back is
        dispatched in queue order like any other, so this job takes it first,
        and it is short of more than every candidate could free, or it would
        have been the job stopped for. Stopping something for the job behind it
        discards an attempt and starts neither.

        The set to stop is the walk's own (`plan.Holds.preempts`), so the jobs
        stopped are the ones the walk already kept fillers off the cards for.

        What the walk does pass is a job that is not stuck: one already holding
        every card it needs, because a stop in flight is bringing them, and the
        one job the strict order steps over, which is short of a shared card
        somebody else is using and so holds nothing (`plan.SteppedOver`).

        Three things then have to hold for the job it settles on, and they are
        what keep this from being a way to lose work for nothing:

        * it has to be enough. A preempt that frees one of the two cards the
          waiting job needs costs an attempt and starts nothing.
        * the waiting job has to be ahead of it in dispatch order. A stopped
          job is queued again at its own `(priority, job_id)`; one ahead of the
          waiting job would take its own cards straight back and be preempted
          again on the next pass for ever. At equal priority that is the usual
          case, since the running job was submitted first -- except for a job
          that took held cards as a filler, which passed the waiting job and so
          sorts behind it.
        * the cards have to be ones the waiting job could be dispatched onto.
          A borrowed card handed back is no use to a job that did not ask to
          borrow, so stopping a job for it would spend an attempt on nothing.

        One job a pass is the whole of the rule, and the cost is a pass: where
        two waiting jobs each deserve a stop, the second gets its own next time
        round, once the first one's cards count as on their way. What it gives
        up outright is narrower -- a borrower behind a job that is stuck for
        good never has a *shared* card freed for it, though the job in front
        could not be dispatched onto that card anyway -- and winning that back
        costs a second model of the dispatch order, which is the thing this is
        deliberately not.

        What makes the second attempt of a preempted job wait its turn rather
        than take its own cards straight back is `launch_ready`: the queue is
        in priority order and a job that does not fit holds the cards it is
        waiting for, so nothing behind it -- the job just stopped very much
        included -- can be launched onto them. Not even as a filler: the
        waiting job's gap is covered by cards on their way back, and a covered
        job's cards are not filled.

        There is no limit on how often one job gives way: `auto_preempt` says
        it would rather start over than hold a card something better wants, and
        a host with a steady supply of better work may never run it at all.
        """
        # Cards a job on its way out is handing back are `coming`: a gap they
        # cover needs no second job stopped for it, and leaves a `Holds` with
        # no gap, which is not stuck.
        by_id = {request.job_id: entry for entry, request in requests}
        candidates = {p.job_id: p for p in preemptable}
        for decision in decisions:
            if not isinstance(decision, plan.Holds) or not decision.gap:
                continue
            for job_id in decision.preempts:
                if not self._preempt_for(candidates[job_id], by_id[decision.job_id]):
                    # The gap is not covered any more, so the rest of the set
                    # would be attempts spent on a job that still cannot start.
                    break
            return

    def auto_preemptable(self) -> list[plan.Preemptable]:
        """The running jobs whose spec said they may be stopped for better work.

        Never one that is already stopping: its cards are counted as coming
        free instead, and a second kill request would say nothing new.
        """
        found: list[plan.Preemptable] = []
        owned = set(self.owned_gpus())
        shared = set(self.shared_gpus())
        for job_id, entry in self.running.items():
            state = self._state_or_empty(job_id)
            if state.intent is not None:
                continue
            try:
                spec = jobs.read_spec(job_id)
            except (RuntimeError, ValueError):
                continue
            if not spec.auto_preempt or state.status != "running":
                continue
            found.append(
                plan.Preemptable(
                    job_id,
                    state.priority,
                    list(entry.gpus),
                    started.timestamp() if (started := jobs.parse_time(state.started_at)) else 0.0,
                    owned=sum(1 for uuid in entry.gpus if uuid in owned),
                    borrowed=sum(1 for uuid in entry.gpus if uuid in shared),
                )
            )
        return found

    def _preempt_for(self, candidate: plan.Preemptable, waiting: queue.QueueEntry) -> bool:
        """Stop one auto-preemptable job, saying in both logs who took its place.

        The job's own log because that is where somebody looks at output that
        stops mid-run; a failure is only the dispatcher's, since the job itself
        is untouched and still running.
        """
        try:
            queue.preempt(candidate.job_id)
        except (ValueError, RuntimeError, OSError) as exc:
            self.log(
                f"job {candidate.job_id} is auto_preempt but was not stopped for "
                f"{waiting.job_id} ({exc}); it keeps its cards"
            )
            return False
        self.log(
            f"job {candidate.job_id} (auto_preempt, priority {candidate.priority}) is being "
            f"stopped so job {waiting.job_id} (priority {waiting.priority}) can have its "
            f"{len(candidate.gpus)} card(s)"
        )
        queue.note(
            candidate.job_id,
            f"auto_preempt: stopping so job {waiting.job_id} (priority {waiting.priority}) "
            f"can have these GPUs",
        )
        return True

    # -- terminate ------------------------------------------------------
    def maybe_terminate(self) -> None:
        """Idle for `idle_minutes`, start draining; once drained, terminate.

        Never blocks the loop: a drain is a deadline the passes check, while
        the uploads it waits for run beside them (`upload_pending_outputs`).
        """
        config = self.config
        if not config.ephemeral:
            return
        now = self.deps.monotonic()
        if self._drain_until is not None:
            if self.queued():
                # A submit does not check for a drain, and the job it accepted
                # is worth more than the idle timer that started this one.
                self.log("drain abandoned: a job was queued")
                paths.draining_file().unlink(missing_ok=True)
                self._drain_until = None
                self._queue_empty_since = None
                return
            self._finish_drain(now, self._drain_until)
            return
        if self._terminate_retry_at is not None and now < self._terminate_retry_at:
            return
        if self.running or self.queued():
            self._queue_empty_since = None
            return
        if self._queue_empty_since is None:
            self._queue_empty_since = now
        idle_s = now - self._queue_empty_since
        if idle_s >= config.idle_minutes * 60.0:
            self._start_drain(f"idle for {idle_s / 60.0:.1f} min", now)

    def _start_drain(self, why: str, now: float) -> None:
        """Stop taking work, and retry every pending upload at once rather
        than when its backoff says: this is the last chance they get."""
        if self._stand_down_if_replaced():
            return
        self.log(f"draining: {why}")
        jobs.atomic_write_text(paths.draining_file(), f"{why}\n")
        self._drain_until = now + DRAIN_BUDGET_S
        self._output_retry.clear()
        self._next_output_scan = 0.0
        self.upload_pending_outputs()
        self._finish_drain(now, self._drain_until)

    def _finish_drain(self, now: float, deadline: float) -> None:
        """Terminate once nothing is left to upload, or once the drain's
        budget is spent, marking what is still pending `outputs_lost`.

        An upload still in flight at the deadline is abandoned with the pod:
        an upload that never finishes would otherwise bill forever.
        """
        out_of_time = now >= deadline
        if self._upload is not None and not out_of_time:
            return
        pending = self.unconfirmed_output_jobs()
        if pending and not out_of_time:
            return
        for job_id in pending:
            error = self._output_retry_error(job_id)
            self.log(f"drain: job {job_id} OUTPUTS LOST: {error}")
            with contextlib.suppress(RuntimeError, OSError, KeyError):
                jobs.update_state(job_id, outputs_lost=True)
        self._drain_until = None
        self.terminate_now()

    def _output_retry_error(self, job_id: str) -> str:
        with contextlib.suppress(RuntimeError, OSError):
            errors = jobs.read_state(job_id).upload_errors()
            if errors:
                return errors[-1]
        return "outputs were never confirmed uploaded"

    def terminate_now(self) -> bool:
        """Mirror every job and end this rental. Only a failed *terminate*
        stops it: the host goes back to dispatching and tries again later."""
        if self._stand_down_if_replaced():
            return False
        config = self.config
        # Mirroring state is best-effort, and terminating is not: a bucket we
        # cannot reach is not a reason to keep a paid pod alive. Treated as a
        # terminate failure it kept the host up, retrying every ten minutes
        # with a fresh heartbeat -- for as long as the credentials stayed
        # broken, which is forever.
        self._guard(lambda: self._final_sync_all(config), "drain: final state mirror")
        if self._stand_down_if_replaced():
            # The config may name the pod that replaced this one, and the
            # marker would stop it dispatching.
            paths.draining_file().unlink(missing_ok=True)
            self.log("not terminating: this queue has another owner now")
            return False
        try:
            terminate.self_terminate(config, terminate_call=self.deps.terminate_call)
        except terminate.TerminateError as exc:
            paths.draining_file().unlink(missing_ok=True)
            self._terminate_retry_at = self.deps.monotonic() + TERMINATE_RETRY_S
            self.log(
                f"SELF-TERMINATE FAILED ({exc}); staying up and dispatching, "
                f"retrying in {TERMINATE_RETRY_S / 60:.0f} min"
            )
            return False
        self.log("terminate requested; waiting for the provider to stop this host")
        self.should_exit = True
        return True

    def _final_sync_all(self, config: jobs.HostConfig) -> None:
        if not config.s3_prefix:
            return
        errors: list[str] = []
        for job_id in jobs.list_job_ids():
            try:
                warning = sync.final_meta_sync(
                    job_id, config.s3_prefix, runner=self.deps.command_runner
                )
            except sync.SyncError as exc:
                errors.append(str(exc))
                continue
            if warning:
                self.log(f"job {job_id}: {warning}")
        if errors:
            raise sync.SyncError("; ".join(errors))

    # -- outputs still only on this host ----------------------------------
    def unconfirmed_output_jobs(self) -> list[str]:
        """Finished jobs whose `outputs:` are still only on this host.

        Not a running job, whose files are its runner's, nor a queued one: a
        preempted job is queued holding what its stopped attempt produced,
        and its next attempt uploads them along with everything else. An
        upload from here would race that attempt rewriting the same files.
        """
        return [job_id for job_id, pending in self._finished_jobs() if pending]

    def _finished_jobs(self) -> Iterator[tuple[str, bool]]:
        """Every finished job, and whether its outputs are pending."""
        for job_id in jobs.list_job_ids():
            try:
                state = jobs.read_state(job_id)
                spec = jobs.read_spec(job_id)
            except (RuntimeError, ValueError):
                continue
            if state.finished:
                yield job_id, bool(cleanup.outputs_pending(job_id, spec, state))

    def upload_pending_outputs(self) -> None:
        """Upload the outputs of every finished job that still has them only
        here, one job at a time and beside the loop, retrying failures.

        The one way outputs reach their destination after the attempt that
        produced them: a runner whose final upload failed, a runner that died,
        a queued job cancelled with an earlier attempt's outputs. A rental's
        drain only waits for this. Looked for every `OUTPUT_RETRY_INTERVAL_S`,
        and at once after an upload finishes or a runner dies.
        """
        upload = self._upload
        if upload is not None:
            if not upload.done.is_set():
                return
            self._upload = None
            self._upload_finished(upload)
        now = self.deps.monotonic()
        if now < self._next_output_scan:
            return
        self._next_output_scan = now + OUTPUT_RETRY_INTERVAL_S
        config = self.config
        for job_id, pending in self._finished_jobs():
            if not pending:
                # Its outputs went up, or the workdir that held them is gone:
                # nothing will upload with its secrets again.
                if paths.job_env_file(job_id).exists():
                    cleanup.remove_secrets(job_id)
                continue
            retry = self._output_retry.get(job_id)
            if retry is not None and now < retry.due:
                continue
            started = _Upload(job_id)
            try:
                self.deps.in_background(functools.partial(self._upload_outputs, started, config))
            except RuntimeError as exc:
                # No thread to run it: the next scan tries again.
                self.log(f"job {job_id}: could not start its output upload ({exc})")
                return
            self._upload = started
            if started.done.is_set():
                # Already over: collect it now rather than a pass later.
                self._upload = None
                self._upload_finished(started)
                continue
            return

    def _upload_finished(self, upload: _Upload) -> None:
        job_id = upload.job_id
        now = self.deps.monotonic()
        # The next job need not wait for the next scan; this one is either
        # done or waiting out its own retry.
        self._next_output_scan = 0.0
        if upload.error is not None:
            previous = self._output_retry.get(job_id)
            interval = (
                OUTPUT_RETRY_INTERVAL_S
                if previous is None
                else min(previous.interval * 2, OUTPUT_RETRY_MAX_INTERVAL_S)
            )
            self._output_retry[job_id] = _Retry(now + interval, interval, upload.error)
            message = f"output upload failed ({upload.error}); retrying in {interval / 60:.0f} min"
            self.log(f"job {job_id}: {message}")
            if previous is None or previous.error != upload.error:
                # The job's own log says it once; every retry is the dispatcher log's.
                queue.note(job_id, message)
            return
        self._output_retry.pop(job_id, None)
        self.log(f"job {job_id}: outputs uploaded")
        queue.note(job_id, "outputs uploaded by the dispatcher")
        with contextlib.suppress(RuntimeError, OSError):
            self._settle_secrets(job_id, jobs.read_state(job_id))

    def _upload_outputs(self, upload: _Upload, config: jobs.HostConfig) -> None:
        """Beside the loop: upload, then mirror the state that records it.
        Anything raised is the upload's failure, never the thread's."""
        job_id = upload.job_id
        env: dict[str, str] | None = None
        try:
            spec = jobs.read_spec(job_id)
            # As the runner's own uploads and mirror were made: on a host with
            # no keys of its own the job's secrets are the only credentials,
            # and the file is kept for exactly this (`cleanup.settle_secrets`).
            env = jobs.job_env(spec, config.apply_env(dict(os.environ)))
            # Only what is pending: an output never written is no failure here,
            # and one already confirmed need not go up again.
            sync.sync_outputs(
                cleanup.pending_outputs(job_id, spec, jobs.read_state(job_id)),
                paths.workdir(job_id),
                job_id,
                min_age_s=0.0,
                runner=self.deps.command_runner,
                timeout=None,
                env=env,
            )
            jobs.update_state(job_id, outputs_lost=False)
        except sync.SyncError as exc:
            upload.error = str(exc)
        except Exception as exc:
            upload.error = repr(exc)
            log_line(f"job {job_id}: output upload raised:\n{traceback.format_exc()}")
        else:
            self._mirror_after_upload(job_id, config, env)
        finally:
            upload.done.set()

    def _mirror_after_upload(
        self, job_id: str, config: jobs.HostConfig, env: dict[str, str] | None
    ) -> None:
        """So the mirror's state says the outputs arrived. Best-effort, as for
        the runner: the local state is the authority."""
        try:
            warning = sync.final_meta_sync(
                job_id, config.s3_prefix, runner=self.deps.command_runner, env=env
            )
        except sync.SyncError as exc:
            warning = f"state not mirrored after its outputs were uploaded: {exc}"
        if warning:
            log_line(f"job {job_id}: {warning}")

    # -- retention -------------------------------------------------------
    def sweep_stale_incoming(self) -> None:
        """Remove job dirs a `gpuc submit` started building and never accepted.

        The client owns a job until `enqueue` renames its dir into `jobs/`, so
        a dir still under `incoming/` an hour later is a submit that died, and
        the host was never asked to run it. Hourly, like the other reclaims.
        """
        now = self.deps.monotonic()
        if (
            self._last_incoming_sweep_at is not None
            and now - self._last_incoming_sweep_at < RETENTION_INTERVAL_S
        ):
            return
        self._last_incoming_sweep_at = now
        removed, errors = cleanup.remove_stale_incoming()
        for name in removed:
            self.log(f"removed incoming/{name}: a submit that never finished enqueueing it")
        for error in errors:
            self.log(f"incoming: {error}")

    def maybe_reclaim(self) -> None:
        """Run the two retention horizons at startup, then at most once an hour.

        They are separate because they cost different things. `workdir_days`
        reclaims only what `gpuc requeue` can rebuild from git, so it is short
        by default and needs no mirror; `retention_days` deletes the record of
        a run, so it is long, opt-in, and never forced -- an automatic sweep
        that could bin the only copy of a job's log is not something anyone
        should have to opt out of.

        Both passes go through `automatic=True`, which is what keeps a sweep
        nobody asked for off a job that said `cleanup: never` or whose
        `outputs:` have not reached the mirror yet.

        Purge first, then one workdir sweep at the shorter horizon: a purge
        that refuses a job dir still reclaims its workdir once it is old
        enough, which is the same rule `gpuc clean --purge` implies, and
        `workdir_days` only shortens it.
        """
        now = self.deps.monotonic()
        if self._last_reclaim_at is not None and now - self._last_reclaim_at < RETENTION_INTERVAL_S:
            return
        self._last_reclaim_at = now
        purge_days = self.config.retention_days
        if purge_days is not None:
            self._purge(purge_days)
        horizons = [d for d in (self.config.workdir_days, purge_days) if d is not None]
        if horizons:
            self._sweep_workdirs(min(horizons))

    def _purge(self, days: float) -> None:
        result = cleanup.purge_job_dirs(
            older_than_days=days, now=self.deps.utcnow(), evidence=cleanup.Evidence(automatic=True)
        )
        if result.purged:
            self.log(
                f"retention ({days:g} days): purged {len(result.purged)} job dir(s), freeing "
                f"{cleanup.human_bytes(result.freed_bytes)}; purged: "
                f"{', '.join(c.job_id for c in result.purged)}"
            )
        for error in result.errors:
            self.log(f"retention: {error}")

    def _sweep_workdirs(self, days: float) -> None:
        result = cleanup.clean(
            older_than_days=days, now=self.deps.utcnow(), evidence=cleanup.Evidence(automatic=True)
        )
        if result.removed:
            self.log(
                f"workdirs ({days:g} days): removed {len(result.removed)} workdir(s), freeing "
                f"{cleanup.human_bytes(result.freed_bytes)}; "
                f"{', '.join(c.job_id for c in result.removed)}"
            )
        for error in result.errors:
            self.log(f"workdirs: {error}")

    # -- main ------------------------------------------------------------
    def run_once(self) -> None:
        if self._stand_down_if_replaced():
            return
        self._config = jobs.read_config()
        paths.follow_scratch(self._config.env)
        self._requeue_other_boots()
        self._cards = None
        self._borrowable = None
        self._queued = None
        self._claimed = None
        self._draining = None
        self.reap()
        if self.replaced is not None:
            return
        self.escalate_stops()
        self.launch_ready()
        # The listing is shared by the walk above and by nothing after it: a
        # reclaim can take seconds, and a job accepted during it must
        # be seen by the idle clock.
        self._queued = None
        self.maybe_reclaim()
        self.sweep_stale_incoming()
        self.upload_pending_outputs()
        self.maybe_terminate()

    def _stand_down_if_replaced(self) -> bool:
        """Stop serving a queue another machine has taken over (see `owner`),
        writing nothing more.

        The runners are left to stand down themselves: each checks the same
        record, and it alone knows exactly which processes its job is running
        now. The new owner has already queued their jobs again, their runners
        being from another boot.
        """
        if self.replaced is not None:
            return True
        self.replaced = owner.replaced_by(self.instance)
        if self.replaced is None:
            return False
        self.log(f"STANDING DOWN: {self.replaced} has taken over this queue; writing nothing more")
        self.running.clear()
        self.should_exit = True
        return True

    def _requeue_other_boots(self) -> None:
        """Queue again every running job whose runner is from another boot.

        At startup `adopt_orphans` does it; this catches the one a runner on
        the machine this one took over from claimed after that, before it saw
        the takeover and stood down without a word. Only for
        `REQUEUE_WINDOW_S` after a takeover, every `REQUEUE_SCAN_S`, since it
        reads every job's state.
        """
        now = self.deps.monotonic()
        if self._requeue_until is None or now > self._requeue_until:
            return
        if self._last_requeue_scan is not None and now - self._last_requeue_scan < REQUEUE_SCAN_S:
            return
        self._last_requeue_scan = now
        for job_id in jobs.list_job_ids():
            if job_id in self.running:
                continue
            with contextlib.suppress(RuntimeError):
                state = jobs.read_state(job_id)
                if state.status == "running" and runner_from_another_boot(state):
                    self._requeue_after_restart(job_id)

    def idle_and_not_ephemeral(self) -> bool:
        """Time for a persistent host's dispatcher to exit. Not mid-upload,
        but not waiting out a failed one's retry either: its outputs stay on
        this host, and the next dispatcher to start tries again first thing."""
        return (
            not self.running
            and not self.queued()
            and self._upload is None
            and not self.config.ephemeral
        )

    def run(self, lock: DispatcherLock) -> int:
        lock.start_heartbeat()
        self.log(f"dispatcher started (pid {os.getpid()}, pgid {os.getpgid(0)})")
        code = 0
        try:
            try:
                previous = owner.claim(
                    self.instance, sleep=self.deps.sleep, now=self.deps.monotonic
                )
            except owner.Busy as busy:
                self.log(f"not starting: {busy}")
                return 0
            if previous is not None:
                self.log(f"taking this queue over from {previous}")
                self._requeue_until = self.deps.monotonic() + REQUEUE_WINDOW_S
            lock.owner = self.instance
            if paths.draining_file().exists():
                # A drain is this process's state, never inherited: a
                # predecessor that died or was replaced mid-drain left a
                # marker that would stop this one dispatching forever.
                paths.draining_file().unlink(missing_ok=True)
                self.log("removed a draining marker left by an earlier dispatcher")
            self._guard(self.adopt_orphans)
            while not self.should_exit:
                lock.beat()
                healthy = self._guard(self.run_once)
                if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    code = 1
                    break
                # "Nothing to do" is only trustworthy from an iteration that
                # actually ran: a failing one knows nothing about the queue.
                if healthy and self.idle_and_not_ephemeral():
                    break
                self.deps.sleep(LOOP_INTERVAL_S)
        finally:
            lock.release()
        self.log("dispatcher exiting")
        return code

    def _guard(self, step: Callable[[], None], label: str | None = None) -> bool:
        """Run one loop step, returning whether it succeeded. A bug in one
        iteration must not take the queue down, but an error that repeats
        forever is not worth spinning on."""
        try:
            step()
        except Exception:
            self.consecutive_failures += 1
            self.log(
                f"{label or getattr(step, '__name__', step)} failed "
                f"({self.consecutive_failures}/{MAX_CONSECUTIVE_FAILURES}): "
                f"{traceback.format_exc()}"
            )
            if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                self.log(
                    f"GIVING UP: {MAX_CONSECUTIVE_FAILURES} consecutive dispatcher failures. "
                    f"No further jobs will be launched until a dispatcher is restarted; "
                    f"running jobs are untouched. See the traceback above."
                )
            return False
        self.consecutive_failures = 0
        return True


def main(_: object = None) -> int:
    """A dispatcher dies where the handover's SIGTERM finds it, and may: every
    write it makes is one atomic compare-and-set, its runners are in sessions
    of their own and claim their jobs themselves, and the successor adopts
    what it finds running. There is no pass worth finishing first."""
    dispatcher = Dispatcher()
    lock = DispatcherLock()
    if not lock.acquire():
        return 0
    return dispatcher.run(lock)
