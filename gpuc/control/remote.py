"""One way to reach a host and one way to ask it something.

A `HostSession` is a transport plus the three things every on-host command
needs: the resolved gpuc home, an interpreter to run the package with, and
the host's own `config.json`, read fresh when the session opens. Everything
that decides something about a host reads `session.config`; the registry's
cache is for listings.

`ask` is the one answer to "can this host be asked, and what did it say":
`Answered`, `Unaskable` with the reason, or `Gone`. Every command that talks
to a host goes through it, so "could not ask" is spelled once.
"""

from __future__ import annotations

import json
import os
import re
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from gpuc.control.config import (
    ConfigError,
    HostEntry,
    Settings,
    transport_for,
    update_cache,
)
from gpuc.control.providers.base import Pod, ProviderError, Providers
from gpuc.control.transport import (
    DEFAULT_TIMEOUT_S,
    CommandResult,
    LocalToolMissing,
    SshUnusable,
    Transport,
    TransportError,
)
from gpuc.host import jobs
from gpuc.host.jobs import HostConfig

MAX_PARALLEL_HOSTS = 8
"""How many hosts one command asks at once."""

PYTHON_FLOOR = (3, 11)
PYTHON_FLOOR_TEXT = ".".join(str(part) for part in PYTHON_FLOOR)
"""What the on-host package needs; bootstrap spells the same tuple for `uv`."""

USAGE_EXIT = 2
"""What the on-host CLI exits with for an argv it does not know: argparse's
code, and the sign of a host on a build that predates the request."""


class RemoteError(RuntimeError):
    def __init__(self, host: str, command: str, detail: str) -> None:
        super().__init__(f"{detail}\n  host: {host}\n  command: {command}")


def reason_of(exc: BaseException) -> str:
    """One line saying why a host could not be asked.

    The last non-empty line of the stderr the failed command carried, when
    the error carries a `CommandResult` -- or is a `RemoteError` wrapping one,
    whose own first line repeats the argv: that is where ssh puts `Connection
    refused`, `Permission denied (publickey)` and `Host key verification
    failed`, while the first line of a `TransportError` is the argv, which
    names nothing. Otherwise the first line of the message: an error with
    words of its own keeps them.
    """
    result = getattr(exc, "result", None)
    if result is None and isinstance(exc, RemoteError):
        result = getattr(exc.__cause__, "result", None)
    if isinstance(result, CommandResult):
        lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
        if lines:
            return lines[-1]
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    return lines[0] if lines else type(exc).__name__


def env_prefix(env: Mapping[str, str] | None) -> str:
    """``K="v" `` assignments for a remote command, or ``""`` for most hosts.

    ``env`` is the host's own `HostConfig.env`. Everything started on the host
    gets it -- the package (whose dispatcher's environment every job inherits)
    and bootstrap's installs, so `uv tool install` populates the cache this
    host uses.
    """
    return "".join(f'{key}="{value}" ' for key, value in sorted((env or {}).items()))


def host_python(python: str, home: str, env: Mapping[str, str] | None = None) -> str:
    """The interpreter, with the on-host package importable and gpuc home
    pinned: the prefix of every command that runs the host's own code."""
    return f'{env_prefix(env)}GPUC_HOME="{home}" PYTHONPATH="{home}/pkg" "{python}"'


def host_command(python: str, home: str, args: str, env: Mapping[str, str] | None = None) -> str:
    """One invocation of the on-host package, with its environment pinned."""
    return f"{host_python(python, home, env)} -m gpuc.host {args}"


def config_file(home: str) -> str:
    return f"{home}/config.json"


NO_CONFIG = "__gpuc_no_config__"
"""What the host says when it has no `config.json`, so that "there is none" is
never confused with "it is there and did not parse" -- the second is a file
somebody's host is running on, and replacing it would be the drift this whole
model exists to stop. A marker rather than an exit code, because a host prints
things around our output (a MOTD, a shell rc warning) that no parse can
distinguish from a config that is simply broken."""


@dataclass
class HostConfigRead:
    """One read of a host's `config.json`: the document, no file, or a reason.

    Three answers because they lead three places. A document is what the host
    is. No file is a host nobody has set up (or whose home was wiped), and the
    one case anything may write a first config for. Unreadable -- there but
    not JSON, or a transport that failed mid-read -- is a file the host may be
    running on, and nothing here writes over it.
    """

    document: dict[str, Any] | None = None
    unreadable: str | None = None

    @property
    def missing(self) -> bool:
        return self.document is None and self.unreadable is None

    @property
    def config(self) -> HostConfig:
        return HostConfig.from_dict(self.document or {})


def read_config(transport: Transport, home: str) -> HostConfigRead:
    """The host's own `config.json`, the one read every command works from."""
    path = config_file(home)
    command = f'if [ -f "{path}" ]; then cat "{path}"; else echo {NO_CONFIG}; fi'
    try:
        result = transport.run(command, timeout=DEFAULT_TIMEOUT_S, check=False)
    except TransportError as exc:
        return HostConfigRead(unreadable=reason_of(exc))
    if result.returncode != 0:
        return HostConfigRead(
            unreadable=f"`cat {path}` exited {result.returncode}: {_tail(result.output, 3)}"
        )
    # Parsed first: a config whose own values happen to hold the marker is
    # still a config, and it is the one thing here that must not be mistaken
    # for a host that has none.
    document = parse_last_json(result.stdout)
    if isinstance(document, dict):
        return HostConfigRead(document)
    if NO_CONFIG in result.stdout:
        return HostConfigRead()
    return HostConfigRead(unreadable=f"{path} is there but holds no JSON object")


def write_config(
    transport: Transport, home: str, patch: Mapping[str, Any], *, host: str
) -> dict[str, Any]:
    """Apply `patch` to the host's `config.json` and return what it now holds.

    The client is the one writer of this file: read what is there, merge with
    the same rule the host reads it by (`jobs.merged_config`), and replace by
    rename -- never truncated in place, because a dispatcher may be reading
    it. A config that could not be read is left alone, however small the
    patch: a host is that file, and a write over one we cannot see is the
    drift the whole model exists to stop.
    """
    read = read_config(transport, home)
    if read.unreadable:
        raise RemoteError(
            host,
            f'cat "{config_file(home)}"',
            f"the host's own config could not be read, so it was left alone: {read.unreadable}\n"
            f"Check that {config_file(home)} is readable and holds JSON; delete it to start "
            f"that host again.",
        )
    document = jobs.merged_config(read.document or {}, patch)
    put_config(transport, home, document)
    return document


def put_config(transport: Transport, home: str, document: Mapping[str, Any]) -> None:
    """Replace `config.json` wholesale, by rename.

    Creates gpuc home 0700 *if it is not there*: this runs before
    `paths.ensure_layout` on a host being registered for the first time, and a
    default-umask mkdir would leave the queue and every job dir readable by
    every other user of a shared box. An existing directory keeps its mode, as
    `ensure_persistent_root` does -- re-chmodding one is not ours to do.
    """
    tmp = f"{home}/.config.json.{os.getpid()}.tmp"
    quoted = shlex.quote(tmp)
    transport.run(
        f'if [ ! -d "{home}" ]; then mkdir -p "{home}"; chmod 700 "{home}"; fi',
        timeout=DEFAULT_TIMEOUT_S,
        check=True,
    )
    transport.put_file(json.dumps(dict(document), indent=2, sort_keys=True) + "\n", tmp, 0o644)
    try:
        transport.run(
            f"mv -f {quoted} {shlex.quote(config_file(home))}",
            timeout=DEFAULT_TIMEOUT_S,
            check=True,
        )
    except TransportError:
        transport.run(f"rm -f {quoted}", timeout=DEFAULT_TIMEOUT_S, check=False)
        raise


@dataclass
class HostSession:
    entry: HostEntry
    transport: Transport
    home: str
    python: str
    config_read: HostConfigRead
    """The host's `config.json` as read when this session opened, or why it
    could not be. Refreshed by `write_config`, so what a session decides on
    is always the host's own answer."""
    record: bool = True
    """Whether what this session reads and writes goes into the registry's
    cache on the way past. Off for a poll: a dashboard never writes the
    registry."""

    @property
    def config(self) -> HostConfig:
        return self.config_read.config

    @property
    def env(self) -> dict[str, str]:
        """The host's own job environment, prefixed to every command run here."""
        return self.config.env

    def write_config(self, patch: Mapping[str, Any]) -> dict[str, Any]:
        document = write_config(self.transport, self.home, patch, host=self.entry.name)
        self.config_read = HostConfigRead(document)
        if self.record:
            update_cache(self.entry.name, config=document)
        return document

    def job_dir(self, job_id: str) -> str:
        return f"{self.home}/jobs/{job_id}"

    def staging_dir(self, job_id: str) -> str:
        """Where `submit` builds a job before `enqueue` accepts it by renaming
        the dir into `jobs/`; see `gpuc.host.queue.enqueue`."""
        return f"{self.home}/incoming/{job_id}"

    def run(self, command: str, *, timeout: float = DEFAULT_TIMEOUT_S) -> CommandResult:
        return self.transport.run(command, timeout=timeout, check=False)

    def host_cli(
        self, args: str, *, timeout: float = DEFAULT_TIMEOUT_S, check: bool = True
    ) -> CommandResult:
        command = host_command(self.python, self.home, args, self.env)
        result = self.transport.run(command, timeout=timeout, check=False)
        if result.returncode == USAGE_EXIT and "gpuc.host: error:" in result.stderr:
            raise RemoteError(
                self.entry.name,
                command,
                f"host {self.entry.name} runs a gpuc build that does not understand "
                f"`{args}`; `gpuc host bootstrap {self.entry.name}` ships this one, and "
                f"running jobs are not disturbed\n{_tail(result.stderr, 2)}",
            )
        if check and result.returncode != 0:
            raise RemoteError(
                self.entry.name,
                command,
                f"`python -m gpuc.host {args}` exited {result.returncode}\n"
                f"{_tail(result.output)}\n"
                f"If the package is missing, run: gpuc host bootstrap {self.entry.name}",
            ) from TransportError(result)
        return result

    def host_json(
        self, args: str, *, timeout: float = DEFAULT_TIMEOUT_S, check: bool = True
    ) -> Any:
        """The JSON document a host subcommand printed.

        `check=False` for the subcommands whose document *is* the report of a
        failure -- `clean` and `purge` exit 1 with a populated `errors` and a
        full account of what they did and did not delete, and raising on the
        exit code would throw that account away. A host that printed no
        document at all is still an error either way.
        """
        result = self.host_cli(args, timeout=timeout, check=check)
        document = parse_last_json(result.stdout)
        if document is _NO_JSON:
            exited = f"exited {result.returncode} and " if result.returncode else ""
            raise RemoteError(
                self.entry.name,
                host_command(self.python, self.home, args, self.env),
                f"{exited}expected JSON on stdout, got:\n{_tail(result.output)}",
            )
        return document


_NO_JSON = object()


def parse_last_json(text: str) -> Any:
    """The last JSON document on stdout, or ``_NO_JSON``.

    Hosts print things we do not control around our output -- a MOTD, an
    activation notice, a warning from a shell rc file -- so the document we
    want is the last one in the stream, not the whole stream. Every line that
    could begin a document is tried with raw_decode, and the winner is the one
    that *ends* last: inside a pretty-printed report every nested object also
    starts a line, and the outermost one is the answer.
    """
    decoder = json.JSONDecoder()
    best: tuple[int, int] | None = None
    document: Any = _NO_JSON
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped[:1] in ("{", "["):
            start = offset + len(line) - len(stripped)
            try:
                parsed, consumed = decoder.raw_decode(text[start:])
            except json.JSONDecodeError:
                parsed, consumed = None, None
            if consumed is not None:
                candidate = (start + consumed, -start)
                if best is None or candidate > best:
                    best, document = candidate, parsed
        offset += len(line)
    return document


def _tail(text: str, lines: int = 10) -> str:
    return "\n".join(text.strip().splitlines()[-lines:])


def resolve_home(transport: Transport, entry: HostEntry) -> str:
    """Expand ``$HOME/.gpuc`` on the host: rsync and tail need a real path."""
    template = entry.remote_home
    if "$" not in template and "~" not in template:
        return template.rstrip("/")
    try:
        result = transport.run(f'printf %s "{template}"', timeout=DEFAULT_TIMEOUT_S, check=True)
    except TransportError as exc:
        raise RemoteError(
            entry.name,
            f'printf %s "{template}"',
            f"could not reach host {entry.name}: {exc}\n"
            f"Check `gpuc host list`, then: gpuc host probe {entry.name}",
        ) from exc
    home = result.stdout.strip()
    if not home:
        raise RemoteError(entry.name, template, "host returned an empty $GPUC_HOME")
    return home.rstrip("/")


def uv_python_find(uv: str, env: str = "") -> str:
    """The shell line that asks `uv` (already quoted) for an interpreter that
    can run the package, prefixed by `env`.

    From $HOME, without the project and without an inherited VIRTUAL_ENV:
    otherwise `uv python find` returns the venv of whatever directory the
    control side was invoked from (`uv run gpuc ...` exports VIRTUAL_ENV),
    and the host would be pinned to an interpreter that can disappear.
    """
    return (
        f'cd "$HOME" && {env}env -u VIRTUAL_ENV -u UV_PROJECT_ENVIRONMENT '
        f"{uv} python find --no-project '>={PYTHON_FLOOR_TEXT}' 2>/dev/null"
    )


_SAY_VERSION = "-c 'import sys; print(sys.executable, sys.version.split()[0])'"
_HOME_UV = '"$HOME/.local/bin/uv"'
PYTHON_PROBE = (
    f"if [ -x {_HOME_UV} ]; then p=$({uv_python_find(_HOME_UV)}); "
    f'[ -n "$p" ] && "$p" {_SAY_VERSION}; fi; '
    f"if command -v python3 >/dev/null 2>&1; then python3 {_SAY_VERSION}; fi"
)
"""An interpreter that can run the on-host package: the one uv manages for
this user if there is one, else the system `python3`, each as `path version`
for `usable_python` to judge. The same question `gpuc host probe` asks,
without the rest of the probe."""


def usable_python(text: str) -> str | None:
    """The first `path version` line in `text` whose version can run the package.

    The version is judged here rather than trusted: a `python3` that is 3.8 is
    the commonest thing on an old box, and the package would import and then
    fail on the first `match`.
    """
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2 or not parts[0].startswith("/"):
            continue
        try:
            version = tuple(int(piece) for piece in parts[1].split(".")[:2])
        except ValueError:
            continue
        if version >= PYTHON_FLOOR:
            return parts[0]
    return None


def probe_python(transport: Transport) -> str | None:
    result = transport.run(PYTHON_PROBE, timeout=DEFAULT_TIMEOUT_S, check=False)
    return usable_python(result.stdout)


def open_session(
    entry: HostEntry,
    settings: Settings | None = None,
    *,
    record: bool = True,
) -> HostSession:
    """Open a host: resolve its home, read its config, find an interpreter.

    The interpreter is the cached one where a bootstrap or probe left one,
    else the host is asked (`PYTHON_PROBE`): a host somebody else bootstrapped
    answers `status` and `host set` from here the moment it is registered.
    What was read is recorded in the registry's cache on the way past
    (`record`), so the offline listings say what the host said a moment ago;
    a poll that runs every few seconds passes `record=False`, because a
    dashboard must never write the registry.
    """
    transport = transport_for(entry, settings)
    home = resolve_home(transport, entry)
    config_read = read_config(transport, home)
    python = entry.python or probe_python(transport)
    if python is None:
        raise RemoteError(
            entry.name,
            "open_session",
            f"host {entry.name!r} has no Python >= {PYTHON_FLOOR_TEXT} to run "
            f"the package with.\nRun: gpuc host bootstrap {entry.name}",
        )
    if record and (config_read.document is not None or python != entry.python):
        update_cache(
            entry.name,
            config=config_read.document,
            python=None if python == entry.python else python,
        )
    return HostSession(entry, transport, home, python, config_read, record)


@dataclass
class Answered:
    """The host was reached; `payload` is what it printed for `verb`, or None
    when no verb was asked. `pod` is the provider's view of a rental's pod,
    and `pod_error` why the provider could not be asked -- an answer with one
    of those is still an answer, and still a failure to report."""

    session: HostSession
    payload: dict[str, Any] | None = None
    pod: Pod | None = None
    pod_error: str | None = None


@dataclass
class Unaskable:
    """The host could not be asked, and may still hold whatever it holds.

    One state for every way that happens -- ssh failed, the provider still
    has the pod and nothing can run on it, the provider could not be read, a
    registry entry this build would not validate -- because every consumer
    does the same thing with all of them: report the reason and infer
    nothing. The mirror is never the answer for a host in this state. The
    reason says what to do next; `pod` is what the provider said, for
    `status` to print.
    """

    reason: str
    pod: Pod | None = None


@dataclass
class Gone:
    """The host does not exist any more: the provider reports its pod
    terminated or missing, or the index names a host this machine has no
    entry for. The state every rental reaches, not a failure: the mirror is
    the answer, and the caller that commands share forgets the entry."""

    reason: str
    pod: Pod | None = None


Asked = Answered | Unaskable | Gone
"""What asking a host produces. Exactly one of three, decided once."""


NOBODY_THERE = re.compile(
    r"Connection refused|No route to host|Network is unreachable|"
    r"Could not resolve hostname|Host key verification failed|REMOTE HOST IDENTIFICATION"
)
"""What ssh says when nothing, or something other than the pod, is at its
address: the answers that, beside a provider with no record of the pod,
settle that it has ended. A timeout or a refused key does not: a busy sshd
or a pod this machine's key was never let into is still a pod."""


def rental_state(
    entry: HostEntry,
    providers: Providers | None,
    settings: Settings | None = None,
    session: HostSession | None = None,
) -> Unaskable | Gone | tuple[Pod | None, str | None]:
    """The provider's word on a rental's pod, before the host is asked anything.

    A pod the provider reports ended or dead is never dialled: the ssh would
    hang and then print a stack about a refused connection, which tells nobody
    anything. A dead pod is `Unaskable` with the provider's status and the
    two commands that end or forget it, since the provider still bills for
    it. Otherwise the pod (or None for a host that is not rented) and why the
    provider could not be asked, which rides along as a failure rather than
    stopping the host being asked.

    A pod the provider has no record of is `Gone` only if ssh cannot reach
    it either. "No such pod" is also the answer about one another account
    rented -- Vast gives it to a personal key about a team's instance -- and
    reading it as an ending had every command run under the other key forget
    live rentals (#171). So the provider's silence is only an ending beside
    an ssh that finds nothing there (`NOBODY_THERE`); a host that answers is
    asked as usual, and an ssh that proves neither is `Unaskable`.
    """
    if entry.rental is None:
        return None, None
    provider = (providers or {}).get(entry.rental.provider)
    if provider is None:
        return None, None
    pod_id = entry.rental.pod_id
    try:
        pod = provider.get(pod_id)
    except ProviderError as exc:
        return None, f"could not read pod {pod_id}: {exc}"
    if pod is None:
        unlisted = f"{provider.name} has no pod {pod_id} for this {provider.api_key_env}"
        try:
            transport = session.transport if session else transport_for(entry, settings)
            transport.run("true", timeout=DEFAULT_TIMEOUT_S, check=True)
        except ConfigError:
            return Gone(f"pod {pod_id} no longer exists; this rental has ended")
        except (TransportError, OSError) as exc:
            if not isinstance(exc, (LocalToolMissing, SshUnusable)) and NOBODY_THERE.search(
                str(exc)
            ):
                return Gone(f"pod {pod_id} no longer exists; this rental has ended")
            return Unaskable(
                f"{unlisted}, and ssh could not tell whether the host is still there: "
                f"{reason_of(exc)}. If it was rented with another account's key, use that "
                f"key; `gpuc host remove {entry.name}` forgets it"
            )
        return None, (
            f"{unlisted}, but the host answers: it was probably rented with another "
            f"account's key, which this command needs to see or end it"
        )
    if provider.is_gone(pod):
        return Gone(f"pod {pod_id} is {pod.status}; this rental has ended", pod)
    if provider.is_dead(pod):
        return Unaskable(
            f"pod {pod_id} is {pod.status}; `gpuc host terminate {entry.name}` ends it, "
            f"`gpuc host remove {entry.name}` forgets it",
            pod,
        )
    return pod, None


def ask(
    entry: HostEntry,
    verb: str | None,
    settings: Settings | None = None,
    *,
    providers: Providers | None = None,
    session: HostSession | None = None,
    check: bool = True,
) -> Asked:
    """Ask a host `verb` (an on-host subcommand, or None for the session alone).

    A rental is looked up at its provider first, when one is given
    (`rental_state`). `check=False` for a verb whose refusal *is* the document
    -- a cancel of a finished job -- so the host's reason survives the exit
    code. An ssh that fails is `Unaskable` with what ssh said and, after it,
    the provider's complaint if it had one: neither is hidden.
    """
    state = rental_state(entry, providers, settings, session)
    if isinstance(state, (Unaskable, Gone)):
        return state
    pod, pod_error = state
    try:
        session = session or open_session(entry, settings, record=False)
        payload = session.host_json(verb, timeout=60.0, check=check) if verb else None
    except (RemoteError, TransportError, ConfigError, OSError) as exc:
        return Unaskable(_with_pod_error(reason_of(exc), pod_error), pod)
    if verb is not None and not isinstance(payload, dict):
        kind = type(payload).__name__
        why = f"host {entry.name} answered `{verb}` with {kind}, not a JSON object"
        return Unaskable(_with_pod_error(why, pod_error), pod)
    return Answered(session, payload, pod, pod_error)


def _with_pod_error(why: str, pod_error: str | None) -> str:
    return f"{why}; {pod_error}" if pod_error else why
