"""Turn constraints into a bootstrapped rented host, or give the money back.

The local side owns an ephemeral host until it has proven healthy, so every
failure path here ends in a terminate the provider has confirmed before the
next offer is tried: a `draining` marker or an unreachable pod is never enough
to justify a second create (that is how you double-bill).

Nothing outside this process watches a pod it is bringing up: if anything
goes wrong before the host is registered -- including a Ctrl-C -- the pod is
terminated on the way out, and a terminate that fails is reported loudly for
`gpuc pods` to show, because from then on it bills until a person ends it.

One ceiling bounds the whole attempt, every offer included. A failure is one
of three things (`Verdict`): this offer is bad and the next may not be; the
attempt cannot succeed however many pods it buys; or nothing is wrong yet and
the poll should go on. The first buys another pod, the second stops before
it can, and the third is the only one that costs nothing.
"""

from __future__ import annotations

import re
import secrets
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

from gpuc.control import rented
from gpuc.control.bootstrap import (
    DEFAULT_HEALTH,
    BootstrapError,
    BootstrapResult,
    HealthOptions,
    bootstrap_host,
)
from gpuc.control.config import (
    HostEntry,
    Reporter,
    Settings,
    config_file,
    forget_host,
    open_registry,
    registry_transaction,
    transport_for,
    utc_now,
)
from gpuc.control.connect import connect_host
from gpuc.control.gpuinfo import summarize
from gpuc.control.probe import probe_host
from gpuc.control.providers.base import (
    Constraints,
    CreateRefused,
    Offer,
    Pod,
    Provider,
    ProviderError,
    Unauthorized,
    offer_satisfies,
)
from gpuc.control.remote import (
    MAX_PARALLEL_HOSTS,
    Answered,
    Gone,
    RemoteError,
    Unaskable,
    ask,
    reason_of,
)
from gpuc.control.status import HostView, parse_status
from gpuc.control.transport import LocalToolMissing, SshUnusable, Transport, TransportError

CEILING_MINUTES = 15.0
"""How long one `host rent` may spend buying, waiting for and proving a
host, every offer it tries included. Per attempt, not per offer: with N
offers a per-offer ceiling was N x 15 minutes of somebody's evening."""
POLL_INTERVAL_S = 5.0
CREATE_SWEEP_POLLS = 6
SSH_MAX_INTERVAL_S = 15.0
LOG_CHECK_INTERVAL_S = 30.0
SSH_REPORT_INTERVAL_S = 60.0

SSH_MISCONFIGURED = re.compile(
    r"Bad configuration option|no such identity file|Identity file .* not accessible"
    r"|WARNING: UNPROTECTED PRIVATE KEY",
    re.IGNORECASE,
)
"""Local ssh problems that no amount of waiting -- and no other offer -- can fix.
(A ControlMaster socket that cannot bind is `transport.SshUnusable`, the same
verdict from the transport itself.)"""


class ProvisionError(RuntimeError):
    pass


class Unprovisionable(ProvisionError):
    """Nothing another offer could fix: the attempt stops at this pod."""


class Verdict(Enum):
    """What a failure while bringing up a pod means for the attempt."""

    KEEP_WAITING = "keep waiting"
    NEXT_OFFER = "next offer"
    ABORT = "abort"


RECOVERABLE = (ProvisionError, ProviderError, BootstrapError, RemoteError, TransportError)
"""Failures that are about the pod or the provider, not this program: the
attempt goes on to the next offer unless `verdict` says otherwise. Anything
else is a bug, and propagates once the pod has been terminated."""


def verdict(exc: BaseException, *, polling: bool = False) -> Verdict:
    """The one rule for what a failure costs.

    `polling` is the wait for a pod's endpoint or its sshd, where a provider
    read that failed or an ssh that was refused is the ordinary state of a
    pod still booting. The same failures at any other point are the offer's.
    A local ssh misconfiguration, or an `ssh`/`rsync` this machine does not
    have, is never the offer's: every pod would be bought, waited on and
    terminated identically, so it ends the attempt at the first one.
    """
    if isinstance(exc, (SshUnusable, LocalToolMissing, Unprovisionable, Unauthorized)):
        return Verdict.ABORT
    if isinstance(exc, TransportError) and SSH_MISCONFIGURED.search(str(exc)):
        return Verdict.ABORT
    if polling and isinstance(exc, (ProviderError, TransportError)):
        return Verdict.KEEP_WAITING
    if isinstance(exc, RECOVERABLE):
        return Verdict.NEXT_OFFER
    return Verdict.ABORT


class BootstrapFn(Protocol):
    def __call__(
        self,
        entry: HostEntry,
        settings: Settings | None = ...,
        *,
        transport: Transport | None = ...,
        report: Reporter = ...,
        health_options: HealthOptions = ...,
    ) -> BootstrapResult: ...


@dataclass
class ProvisionDeps:
    """Everything that talks to the world, so tests can run the flow offline."""

    sleep: Callable[[float], None] = time.sleep
    now: Callable[[], float] = time.monotonic
    bootstrap: BootstrapFn = bootstrap_host
    transport_factory: Callable[[HostEntry, Settings], Transport] = transport_for
    poll_interval_s: float = POLL_INTERVAL_S
    log_check_interval_s: float = LOG_CHECK_INTERVAL_S


class _Progress:
    """Timestamps every line: provisioning is slow and the timings are the diagnosis."""

    def __init__(self, report: Reporter, now: Callable[[], float]) -> None:
        self._report = report
        self._now = now
        self._start = now()

    def __call__(self, message: str) -> None:
        clock = datetime.now(UTC).strftime("%H:%M:%S")
        self._report(f"[{clock} +{self._now() - self._start:5.0f}s] {message}")


def public_key_path(settings: Settings) -> Path:
    if settings.ssh_key:
        # Appended, not `with_suffix`: a key called `my.key` has a public half
        # called `my.key.pub`, and `with_suffix` would ask for `my.pub`.
        candidate = Path(f"{settings.ssh_key_path or ''}.pub")
        if not candidate.exists():
            raise ProvisionError(
                f"ssh_key is {settings.ssh_key} in {config_file()}, but its public half "
                f"{candidate} does not exist.\nThe provider needs the public key to authorise "
                f"the pod; create it with `ssh-keygen -y -f {settings.ssh_key_path} > {candidate}`."
            )
        return candidate
    for name in ("id_ed25519.pub", "id_ecdsa.pub", "id_rsa.pub"):
        candidate = Path.home() / ".ssh" / name
        if candidate.exists():
            return candidate
    raise ProvisionError(
        "no SSH public key found in ~/.ssh (looked for id_ed25519.pub, id_ecdsa.pub, "
        "id_rsa.pub).\nCreate one with `ssh-keygen -t ed25519`, or set ssh_key in "
        "~/.config/gpu-coordinator/config.toml."
    )


DEFAULT_IDLE_MINUTES = 15.0
"""How long a rental sits with an empty queue before it ends itself, unless
`--idle-min` says otherwise."""


def pod_name(prefix: str, name_hint: str) -> str:
    hint = re.sub(r"[^a-z0-9-]+", "-", name_hint.lower()).strip("-") or "job"
    return f"{prefix}{hint}-{secrets.token_hex(3)}"


def provision(
    constraints: Constraints,
    settings: Settings,
    *,
    name_hint: str = "job",
    idle_minutes: float = DEFAULT_IDLE_MINUTES,
    image: str | None = None,
    provider: Provider,
    report: Reporter = print,
    health_options: HealthOptions = DEFAULT_HEALTH,
    trusted: bool = False,
    deps: ProvisionDeps | None = None,
) -> HostEntry:
    """Create, wait for, bootstrap and register one pod. Returns its registry
    entry. `image` None is the provider's own default."""
    deps = deps or ProvisionDeps()
    progress = _Progress(report, deps.now)

    key = public_key_path(settings)
    public_key = key.read_text()
    progress(f"ssh key {key}")

    offers = provider.offers(constraints)
    if not offers:
        searched = constraints.clouds or provider.default_clouds or provider.clouds
        cloud = ", or try --cloud any" if set(searched) != set(provider.clouds) else ""
        raise ProvisionError(
            f"no offers match {_describe(constraints)}.\n"
            f"Relax --max-price, --max-price-per-gpu, --country or a --min-* floor, add another "
            f"--gpu{cloud}; availability moves hour to hour."
        )
    deadline = deps.now() + CEILING_MINUTES * 60.0
    progress(
        f"{len(offers)} offer(s): {', '.join(o.label for o in offers[:6])}; "
        f"ceiling {CEILING_MINUTES:.0f} min for the whole attempt"
    )

    failures: list[str] = []
    billing: list[str] = []
    for offer in offers:
        if deps.now() >= deadline:
            failures.append(f"  - {offer.label}: not tried, the ceiling had passed")
            continue
        try:
            return _try_offer(
                offer,
                constraints,
                settings,
                provider=provider,
                public_key=public_key,
                name_hint=name_hint,
                idle_minutes=idle_minutes,
                image=image or provider.default_image,
                health_options=health_options,
                trusted=trusted,
                progress=progress,
                deps=deps,
                deadline=deadline,
                billing=billing,
            )
        except RECOVERABLE as exc:
            first = _first_line(exc)
            failures.append(f"  - {offer.label}: {first}")
            if verdict(exc) is Verdict.ABORT:
                raise ProvisionError(
                    f"provisioning stopped, no other offer could fix this: {first}\n"
                    + "\n".join(failures)
                    + f"\n{_cleanup(billing)}"
                ) from exc
            progress(f"offer {offer.label} failed: {first}")
    raise ProvisionError(
        "every offer failed to produce a healthy pod:\n"
        + "\n".join(failures)
        + f"\n{_cleanup(billing)} Try again later, widen --gpu, or raise --max-price."
    )


def _cleanup(billing: list[str]) -> str:
    if not billing:
        return "All pods created here were terminated."
    return (
        f"Pod(s) {', '.join(billing)} could NOT be terminated and are still billing: "
        f"`gpuc pods` shows them, and `gpuc host terminate <pod-id> --force` (or the "
        f"provider's console) ends them."
    )


def _describe(constraints: Constraints) -> str:
    parts = [f"gpu={','.join(constraints.gpu_names) or 'any'}"]
    if constraints.max_price_usd_hr is not None:
        parts.append(f"max-price=${constraints.max_price_usd_hr:.2f}/h")
    if constraints.clouds:
        parts.append(f"cloud={'+'.join(c.lower() for c in constraints.clouds)}")
    if constraints.countries:
        parts.append(f"country={','.join(constraints.countries)}")
    parts.append(f"cuda>={constraints.cuda_min}")
    return " ".join(parts)


def _try_offer(
    offer: Offer,
    constraints: Constraints,
    settings: Settings,
    *,
    provider: Provider,
    public_key: str,
    name_hint: str,
    idle_minutes: float,
    image: str,
    health_options: HealthOptions,
    trusted: bool,
    progress: _Progress,
    deps: ProvisionDeps,
    deadline: float,
    billing: list[str],
) -> HostEntry:
    """One offer, start to finish. A pod this could not terminate on the way
    out is appended to `billing`, so the caller's report can name it."""
    name = pod_name(provider.prefix, name_hint)
    progress(
        f"creating {name}: {offer.label} x{constraints.gpu_count}, disk {constraints.disk_gb}GB, "
        f"cuda>={constraints.cuda_min}, image {image}"
    )
    try:
        pod = provider.create(
            offer,
            name,
            image=image,
            constraints=constraints,
            public_key=public_key,
        )
    except CreateRefused:
        raise
    except BaseException as exc:
        try:
            settled = _sweep_failed_create(
                provider, name, progress, deps, _first_line(exc), billing
            )
        except KeyboardInterrupt:
            progress(f"WARNING: interrupted while looking for {name}; it may be billing")
            billing.append(f"{name} (id unknown)")
            raise
        if not settled and isinstance(exc, Exception):
            raise Unprovisionable(
                f"{name} may still be billing, so no other pod is bought: {_first_line(exc)}"
            ) from exc
        raise
    created_at = utc_now()
    progress(
        f"pod {pod.id} created ({pod.status}); "
        f"{max(deadline - deps.now(), 0):.0f}s of the ceiling left"
    )

    try:
        pod = _wait_for_ssh_direct(provider, pod, deadline, progress, deps)
        assert pod.ssh_direct is not None
        progress(
            f"ssh.direct {pod.ssh_direct.username}@{pod.ssh_direct.host}:{pod.ssh_direct.port} "
            f"(cuda {pod.cuda_version or '?'}, ${pod.cost_usd_hr:.3f}/h)"
        )
        address = rented.address_for(name, pod, provider.name)
        if address is None:
            raise ProvisionError(f"pod {pod.id} has no direct SSH endpoint")
        address = address.model_copy(update={"trusted": trusted})
        transport = deps.transport_factory(address, settings)
        _wait_for_ssh(transport, deadline, progress, deps)
        # The one look at the pod's cards, the same probe `gpuc host add`
        # takes; the connect below owns every card it has, now or later.
        probed = probe_host(address, settings, transport=transport)
        if not probed.gpu_info:
            raise ProvisionError(
                f"nvidia-smi on {transport.host} reported no cards "
                f"(driver {probed.driver_version or 'missing'}): "
                f"{probed.sections.get('gpus', '').strip()[-400:] or '(no output)'}"
            )
        address = address.with_cache(
            gpu_info=probed.gpu_info,
            driver_version=probed.driver_version,
            python=probed.host_python,
        )
        uuids = list(probed.gpu_info)
        progress(f"host GPUs: {summarize(uuids, probed.gpu_info)} ({', '.join(uuids)})")
        # The same connect path `gpuc host add` takes: a pod nobody has
        # configured yet gets `first_config`, with what only this create knows
        # on top -- the idle timer asked for, and the pod's own record of what
        # it was bought as (`rented.pod_record`), written to the pod so any
        # other machine reads it from there.
        entry = connect_host(
            address,
            settings,
            fields={
                "idle_minutes": idle_minutes,
                "created_at": created_at,
                "provider": rented.pod_record(address, offer, created_at),
            },
            transport=transport,
        ).entry
        with registry_transaction() as registry:
            registry.put(entry)

        result = deps.bootstrap(
            entry, settings, transport=transport, report=progress, health_options=health_options
        )
        # Somebody may have run `gpuc host remove` meanwhile; the pod is
        # healthy and its own now, so that is no reason to terminate it.
        entry = open_registry().registry.hosts.get(entry.name, entry)
        progress(
            f"host {name} ready: dispatcher pid {result.dispatcher_pid}, "
            f"idle terminate {idle_minutes:g} min"
        )
        return entry
    except BaseException as exc:
        # Everything from `create` to the last registry write owns a live pod, so
        # *every* way out of here terminates first: a Ctrl-C, a full disk, or a
        # bug none of the narrow except clauses name still costs money otherwise.
        if not _abandon(provider, name, pod.id, progress, deps, _first_line(exc)):
            billing.append(pod.id)
        raise


def _first_line(exc: BaseException) -> str:
    """One line for a failure: what ssh said last, else the first line of the
    message (`remote.reason_of`); an interrupt has no message at all."""
    if not str(exc).strip():
        return f"{type(exc).__name__} (interrupted)"
    return reason_of(exc)


def _abandon(
    provider: Provider,
    name: str,
    pod_id: str,
    progress: _Progress,
    deps: ProvisionDeps,
    reason: str,
) -> bool:
    """Terminate and forget a pod this run gave up on; False if it still bills."""
    progress(f"terminating {name} ({pod_id}): {reason}")
    try:
        provider.terminate_confirmed(pod_id, report=progress)
    except ProviderError as exc:
        # A pod that is still billing must stay visible: its registry entry, if
        # it got one, is what `gpuc status` shows a POD line for.
        progress(
            f"WARNING: {exc}\n"
            f"  {name} is still billing until you end it: `gpuc pods` shows it, and "
            f"`gpuc host terminate {pod_id} --force` ends it; its registry entry is kept "
            f"until then."
        )
        return False
    progress(f"{name} terminated and confirmed gone")
    forget_host(name, pod_id, progress)
    return True


def _sweep_failed_create(
    provider: Provider,
    name: str,
    progress: _Progress,
    deps: ProvisionDeps,
    reason: str,
    billing: list[str],
) -> bool:
    """A create that failed without the provider refusing it -- a timeout, a
    5xx, a response that did not parse, a Ctrl-C -- may have bought a pod
    anyway, and moving on to the next offer would bill for both. The name is
    unique to this attempt, so any pod listed under it is this create's. It
    is looked for a little while, since a create still in flight when the
    connection dropped can land after the error. False if a pod may still
    be billing, and buying another would double it."""
    progress(f"create of {name} failed ({reason}); checking whether a pod was made anyway")
    listed = False
    for poll in range(CREATE_SWEEP_POLLS):
        if poll:
            deps.sleep(deps.poll_interval_s)
        try:
            pods = provider.list_ours()
        except ProviderError as exc:
            progress(f"could not list pods to look for {name}: {_first_line(exc)}")
            continue
        listed = True
        found = [pod for pod in pods if pod.name == name and not provider.is_gone(pod)]
        for pod in found:
            if not _abandon(provider, name, pod.id, progress, deps, "its create failed"):
                billing.append(pod.id)
        if found:
            return not any(pod.id in billing for pod in found)
    if listed:
        progress(f"no pod named {name} appeared; the create made nothing")
        return True
    progress(f"WARNING: could not ask whether {name} was created; it may be billing")
    billing.append(f"{name} (id unknown)")
    return False


def _poll_failure(exc: Exception, what: str, progress: _Progress) -> None:
    """A failure inside a wait: carry on, or end the attempt -- never the offer."""
    if verdict(exc, polling=True) is Verdict.ABORT:
        raise Unprovisionable(f"{what} cannot succeed as configured: {_first_line(exc)}") from exc
    progress(f"{what} failed, retrying: {_first_line(exc)}")


def _ceiling(deadline: float, what: str, deps: ProvisionDeps) -> None:
    if deps.now() >= deadline:
        raise Unprovisionable(
            f"the {CEILING_MINUTES:.0f} min ceiling passed while {what}; treating the "
            f"attempt as failed"
        )


def _wait_for_ssh_direct(
    provider: Provider, pod: Pod, deadline: float, progress: _Progress, deps: ProvisionDeps
) -> Pod:
    """RUNNING arrives in seconds and means nothing; `ssh.direct` is readiness."""
    last_state = ""
    next_log_check = deps.now() + deps.log_check_interval_s
    while True:
        try:
            current = provider.get(pod.id)
        except ProviderError as exc:
            # A 5xx or a rate limit is not a placement failure: terminating a
            # healthy pod over one bad response costs the create again.
            _poll_failure(exc, f"pod {pod.id}: provider read", progress)
            _ceiling(deadline, f"waiting for the provider to answer about pod {pod.id}", deps)
            deps.sleep(deps.poll_interval_s)
            continue
        if current is None:
            raise ProvisionError(f"pod {pod.id} vanished from the provider before it was ready")
        state = f"{current.status} ssh.direct={'yes' if current.ssh_direct else 'no'}"
        if state != last_state:
            progress(f"pod {pod.id}: {state}")
            last_state = state
        if provider.is_dead(current):
            raise ProvisionError(
                f"pod {pod.id} reached {current.status} before it was ready:\n"
                f"{_log_tail(provider, pod.id)}"
            )
        if current.ssh_direct is not None:
            return current
        if deps.now() >= next_log_check:
            next_log_check = deps.now() + deps.log_check_interval_s
            text = _safe_logs(provider, pod.id)
            match = provider.broken_host.search(text)
            if match:
                raise ProvisionError(
                    f"pod {pod.id} is on a broken host (log matched {match.group(0)!r}):\n"
                    f"{_tail(text)}"
                )
        _ceiling(
            deadline,
            f"pod {pod.id} had no direct SSH endpoint (last state {state})",
            deps,
        )
        deps.sleep(deps.poll_interval_s)


def _wait_for_ssh(
    transport: Transport, deadline: float, progress: _Progress, deps: ProvisionDeps
) -> None:
    interval = 2.0
    attempts = 0
    next_report = 0.0
    while True:
        attempts += 1
        try:
            result = transport.run("true", timeout=30.0, check=False)
            if result.returncode == 0:
                progress(f"ssh answered after {attempts} attempt(s)")
                return
            raise TransportError(result)
        except TransportError as exc:
            last = str(exc).strip().splitlines()[-1] if str(exc).strip() else "no output"
            if verdict(exc, polling=True) is Verdict.ABORT:
                raise Unprovisionable(
                    f"ssh to {transport.host} cannot work as configured, so waiting would only "
                    f"burn the pod's clock: {last}"
                ) from exc
        # A silent 15-minute wait hides the reason; say it early and then rarely.
        if deps.now() >= next_report:
            next_report = deps.now() + SSH_REPORT_INTERVAL_S
            progress(f"ssh not up yet (attempt {attempts}): {last}")
        _ceiling(
            deadline,
            f"waiting for ssh to {transport.host} ({attempts} attempts; last error: {last})",
            deps,
        )
        deps.sleep(interval)
        interval = min(interval * 1.5, SSH_MAX_INTERVAL_S)


def _safe_logs(provider: Provider, pod_id: str) -> str:
    try:
        return provider.logs(pod_id)
    except ProviderError:
        return ""


def _log_tail(provider: Provider, pod_id: str) -> str:
    text = _safe_logs(provider, pod_id)
    return _tail(text) if text else "  (no pod logs available)"


def _tail(text: str) -> str:
    return "\n".join(f"  {line}" for line in text.strip().splitlines()[-15:])


@dataclass
class Match:
    """A registered rental that answered and could take a job like the one
    being rented for: the same provider, an offer that satisfies the request,
    enough owned cards, a live dispatcher, not draining."""

    view: HostView
    gpu_count: int
    idle_minutes: float
    offer: Offer

    @property
    def free(self) -> bool:
        """A job asking for `gpu_count` cards would start on it now."""
        return not self.view.queue and len(self.view.free) >= self.gpu_count

    @property
    def idles_out_in_s(self) -> float | None:
        if not self.free or self.view.running or self.view.idle_for_s is None:
            return None
        return max(self.idle_minutes * 60.0 - self.view.idle_for_s, 0.0)

    def describe(self) -> str:
        name = self.view.entry.name
        if self.free:
            left = self.idles_out_in_s
            if left is not None:
                when = f"idles out in about {left / 60.0:.0f} min"
            elif self.view.running:
                when = "running a job, with enough cards free"
            else:
                when = "its host does not say when it idles out"
            return f"{name} ({self.offer.label}): free, {when}"
        return (
            f"{name} ({self.offer.label}): busy, {len(self.view.running)} running, "
            f"{len(self.view.queue)} queued, {len(self.view.free)} of "
            f"{len(self.view.owned)} card(s) free"
        )

    def document(self) -> dict[str, Any]:
        left = self.idles_out_in_s
        return {
            "host": self.view.entry.name,
            "pod_id": self.view.entry.pod_id,
            "free": self.free,
            "running": len(self.view.running),
            "queued": len(self.view.queue),
            "free_gpus": len(self.view.free),
            "idles_out_in_s": None if left is None else round(left),
        }


def matching_rentals(
    constraints: Constraints,
    settings: Settings,
    *,
    provider: Provider,
    trusted: bool = False,
    report: Reporter = print,
) -> list[Match]:
    """Every registered rental of this provider that could take the job being
    rented for, each asked at once. Only rentals trusted as this one would be
    match: an untrusted one cannot have the keys a trusted rent is for, and a
    trusted one would be handed keys the rent did not ask to send.

    Every fact is the host's own: its pod is looked up at the provider and its
    `status` asked over ssh, and the offer it was bought on is read from the
    config that answer came with. A rental the provider no longer has is
    forgotten here, since it can only mislead what comes after.
    """
    entries = [
        entry
        for entry in open_registry().registry.hosts.values()
        if entry.rental is not None
        and entry.rental.provider == provider.name
        and entry.trusted == trusted
    ]
    if not entries:
        return []
    with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL_HOSTS, len(entries))) as pool:
        answers = list(
            pool.map(
                lambda entry: ask(entry, "status", settings, providers={provider.name: provider}),
                entries,
            )
        )
    matches: list[Match] = []
    for entry, asked in zip(entries, answers, strict=True):
        assert entry.rental is not None
        if isinstance(asked, Gone):
            report(f"forgetting {entry.name}, its {asked.reason}")
            forget_host(entry.name, entry.rental.pod_id, report)
            continue
        if isinstance(asked, Unaskable):
            report(f"could not ask rental {entry.name} whether it is free: {asked.reason}")
            continue
        if asked.pod is None and asked.pod_error:
            # A provider read that failed is no answer about the pod, and a
            # free rental hidden by one is a duplicate bought without a word.
            report(f"could not ask the provider about rental {entry.name}: {asked.pod_error}")
            continue
        match = _match(entry, asked, constraints, provider)
        if match is not None:
            matches.append(match)
    return matches


def _match(
    entry: HostEntry, asked: Answered, constraints: Constraints, provider: Provider
) -> Match | None:
    if not provider.is_running(asked.pod):
        return None
    offer = rented.offer_of(asked.session.config.provider)
    if offer is None or not offer_satisfies(offer, constraints):
        return None
    view = parse_status(entry, asked)
    if len(view.owned) < constraints.gpu_count or not view.dispatcher_alive or view.draining:
        return None
    return Match(view, constraints.gpu_count, asked.session.config.idle_minutes, offer)
