"""`gpuc host add`, `host set` and `host bootstrap`: what they do, for the CLI and the dashboard.

Each returns what its `--json` form prints and whatever the text form needs;
rendering stays in the CLI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from gpuc.control import rented, version
from gpuc.control.actions import (
    Answer,
    CliError,
    Interrupted,
    UsageError,
    connection_document,
    every_provider,
    host_document,
    make_provider,
    providers_for,
)
from gpuc.control.bootstrap import (
    DEFAULT_HEALTH,
    BootstrapError,
    BootstrapResult,
    HealthOptions,
    bootstrap_host,
)
from gpuc.control.config import (
    ConfigError,
    HostEntry,
    LocalStateUnreadable,
    Reporter,
    Settings,
    forget_host,
    load_settings,
    open_registry,
    registry_transaction,
    trusted_by_default,
)
from gpuc.control.connect import Connection, connect_host, push_config
from gpuc.control.gpuinfo import owned_entries
from gpuc.control.jsonout import warn
from gpuc.control.probe import ProbeReport, probe_host
from gpuc.control.providers.base import (
    DEFAULT_CUDA_MIN,
    MINIMUMS,
    Cloud,
    Constraints,
    Offer,
    Provider,
)
from gpuc.control.provision import (
    DEFAULT_IDLE_MINUTES,
    Match,
    matching_rentals,
    provision,
    public_key_path,
)
from gpuc.control.remote import Gone, RemoteError, rental_state
from gpuc.control.teardown import find_pod
from gpuc.control.transport import TransportError


@dataclass
class HostChange:
    """What `host add` or `host set` did: the `--json` document and the text lines.

    `warnings` are the ones the text form says on stderr rather than beside the
    result; `document` carries them either way.
    """

    document: dict[str, Any]
    lines: list[str]
    warnings: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    def render(self) -> str:
        return "\n".join(self.lines)


@dataclass
class RentalOptions:
    """`gpuc host rent` and its flags: what to rent, from whom, and how."""

    provider: str
    gpu_names: list[str]
    max_price_usd_hr: float | None = None
    max_price_per_gpu_usd_hr: float | None = None
    clouds: list[Cloud] = field(default_factory=list[Cloud])
    """Empty is the provider's default tier."""
    countries: list[str] = field(default_factory=list[str])
    cuda_min: str = DEFAULT_CUDA_MIN
    gpu_count: int = 1
    minimums: dict[str, float] = field(default_factory=dict[str, float])
    """Floors on the offer, keyed as `providers.base.MINIMUMS` is."""
    force: bool = False
    name_hint: str = "job"
    idle_minutes: float = DEFAULT_IDLE_MINUTES
    disk_gb: int | None = None
    image: str | None = None
    health: HealthOptions = DEFAULT_HEALTH
    trusted: bool = False

    def constraints(self, provider: Provider, settings: Settings) -> Constraints:
        """What to search `provider` for. A flag it cannot search by is a
        usage error, not a floor quietly dropped: a rental that ignored
        `--min-inet-down` is the slow host the flag was there to avoid."""
        if not self.gpu_names:
            raise UsageError(
                "host rent needs --gpu <name>[,<name>] (for example --gpu 'A40,RTX 4090').\n"
                "Names are matched against the provider's catalog, "
                "short or full, ignoring case and spaces."
            )
        if self.clouds and not provider.clouds:
            raise UsageError(f"--cloud chooses a tier; {provider.name} has none")
        if self.countries and not provider.searches_countries:
            raise UsageError(f"{provider.name} cannot be searched by --country")
        unsupported = [MINIMUMS[key] for key in self.minimums if key not in provider.filters]
        if unsupported:
            raise UsageError(
                f"{provider.name} cannot be searched by {', '.join(unsupported)}"
                + (
                    f"; it can by {', '.join(MINIMUMS[k] for k in sorted(provider.filters))}"
                    if provider.filters
                    else ""
                )
            )
        caps = [self.max_price_usd_hr]
        if self.max_price_per_gpu_usd_hr is not None:
            caps.append(self.max_price_per_gpu_usd_hr * self.gpu_count)
        return Constraints(
            gpu_names=self.gpu_names,
            max_price_usd_hr=min((cap for cap in caps if cap is not None), default=None),
            clouds=self.clouds or list(provider.clouds[:1]),
            countries=[country.upper() for country in self.countries],
            cuda_min=self.cuda_min,
            gpu_count=self.gpu_count,
            disk_gb=self.disk_gb if self.disk_gb is not None else settings.disk_gb,
            minimums=self.minimums,
        )


def rent_host(options: RentalOptions, settings: Settings, report: Reporter = print) -> HostChange:
    """Rent a new host and register it, unless a matching rental is free.

    Renting is a host command and not a step of `submit`, so that a rented
    host is driven like any other: `submit --host`, `status`, `wait` and the
    Snakemake plugin all name it, and none of them has a second path that
    buys hardware.

    It always buys, rather than handing back a rental that matches: more
    than one of a kind is often the point, and a pod reused silently may be
    minutes from idling out. What it refuses without `--force` is buying a
    second while one that matches is free, because an agent handed a fresh
    host reads past a warning and the pod bills until it idles out. Only
    rentals are compared: an ssh or local host may be one this work is not
    meant to use.
    """
    provider, constraints, matches = _rental_search(options, settings, report)
    found = {"matching_rentals": [match.document() for match in matches]}
    free = _free_listing(matches)
    if free and not options.force:
        raise CliError(f"a rental that matches is free, so nothing was rented:\n{free}", found)
    if matches:
        report(
            "matching rentals (renting another anyway):\n"
            + "\n".join(f"  {match.describe()}" for match in matches)
        )
    entry = provision(
        constraints,
        settings,
        provider=provider,
        report=report,
        name_hint=options.name_hint,
        idle_minutes=options.idle_minutes,
        image=options.image or settings.image,
        health_options=options.health,
        trusted=options.trusted,
    )
    document = {**host_document(entry), **found}
    return HostChange(document, [f"next: gpuc submit <job.yaml> --host {entry.name}"])


DEFAULT_QUOTE_LIMIT = 5


def quote_rental(
    options: RentalOptions,
    settings: Settings,
    *,
    limit: int = DEFAULT_QUOTE_LIMIT,
    report: Reporter = print,
) -> HostChange:
    """The offers `host rent` would try first, in the order it would try
    them, and whether it would refuse; nothing is created.

    More than one offer because `rent` moves on when a pod fails its health
    check or the offer is taken first: what a person approves is the range.
    The search is the one `provision` makes, so a quote cannot disagree with
    the rent it is for.
    """
    provider, constraints, matches = _rental_search(options, settings, report)
    offers = provider.offers(constraints)
    free = _free_listing(matches)
    document = {
        "provider": provider.name,
        "gpu_count": constraints.gpu_count,
        "offers": [offer.model_dump(mode="json") for offer in offers[:limit]],
        "offers_found": len(offers),
        "matching_rentals": [match.document() for match in matches],
        "would_refuse": free is not None,
    }
    lines = [_quote_line(offer, constraints.gpu_count) for offer in offers[:limit]]
    if not offers:
        lines.append(f"no {provider.name} offers match; host rent would rent nothing")
    elif len(offers) > limit:
        lines.append(f"... and {len(offers) - limit} more (--limit)")
    if free:
        lines.append(
            f"host rent would refuse without --force, a rental that matches is free:\n{free}"
        )
    elif matches:
        lines.append(
            "matching rentals, all busy:\n"
            + "\n".join(f"  {match.describe()}" for match in matches)
        )
    return HostChange(document, lines)


def _quote_line(offer: Offer, gpu_count: int) -> str:
    facts = [f"cuda {offer.cuda_versions[-1]}" if offer.cuda_versions else "cuda ?"]
    for key, template in _QUOTED_FACTS.items():
        value = getattr(offer, key)
        if value is not None:
            facts.append(template.format(value))
    return f"{gpu_count}x {offer.label} for the pod  {', '.join(facts)}"


_QUOTED_FACTS: dict[str, str] = {
    "location": "{}",
    "gpu_ram_gb": "{:.0f}GB",
    "tflops": "{:.0f} TFLOPS",
    "inet_down_mbps": "down {:.0f}Mbps",
    "inet_up_mbps": "up {:.0f}Mbps",
    "disk_bw_mbps": "disk {:.0f}MB/s",
    "reliability": "reliability {:.3f}",
}
"""The `Offer` facts a quote shows where the provider gives them: those
`--country` and `--min-*` can hold an offer to."""


def _rental_search(
    options: RentalOptions, settings: Settings, report: Reporter
) -> tuple[Provider, Constraints, list[Match]]:
    provider = make_provider(settings, options.provider)
    constraints = options.constraints(provider, settings)
    return (
        provider,
        constraints,
        matching_rentals(
            constraints, settings, provider=provider, trusted=options.trusted, report=report
        ),
    )


def _free_listing(matches: list[Match]) -> str | None:
    """The free matches that refuse a rent, and what to do instead."""
    free = [match for match in matches if match.free]
    if not free:
        return None
    listing = "\n".join(f"  {match.describe()}" for match in free)
    return (
        f"{listing}\n"
        f"Submit to it with `gpuc submit <job.yaml> --host {free[0].view.entry.name}`, "
        f"or pass --force to rent another anyway."
    )


def _pod_address(address: HostEntry, pod_id: str, settings: Settings) -> HostEntry:
    """Where a rented pod is now, asked of the provider that is billing for it.

    Adopting a pod another machine created is the ordinary path, not a special
    one: the pod owns its config and carries its own record of what it was
    bought as (`rented`), so all this has to find is the door, and let this
    machine's key through it.
    """
    provider, pod = find_pod(pod_id, every_provider(settings)[0])
    if provider.is_gone(pod):
        raise CliError(
            f"pod {pod_id} is {pod.status} at {provider.name}, so there is nothing to add. "
            f"`gpuc pods` lists the pods it can see."
        )
    reached = rented.address_for(address.name, pod, provider.name)
    if reached is None:
        raise CliError(
            f"pod {pod_id} ({pod.name}) is {pod.status} and has no direct SSH endpoint yet, so "
            f"it cannot be asked what it is. Try again once `gpuc pods` shows it running."
        )
    provider.authorize(pod.id, lambda: public_key_path(settings).read_text())
    return address.model_copy(
        update={"ssh": reached.ssh, "port": reached.port, "rental": reached.rental}
    )


def add_host(
    name: str,
    *,
    ssh: str | None = None,
    port: int = 22,
    gpuc_home: str | None = None,
    persistent_root: str | None = None,
    pod_id: str | None = None,
    fields: dict[str, Any],
    env_updates: dict[str, str | None],
    force: bool = False,
    trusted: bool | None = None,
    health: HealthOptions | None = None,
    report: Reporter = print,
) -> HostChange:
    """Register a host by asking it what it is, then bootstrap it if it needs it.

    The registry holds the address; the host holds its config. So this probes,
    and a host that already has a `config.json` is adopted as it stands --
    which is what makes a second machine driving a box somebody else set up the
    ordinary path. Flags are explicit overrides of it, and say so.

    `trusted` None leaves a host this machine has registered as it was, and
    gives a new one its kind's default: a rental adopted with `--pod` is
    untrusted, as a rented one is. Re-adding a host is how an entry written
    by an earlier build is fixed, and must not quietly send real keys to a
    rental rented untrusted.

    `health` None skips the bootstrap. Otherwise a host whose config names no
    build, or another build than this one, is bootstrapped: a registered host
    nothing can be submitted to is a step every user had to be told about, and
    one that ran it anyway on a host already current would be waiting through a
    health check for nothing. A bootstrap that fails leaves the host
    registered, since the address is right and the fix is on the host.
    """
    settings = load_settings()
    if pod_id and ssh:
        raise UsageError(
            f"--pod {pod_id} finds the host's ssh endpoint from the provider, so it cannot be "
            f"given --ssh {ssh} as well."
        )
    address = HostEntry(
        name=name,
        ssh=ssh,
        port=port,
        gpuc_home=gpuc_home,
        persistent_root=persistent_root,
    )
    if pod_id:
        address = _pod_address(address, pod_id, settings)
    probed = probe_host(address, settings)
    address = address.with_cache(
        gpu_info=probed.gpu_info,
        driver_version=probed.driver_version,
        python=probed.host_python,
    )
    connection = connect_host(
        address,
        settings,
        fields=fields,
        env_updates=env_updates,
        force=force,
        before_write=lambda adopted: _refuse_a_taken_name(
            open_registry().registry.hosts.get(adopted.name), adopted, name
        ),
    )
    entry = connection.entry
    with registry_transaction() as registry:
        current = registry.hosts.get(entry.name)
        _refuse_a_taken_name(current, entry, name)
        if current is not None:
            # Re-registering a host this machine knows: its own bootstrap and
            # the interpreter that bootstrap chose are still true, and worth
            # more than what a probe can see.
            entry = entry.with_cache(python=current.python).model_copy(
                update={"bootstrapped_at": current.bootstrapped_at}
            )
        keep = current.trusted if current is not None else trusted_by_default(entry.rental)
        entry = entry.model_copy(update={"trusted": keep if trusted is None else trusted})
        registry.put(entry)
    warnings: list[str] = []
    if not connection.adopted and not _owned(entry):
        warnings.append(_owns_nothing_warning(entry, fields, probed))
    never_bootstrapped = not entry.config.pkg_commit
    # A config naming this build over a home that lost uv is a persistent root
    # whose `$HOME` was wiped: current on paper, and nothing can run there.
    stale = (
        never_bootstrapped
        or version.is_other_build(entry.config.pkg_commit, version.local_commit())
        or probed.sections.get("uv") == "not installed"
    )
    # A pod nobody has set up has no dispatcher, so nothing will ever idle it
    # out: it bills until bootstrap gives it one or a person ends it.
    unowned_pod = (
        f"nothing has bootstrapped this pod, so nothing on it will ever terminate it: "
        f"`gpuc host bootstrap {entry.name}` gives it a dispatcher that does, and "
        f"`gpuc host terminate {entry.name}` ends it"
    )
    if pod_id and never_bootstrapped and health is None:
        warnings.append(unowned_pod)
    lines = [_added_line(entry, connection, name)]
    lines += [f"  {warning}" for warning in warnings]
    if stale and health is None:
        lines.append(f"next: gpuc host bootstrap {entry.name}")
    # Said before the bootstrap starts, so its progress reads as the next step.
    report("\n".join(lines))
    document = connection_document(entry, connection, warnings=warnings)
    document["bootstrap"] = document["bootstrap_error"] = None
    failures: list[str] = []
    if health is not None and stale:
        registered = f"host {entry.name} is registered, but"
        retry = f"run: gpuc host bootstrap {entry.name}"
        if pod_id and never_bootstrapped:
            retry += f"\n{unowned_pod}"
        try:
            result = bootstrap_and_record(entry, settings, health, report)
            document["bootstrap"] = result.document()
        except KeyboardInterrupt:
            document["bootstrap_error"] = "interrupted"
            raise Interrupted(
                f"{registered} its bootstrap was interrupted; {retry}", document
            ) from None
        except (BootstrapError, ConfigError, RemoteError, TransportError) as exc:
            failures.append(f"{registered} bootstrapping it failed: {exc}\nFix that, then {retry}")
            document["bootstrap_error"] = str(exc)
    return HostChange(document, [], failures=failures)


def _owned(entry: HostEntry) -> list[str]:
    return owned_entries(entry.config.gpus, entry.config.shared_gpus, entry.gpu_info)


def _owns_nothing_warning(entry: HostEntry, fields: dict[str, Any], report: ProbeReport) -> str:
    """A first config that owns no card is legal and useless; say which it was."""
    if "gpus" in fields:
        why = "--gpus '' asked for none"
    elif not report.has_nvidia_smi:
        why = "it has no nvidia-smi"
    elif entry.config.shared_gpus:
        why = "every card it has is shared"
    else:
        why = "nvidia-smi found no cards on it"
    return (
        f"it owns no GPUs ({why}), so only jobs asking for none can run on it: "
        f"`gpuc host set {entry.name} --gpus <list>` assigns some"
    )


def _refuse_a_taken_name(current: HostEntry | None, entry: HostEntry, asked_for: str) -> None:
    """Never let an adopted name replace a different host registered under it.

    A host's `config.json` says what it calls itself, and taking that name is
    what keeps two machines agreeing about one box. But a box somebody set up
    as `local` on their own machine is called `local` here too, and registering
    it would otherwise overwrite *this* machine's `local` -- silently, since
    the address is the only thing that differs.

    Judged before the host is written to as well as before the registry is, so
    a refusal does not leave the flags applied to somebody's host.
    """
    if entry.name == asked_for or current is None:
        return
    if (current.ssh, current.port, current.remote_home) == (
        entry.ssh,
        entry.port,
        entry.remote_home,
    ):
        return
    raise CliError(
        f"host {asked_for} calls itself {entry.name!r}, and a different host is already "
        f"registered here under that name ({current.ssh or 'this machine'}).\n"
        f"Registering it would replace that one. If they are the same box, remove the entry "
        f"here first (`gpuc host remove {entry.name}`); if they are not, give one of them a "
        f"name of its own by editing `host` in its ~/.gpuc/config.json."
    )


def _added_line(entry: HostEntry, connection: Connection, asked_for: str) -> str:
    lines = [
        f"added host {entry.name} [{entry.kind}] "
        f"{entry.ssh or 'this machine'} with {len(_owned(entry))} GPU(s)"
    ]
    if connection.adopted:
        lines.append(f"adopted the config on the host ({connection.home}/config.json)")
        if entry.name != asked_for:
            lines.append(
                f"the host calls itself {entry.name!r}, not {asked_for!r}, so that is the name "
                f"it is registered under here"
            )
        # What the flags changed about somebody's host. On a host that had no
        # config every field "changed", and the line above already said so.
        lines += [f"  host <- {change}" for change in connection.changes]
    else:
        lines.append(f"wrote its first config to {connection.home}/config.json")
    home = _home_line(entry)
    if home:
        lines.append(home)
    return "\n".join(lines)


def _home_line(entry: HostEntry) -> str:
    if entry.root is None:
        return ""
    return (
        f"persistent root {entry.root}, so gpuc home (queue, specs, state, logs, "
        f"workdirs) is {entry.remote_home}"
    )


def set_host(
    name: str,
    *,
    address: dict[str, object],
    fields: dict[str, Any],
    env_updates: dict[str, str | None],
) -> HostChange:
    """Change one host: its address here, its config on the host itself.

    The config half writes through to the host's `config.json`, because that is
    the only copy of it. It therefore needs the host to answer -- there is
    nothing to set offline -- and what it changed is reported field by field.
    """
    entry = open_registry().require(name)
    lines = [f"host {entry.name}:"]
    # The config first, and through the address the host still has: a
    # `--persistent-root` in the same command moves gpuc home, and writing the
    # config to where the host is not would leave the real one behind.
    config: dict[str, Any] | None = None
    if fields or env_updates:
        connection = push_config(entry, load_settings(), fields=fields, env_updates=env_updates)
        entry, config = connection.entry, connection.entry.cache.config
        lines += [f"  host <- {change}" for change in connection.changes] or [
            "  host already holds that config; nothing changed"
        ]
    else:
        # The address alone changed, so the host was not asked: the document
        # still says which config it holds, from the cache, dated as such.
        connection = Connection(entry=entry, home=entry.remote_home, adopted=True)
    entry = entry.model_copy(update=address)
    lines += [f"  here <- {key}={value!r}" for key, value in sorted(address.items())]
    warnings: list[str] = []
    with registry_transaction() as registry:
        current = registry.hosts.get(entry.name)
        if current is None:
            warnings.append(f"host {entry.name} was removed while this ran; nothing was registered")
        else:
            updated = current.model_copy(update=address)
            registry.put(updated if config is None else updated.with_config(config))
    home = _home_line(entry)
    if home:
        lines.append(home)
        lines.append(f"the host moves there on: gpuc host bootstrap {entry.name}")
    document = connection_document(entry, connection, warnings=warnings)
    return HostChange({**document, "address": address}, lines, warnings)


def bootstrap_and_record(
    entry: HostEntry, settings: Settings, health: HealthOptions, report: Reporter = print
) -> BootstrapResult:
    """Bootstrap one host, persist what it told us about itself, and say so."""
    result = bootstrap_host(entry, settings, health_options=health, report=report)
    report(result.render())
    return result


@dataclass
class BootstrapTally:
    """The last word of a `--all` run: what worked, what did not, what was never read.

    Counted rather than claimed, because the run this ends can be long enough
    that nobody reads the middle of it: a host this build could not parse out
    of the registry was never bootstrapped either, and saying "all of them"
    over the top of that warning is how one gets missed for a month. One
    entry per registered host, in the order they were taken, so the `--json`
    form is the tally as data rather than as a sentence.
    """

    hosts: list[HostEntry]
    unreadable: list[str]
    """Registry entries this build could not read, by name: never attempted."""
    errors: list[str]
    outcomes: list[dict[str, Any]] = field(default_factory=list)
    interrupted: bool = False

    def record(
        self,
        entry: HostEntry,
        outcome: str,
        result: BootstrapResult | None = None,
        *,
        error: str | None = None,
    ) -> None:
        detail = result.document() if result else BootstrapResult.no_document()
        detail.pop("host", None)
        self.outcomes.append(
            {
                "name": entry.name,
                "outcome": outcome,
                "error": error,
                "ephemeral": entry.rental is not None,
                **detail,
            }
        )

    @property
    def done(self) -> list[str]:
        return [o["name"] for o in self.outcomes if o["outcome"] == "bootstrapped"]

    @property
    def failed(self) -> list[dict[str, Any]]:
        return [o for o in self.outcomes if o["outcome"] == "failed"]

    @property
    def gone(self) -> list[str]:
        """Rentals the provider says no longer exist, forgotten as they were found."""
        return [o["name"] for o in self.outcomes if o["outcome"] == "gone"]

    def render(self) -> str:
        lines = [f"{len(self.done)}/{len(self.hosts)} host(s) bootstrapped"]
        if self.gone:
            lines.append(f"forgotten, their pods are gone: {', '.join(self.gone)}")
        if self.failed:
            lines.append(f"failed: {', '.join(o['name'] for o in self.failed)}")
            if any(o["ephemeral"] for o in self.failed):
                # Not one of the forgotten: the provider still has this pod, so
                # somebody has to decide whether to fix it or drop it.
                lines.append(
                    "a rental the provider still has is forgotten by `gpuc host remove <name>`"
                )
        if self.unreadable:
            lines.append(
                f"{len(self.unreadable)} host(s) in the registry could not be read (warnings above)"
            )
        return "\n".join(lines)

    def document(self) -> dict[str, Any]:
        """`gpuc host bootstrap --all --json`: every registered host and what became of it."""
        attempted = {o["name"] for o in self.outcomes}
        for entry in self.hosts:
            if entry.name not in attempted:
                self.record(entry, "not_attempted")
        return {
            "hosts": self.outcomes,
            "total": len(self.hosts),
            "bootstrapped": self.done,
            "failed": [o["name"] for o in self.failed],
            "gone": self.gone,
            "unreadable": list(self.unreadable),
            "interrupted": self.interrupted,
            "errors": list(self.errors),
        }

    def answer(self, text: str | None) -> Answer:
        """Exit 1 if any host failed, or was never attempted because this build
        could not read its entry: nobody may read a wall of output as "all
        upgraded" over the top of one that did not get done, whichever way."""
        failures = [o["error"] or o["name"] for o in self.failed]
        failures += [f"registry entry {name} could not be read" for name in self.unreadable]
        return Answer(self.document(), text, failures=failures)


def bootstrap_every_host(
    settings: Settings, health: HealthOptions, *, report: Reporter
) -> BootstrapTally:
    """`gpuc host bootstrap --all`: the upgrade loop, one command.

    A host that fails does not stop the others -- the hosts that are still
    there are the reason the flag exists. Each failure is named again in the
    tally, so nobody reads a wall of output as "all upgraded". A rental the
    provider no longer has is not one of those failures: it ended itself, so
    the entry is forgotten and the run carries on.

    A Ctrl-C ends the run with the tally so far: health alone allows five
    minutes a host, so this is a command somebody does give up on, and what
    it got through is still true.
    """
    read = open_registry()
    if read.unreadable:
        raise LocalStateUnreadable("\n".join(read.errors))
    hosts = list(read.registry.hosts.values())
    tally = BootstrapTally(hosts, sorted(read.skipped), list(read.errors))
    if not hosts:
        return tally
    # Built once, and only when a rental is registered: a host that fails to
    # answer may simply have ended, and only the provider knows which.
    providers = providers_for(hosts, settings, report)
    for index, entry in enumerate(hosts, start=1):
        if index > 1:
            report("")
        report(f"== {entry.name} ({index}/{len(hosts)}) ==")
        try:
            tally.record(
                entry, "bootstrapped", bootstrap_and_record(entry, settings, health, report)
            )
        except KeyboardInterrupt:
            tally.record(entry, "interrupted")
            tally.interrupted = True
            raise Interrupted(
                f"interrupted during {entry.name}\n{tally.render()}", tally.document()
            ) from None
        except LocalStateUnreadable:
            # The registry stopped being readable mid-run, so the next host's
            # write would be a guess: say how far this got, and exit 3. Under
            # --json the error document is the one stdout gets.
            report(f"\n{tally.render()}")
            raise
        except (BootstrapError, ConfigError, RemoteError, TransportError) as exc:
            state = rental_state(entry, providers, settings)
            if isinstance(state, Gone):
                report(f"{state.reason}; forgetting this host")
                tally.record(entry, "gone")
                forget_host(entry.name, entry.pod_id, report)
                continue
            warn(f"host {entry.name}: {exc}")
            tally.record(entry, "failed", error=str(exc))
    return tally
