"""The `gpuc` command line. Thin: parse, call a module, render, and let `main`
emit the answer once -- as text, or as the `--json` document -- and exit with
what the answer says."""

from __future__ import annotations

import argparse
import getpass
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from gpuc.control import jsonout, teardown
from gpuc.control import pods as pods_mod
from gpuc.control import ssh as ssh_mod
from gpuc.control import status as status_mod
from gpuc.control import version as version_mod
from gpuc.control import wait as wait_mod
from gpuc.control import web as web_mod
from gpuc.control.actions import (
    INDEX_SHORT,
    PROVIDERS,
    Answer,
    CliError,
    Interrupted,
    NotFound,
    UsageError,
    cancel_jobs,
    config_document,
    every_provider,
    exit_code_for,
    failure_message,
    find_job,
    forget_gone_rentals,
    hosts_document,
    init_config,
    jobs_answer,
    locate,
    preempt_jobs,
    read_log,
    registry_answer,
    remove_host,
    set_jobs,
    shipped_note,
    since_seconds,
    status,
    version_document,
)
from gpuc.control.bootstrap import HealthOptions
from gpuc.control.clean import (
    CleanError,
    DataReport,
    PruneReport,
    clean_host,
    parse_only,
    prune_hf_cache,
    prune_uv_cache,
    remove_data,
)
from gpuc.control.clean import check_flags as check_clean_flags
from gpuc.control.config import (
    ConfigError,
    HostEntry,
    Reporter,
    Settings,
    config_file,
    hosts_file,
    load_settings,
    open_registry,
    state_dir,
    transport_for,
    update_cache,
)
from gpuc.control.exits import (
    EXIT_ERROR,
    EXIT_INTERRUPTED,
    EXIT_LOCAL_STATE,
    EXIT_NOT_FOUND,
    EXIT_OK,
    EXIT_USAGE,
)
from gpuc.control.fetch import fetch_jobs, fetch_line
from gpuc.control.gpuinfo import owned_entries, summarize
from gpuc.control.gpuinfo import rows as gpu_rows
from gpuc.control.hosts import (
    DEFAULT_QUOTE_LIMIT,
    RentalOptions,
    add_host,
    bootstrap_and_record,
    bootstrap_every_host,
    quote_rental,
    rent_host,
    set_host,
)
from gpuc.control.jsonout import note, warn
from gpuc.control.probe import probe_host
from gpuc.control.providers.base import DEFAULT_CUDA_MIN, MINIMUMS, Cloud
from gpuc.control.provision import DEFAULT_IDLE_MINUTES
from gpuc.control.remote import HostSession, RemoteError, open_session, read_config, resolve_home
from gpuc.control.skill import install_skill, read_skill
from gpuc.control.submit import SubmitResult
from gpuc.control.submitting import requeue_job, submit_job
from gpuc.control.transport import (
    NO_GIT_EXCLUDES,
    Transport,
    TransportError,
    tail_command,
)
from gpuc.host import settable as settable_mod
from gpuc.host.cleanup import DEFAULT_RETENTION_DAYS
from gpuc.host.procs import KILL_GRACE_S

__all__ = [
    "CliError",
    "NotFound",
    "UsageError",
    "build_parser",
    "main",
]

NO_HOSTS = "no hosts registered. Add one: gpuc host add local"

GPUS_HELP = (
    "nvidia-smi indices or GPU UUIDs, comma-separated "
    "(`--gpus 2,3` or `--gpus GPU-8064...,3`), or `all` for every card that is not "
    "shared, including ones added later. `gpuc host probe NAME --all-gpus` lists a "
    "registered host's cards. It is a ceiling: only the listed cards "
    "nvidia-smi reports are used, resolved to UUIDs on the host at every dispatch "
    "pass, so jobs are always pinned by UUID"
)

SHARED_GPUS_HELP = (
    "cards on this host that gpuc may borrow but does not own, spelled like "
    "--gpus and never overlapping it. Only a job with `use_shared: true` is "
    "dispatched to one, only once the owned cards are full, and only while "
    "nvidia-smi says the card holds no memory and is doing no work"
)

HEALTH_ARGS_HELP = (
    "flags for the host's health check, as one quoted string: `--download-url URL` "
    "(repeatable) replaces the sites it downloads from, `--min-mbps N` the speed it "
    "requires of each, `--min-free-gb N` the free disk, and `--download-timeout SECONDS` "
    "how long each download may take"
)


def _comma_list(raw: str | None) -> list[str]:
    """A comma- or space-separated flag value, as a list."""
    if not raw:
        return []
    return [part.strip() for part in raw.replace(" ", ",").split(",") if part.strip()]


def _gpu_list(raw: str | None, flag: str = "--gpus") -> list[str]:
    """`--gpus`: UUIDs, nvidia-smi indices, or a mix, stored exactly as given.

    Ownership of part of a shared box is an agreement in nvidia-smi numbering
    ("you have 2 and 3"), so an index has to be sayable and has to stay what
    was said -- resolving it here would freeze this morning's numbering into
    the registry. The host redoes the mapping each pass; all this has to do is
    refuse the third thing, which is always a typo.
    """
    owned = _comma_list(raw)
    bad = [item for item in owned if not item.isdigit() and not item.startswith("GPU-")]
    if bad:
        raise UsageError(
            f"{flag} wants nvidia-smi indices or GPU UUIDs, got {', '.join(repr(b) for b in bad)}."
            f"\nRun `gpuc host probe <name>` to see this host's index and UUID for each card."
        )
    return owned


def _env_dict(pairs: Sequence[str] | None) -> dict[str, str]:
    env: dict[str, str] = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise UsageError(f"--env wants KEY=VALUE, got {pair!r}")
        env[key.strip()] = value
    return env


def _config_fields(args: argparse.Namespace) -> dict[str, Any]:
    """The host-config keys these flags name, and only the ones given.

    A flag that was not typed is not an opinion: what is here is exactly what
    this command is about to change about a host's own `config.json`, which is
    what it then reports field by field.
    """
    fields: dict[str, Any] = {}
    if args.gpus is not None:
        fields["gpus"] = None if args.gpus.strip() == "all" else _gpu_list(args.gpus)
    if args.shared_gpus is not None:
        fields["shared_gpus"] = _gpu_list(args.shared_gpus, "--shared-gpus")
    if args.env is not None:
        # The whole dict, not a merge: "set it to exactly this" is the only
        # rule that can also express "set it to nothing" (`--env ''`).
        fields["env"] = _env_dict([pair for pair in args.env if pair])
    if args.s3_prefix is not None:
        fields["s3_prefix"] = args.s3_prefix or None
    if args.retention_days is not None:
        fields["retention_days"] = _days(args.retention_days, "--retention-days")
    if args.workdir_days is not None:
        fields["workdir_days"] = _days(args.workdir_days, "--workdir-days")
    if args.idle_min is not None:
        fields["idle_minutes"] = args.idle_min
    return fields


SCRATCH_DIR_HELP = (
    "keep jobs' workdirs (checkout and venv) here instead of in gpuc home "
    "(GPUC_SCRATCH_DIR): for a persistent root too slow or small for them. A restart "
    "may wipe it; each job's checkout is archived in gpuc home and unpacked again. "
    "Refuses jobs with kept outputs"
)


def _env_updates(args: argparse.Namespace) -> dict[str, str | None]:
    """`--cache-dir` and `--scratch-dir`: one variable of the host's env each,
    resolved against the host."""
    updates: dict[str, str | None] = {}
    if args.cache_dir is not None:
        updates["UV_CACHE_DIR"] = args.cache_dir or None
    if args.scratch_dir is not None:
        updates["GPUC_SCRATCH_DIR"] = args.scratch_dir or None
    return updates


def cmd_host_add(args: argparse.Namespace) -> Answer:
    # The flags are judged before the host is touched: a typo in `--gpus` is
    # the caller's mistake and should not cost a probe to find out.
    fields, env_updates = _config_fields(args), _env_updates(args)
    change = add_host(
        args.name,
        ssh=args.ssh,
        port=args.port,
        gpuc_home=args.gpuc_home,
        persistent_root=args.persistent_root,
        pod_id=args.pod,
        fields=fields,
        env_updates=env_updates,
        force=args.force,
        trusted=args.trusted,
        health=None if args.no_bootstrap else health_options(args),
        report=progress(args),
    )
    for failure in change.failures:
        print(f"error: {failure}", file=sys.stderr)
    return Answer(change.document, None, failures=change.failures)


def _days(raw: str | None, flag: str) -> float | None:
    """A horizon flag: a number of days, or '' to go back to keeping everything.

    A string, not `type=float`, because argparse cannot express "given but
    empty" for a float -- and a horizon that can be set but never unset is a
    trap. Zero is a real answer: "reclaim it as soon as it finishes" is what
    `cleanup: always` says per job.
    """
    if raw is None or raw == "":
        return None
    try:
        days = float(raw)
    except ValueError as exc:
        raise UsageError(f"{flag} wants a number of days or '', got {raw!r}") from exc
    # `float` takes "nan" and "inf". A NaN horizon compares false against every
    # age, so it would sweep everything that has finished at all, and it is not
    # even JSON either half could write.
    if not math.isfinite(days):
        raise UsageError(f"{flag} wants a number of days or '', got {raw!r}")
    if days < 0:
        raise UsageError(f"{flag} cannot be negative")
    return days


_ADDRESS_FIELDS = ("persistent_root", "gpuc_home")
"""What `gpuc host set` changes here rather than on the host: how to reach it."""

_SET_FIELDS = (
    "gpus",
    "shared_gpus",
    "persistent_root",
    "gpuc_home",
    "env",
    "cache_dir",
    "scratch_dir",
    "s3_prefix",
    "retention_days",
    "workdir_days",
    "idle_min",
)


def cmd_host_set(args: argparse.Namespace) -> Answer:
    address: dict[str, object] = {}
    for flag in _ADDRESS_FIELDS:
        value = getattr(args, flag)
        if value is not None:
            address[flag] = value or None
    fields = _config_fields(args)
    env_updates = _env_updates(args)
    if not address and not fields and not env_updates:
        raise UsageError(
            "host set changes nothing: pass at least one of "
            + ", ".join(f"--{f.replace('_', '-')}" for f in _SET_FIELDS)
        )
    change = set_host(args.name, address=address, fields=fields, env_updates=env_updates)
    for warning in change.warnings:
        warn(warning)
    return Answer(change.document, change.render())


def cmd_host_remove(args: argparse.Namespace) -> Answer:
    return remove_host(args.name)


def cmd_host_rent(args: argparse.Namespace) -> Answer:
    change = rent_host(rental_options(args), load_settings(), progress(args))
    return Answer(change.document, change.render())


def cmd_host_quote(args: argparse.Namespace) -> Answer:
    change = quote_rental(
        rental_options(args), load_settings(), limit=args.limit, report=progress(args)
    )
    return Answer(change.document, change.render())


def cmd_host_terminate(args: argparse.Namespace) -> Answer:
    """End a rental now: the provider call, then forget the host here.

    Progress goes to stderr so that `--json` keeps its single document on
    stdout, and the result line is printed whatever happened -- a terminate
    that could not be confirmed raises, and the pod is still billing, which is
    the one outcome nobody may miss.
    """
    settings = load_settings()
    result = teardown.terminate(
        args.name,
        settings,
        registry=open_registry().named(),
        providers=every_provider(settings)[0],
        force=args.force,
        report=note,
    )
    pod = result.target.pod
    if result.terminated:
        cost = f" (was ${pod.cost_usd_hr:.3f}/h)" if pod and pod.cost_usd_hr else ""
        lines = [f"terminated {result.target.label}{cost}"]
    else:
        lines = [f"nothing to terminate: {result.target.label}"]
    if result.forgotten:
        lines.append("  forgotten here; the provider lists it as ended for a while yet")
    lines += [f"  {text}" for text in result.notes]
    return Answer(result.document(), "\n".join(lines))


def cmd_host_list(args: argparse.Namespace) -> Answer:
    read = open_registry()
    registry = read.registry
    lines: list[str] = []
    if not registry.hosts and not read.unreadable:
        lines.append(NO_HOSTS)
    for entry in registry.hosts.values():
        config = entry.config
        owned = owned_entries(config.gpus, config.shared_gpus, entry.gpu_info)
        summary = summarize(owned, entry.gpu_info) if owned else "no GPUs"
        if config.gpus is None:
            summary = f"all: {summary}"
        driver = f", driver {entry.driver_version}" if entry.driver_version else ""
        # One block per host, shaped like `gpuc status`: what the host is, then
        # its cards, then the bootstrap facts. The interpreter path is in
        # `gpuc host list --json` and `gpuc host probe`, not here: it is longer
        # than everything else on the line put together.
        lines.append(
            f"host {entry.name} [{entry.kind}{'' if entry.trusted else ', untrusted'}] "
            f"{entry.ssh or 'this machine'}  "
            f"gpus {len(owned)} ({summary}{driver})"
        )
        stale = shipped_note(entry)
        if stale:
            lines.append(f"  NOTE {stale}")
        for index, name, vram, uuid in gpu_rows(owned, entry.gpu_info):
            lines.append(f"  gpu     [{index}] {name:<28} {vram:<7} {uuid}")
        for index, name, vram, uuid in gpu_rows(config.shared_gpus, entry.gpu_info):
            lines.append(f"  shared  [{index}] {name:<28} {vram:<7} {uuid}")
        # Everything above and here is the cache: what the host said the last
        # time anything on this machine asked it. The host owns all of it, so
        # it is labelled with its age rather than printed as current.
        seen = (
            f"as of {status_mod.format_age(entry.seen_at)}"
            if entry.seen_at
            else f"never read; run gpuc host probe {entry.name}"
        )
        lines.append(f"  pkg     {version_mod.short(config.pkg_commit)} on the host, {seen}")
        if entry.bootstrapped_at:
            lines.append(
                f"  boot    bootstrapped from here {status_mod.format_age(entry.bootstrapped_at)}"
            )
        if entry.root:
            lines.append(f"  root    {entry.root} (gpuc home {entry.remote_home})")
    return registry_answer(read, hosts_document(read), "\n".join(lines) or None)


def cmd_host_bootstrap(args: argparse.Namespace) -> Answer:
    settings = load_settings()
    if args.all:
        if args.name:
            raise UsageError(
                f"host bootstrap takes a host name or --all, not both (got {args.name!r})"
            )
        tally = bootstrap_every_host(settings, health_options(args), report=progress(args))
        return tally.answer(NO_HOSTS if not tally.hosts else f"\n{tally.render()}")
    if not args.name:
        raise UsageError("host bootstrap wants a host name, or --all for every registered host")
    entry = open_registry().require(args.name)
    result = bootstrap_and_record(entry, settings, health_options(args), progress(args))
    return Answer(result.document())


def cmd_clean(args: argparse.Namespace) -> Answer:
    settings = load_settings()
    # Checked before the host lookup so a wrong command line answers in the
    # same way whether or not the host exists. `clean` owns the rule; keeping a
    # second copy here is what let the two disagree about the exit code.
    only = parse_only(args.only)
    check_clean_flags(
        all_finished=args.all_finished,
        older_than_days=args.older_than,
        dry_run=args.dry_run,
        purge=args.purge,
        force=args.force,
        verify=args.verify,
        yes=args.yes,
        only=only,
    )
    entry = open_registry().require(args.host)
    report = clean_host(
        open_session(entry, settings),
        all_finished=args.all_finished,
        older_than_days=args.older_than,
        dry_run=args.dry_run,
        purge=args.purge,
        force=args.force,
        verify=args.verify,
        only=only,
    )
    return Answer(report.document(), report.render(), failures=list(report.errors))


def cmd_host_clean(args: argparse.Namespace) -> Answer:
    """Each part asked for, in order, and every one of them reported: a
    failed prune does not stop the data paths being removed."""
    if not (args.uv_cache or args.hf_cache or args.data):
        raise UsageError(
            "host clean needs --uv-cache, --hf-cache or --data PATH "
            "(job workdirs are `gpuc clean --host H`)"
        )
    settings = load_settings()
    entry = open_registry().require(args.name)
    session = open_session(entry, settings)
    document: dict[str, Any] = {"host": entry.name}
    lines: list[str] = []
    failures: list[str] = []
    parts: list[tuple[str, Callable[[], PruneReport | DataReport]]] = []
    if args.uv_cache:
        parts.append(("uv_cache", lambda: prune_uv_cache(session)))
    if args.hf_cache:
        parts.append(("hf_cache", lambda: prune_hf_cache(session)))
    if args.data:
        parts.append(("data", lambda: remove_data(session, args.data)))
    for key, run in parts:
        try:
            report = run()
        except (CleanError, RemoteError) as exc:
            document[key] = {"errors": [str(exc)]}
            failures.append(str(exc))
            continue
        document[key] = report.document()
        lines.append(report.render())
        failures += report.errors
    return Answer(document, "\n".join(lines), failures=failures)


def cmd_host_probe(args: argparse.Namespace) -> Answer:
    """Refresh what this machine knows about a host, and print it. Nothing else.

    A probe is the one command that runs before bootstrap, so it is also the
    first chance to learn what the cards are -- every card, not just the
    assigned ones, which is what makes `gpuc host set <name> --gpus 5` nameable
    later. It reads the host's config too, so the offline listings stop being
    stale, but it never writes one: a probe changes nothing about the host.
    """
    settings = load_settings()
    entry = open_registry().require(args.name)
    report = probe_host(entry, settings)
    # Written even when the host had nothing new to say: *when* it was last
    # read is half of what the offline listings report.
    update_cache(
        args.name,
        gpu_info=report.gpu_info or None,
        driver_version=report.driver_version,
        # Only until a bootstrap of our own records the interpreter uv picked:
        # a host somebody else set up is worth being able to read before then.
        python=None if entry.python else report.host_python,
        config=_probe_config(entry, settings),
    )
    return Answer(report.document(), report.render(all_gpus=args.all_gpus))


def _probe_config(entry: HostEntry, settings: Settings) -> dict[str, Any] | None:
    """The host's `config.json`, or None if it has none or could not be read."""
    try:
        transport = transport_for(entry, settings)
        return read_config(transport, resolve_home(transport, entry)).document
    except (ConfigError, RemoteError, TransportError):
        return None


MINIMUM_UNITS: dict[str, tuple[str, str]] = {
    "gpu_ram_gb": ("GB", "Vast only: at least this much memory on each GPU"),
    "tflops": ("TFLOPS", "Vast only: at least this much total compute, as Vast measures it"),
    "inet_down_mbps": ("MBPS", "Vast only: download at least this fast, in Mb/s"),
    "inet_up_mbps": ("MBPS", "Vast only: upload at least this fast, in Mb/s"),
    "disk_bw_mbps": ("MBPS", "Vast only: disk reads at least this fast, in MB/s"),
    "reliability": ("FRACTION", "Vast only: a machine reliability score of at least this (0-1)"),
}
"""`--help` for each flag of `MINIMUMS`."""

CLOUDS: dict[str, list[Cloud]] = {
    "secure": ["SECURE"],
    "community": ["COMMUNITY"],
    "any": ["SECURE", "COMMUNITY"],
}


def rental_options(args: argparse.Namespace) -> RentalOptions:
    return RentalOptions(
        provider=args.provider,
        gpu_names=[name.strip() for name in (args.gpu or "").split(",") if name.strip()],
        max_price_usd_hr=args.max_price,
        max_price_per_gpu_usd_hr=args.max_price_per_gpu,
        clouds=CLOUDS[args.cloud] if args.cloud else [],
        countries=args.country or [],
        cuda_min=args.cuda_min,
        gpu_count=args.gpu_count,
        minimums={key: getattr(args, key) for key in MINIMUMS if getattr(args, key) is not None},
        force=args.force,
        name_hint=args.name_hint,
        disk_gb=args.disk,
        image=args.image,
        health=health_options(args),
        trusted=args.trusted,
        idle_minutes=args.idle_min,
    )


def cmd_config_init(args: argparse.Namespace) -> Answer:
    document = init_config(force=args.force)
    return Answer(
        document,
        f"wrote {document['config_file']}\nEvery key is commented with its default; edit what "
        f"you need.",
    )


def cmd_config_show(args: argparse.Namespace) -> Answer:
    settings = load_settings()
    document = config_document(settings)
    path = config_file()
    lines = [
        f"config file: {path}{'' if path.exists() else ' (does not exist; using defaults)'}",
        f"state dir:   {state_dir()}",
    ]
    lines += [f"  {name} = {value!r}" for name, value in settings.model_dump().items()]
    lines += [f"  note: {text}" for text in document["notes"]]
    return Answer(document, "\n".join(lines))


def health_options(args: argparse.Namespace) -> HealthOptions:
    """`--health-args`, judged here so a bad flag is a usage error and not a
    health check that fails on the host."""
    try:
        return HealthOptions.parse(args.health_args)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc


def progress(args: argparse.Namespace) -> Reporter:
    """Where a step's progress goes: stdout, or stderr when stdout is a document."""
    return jsonout.note if getattr(args, "json", False) else print


def cmd_submit(args: argparse.Namespace) -> Answer:
    settings = load_settings()
    # None, not False, for a flag that was not passed: a spec that says
    # `use_shared: true` keeps saying it when nobody typed --use-shared.
    overrides = {"use_shared": True if args.use_shared else None}
    result = submit_job(
        args.job_file,
        settings,
        host=args.host,
        overrides=overrides,
        workdir=Path.cwd(),
        use_git=not args.no_git,
        bootstrap=not args.no_bootstrap,
        report=progress(args),
    )
    return _queued(result)


def _queued(result: SubmitResult) -> Answer:
    """The last word of `submit` and `requeue`, in whichever form was asked for."""
    return Answer(
        result.document(),
        result.render(status_mod.queue_note(result.placement), workdir=Path.cwd()),
    )


def cmd_status(args: argparse.Namespace) -> Answer:
    """Report on every host, and exit non-zero if any of them could not be read.

    Every host that answered is printed either way: a box that is down is the
    moment the others matter most. Exit 3 is the one that means *unknown* --
    the local registry could not be read, so "no jobs running" would be a
    guess, and automation must never take it for idle.

    Given job ids, it is those jobs and nothing else, whatever state they
    are in: the one-round form of `wait`, and what anything tracking a set of
    jobs it submitted polls.
    """
    settings = load_settings()
    if args.job_ids:
        if args.all or args.recent is not None or args.since:
            raise UsageError(
                "--all, --recent and --since choose which jobs a host lists; "
                "naming job ids already has"
            )
        return wait_mod.look(args.job_ids, args.host, settings)
    recent = status_mod.RECENT_FINISHED if args.recent is None else args.recent
    read = open_registry()
    since_s = since_seconds(args.since, "--since")
    # Each host as it answers, so a slow one does not hold the others' blocks.
    show = (
        None if args.json else lambda v: print(status_mod.render(v, recent=recent, since_s=since_s))
    )
    result = status(
        read,
        settings,
        host=args.host,
        all_jobs=args.all,
        recent=recent,
        since_s=since_s,
        on_view=show,
    )
    forget_gone_rentals(result.views)
    lines: list[str] = []
    if read.unreadable:
        note(
            f"cannot read {hosts_file()}, so no host status is known "
            f"(this is not `no jobs running`)"
        )
    elif not result.views:
        lines.append(NO_HOSTS)
    if result.index_error:
        note(f"{result.index_error}; {INDEX_SHORT}")
    unhosted = result.unhosted_text(args.host)
    if unhosted:
        lines.append(unhosted)
    return result.answer("\n".join(lines) or None)


def ssh_target(args: argparse.Namespace, settings: Settings) -> tuple[HostEntry, str, str | None]:
    """`(host, directory, fallback)` for a host name or a job id.

    A registered host name wins over a job id: host names are ours and job ids
    are timestamps, so they cannot collide, and looking the name up locally
    keeps `gpuc ssh <host>` from asking every host whether it knows a job.
    """
    read = open_registry()
    registry = read.named()
    entry = registry.hosts.get(args.target)
    if entry is not None:
        return entry, entry.remote_home, None
    # A shell needs a host to open, so a `--host` this machine does not have
    # is "no host named", not the gone host every read of a job treats it as.
    entry = (
        registry.require(args.host)
        if args.host
        else locate(args.target, registry, None, settings, skipped=read.skipped).require_entry()
    )
    job_dir = f"{entry.remote_home}/jobs/{args.target}"
    # Where the registry last saw the host keep workdirs. `~` is the one
    # expansion the double-quoted `cd` would not do.
    scratch = entry.config.env.get("GPUC_SCRATCH_DIR")
    if not scratch:
        return entry, f"{job_dir}/workdir", job_dir
    if scratch.startswith("~/"):
        scratch = f"$HOME/{scratch[2:]}"
    return entry, f"{scratch}/{args.target}", job_dir


def cmd_ssh(args: argparse.Namespace) -> Answer:
    """A shell on a host (or in a job's workdir), with gpuc's own ssh options."""
    command = list(args.command or [])
    # argparse.REMAINDER swallows flags that follow the target, and typing
    # `gpuc ssh myhost --print` is the obvious thing to do.
    if command and command[0] == "--print":
        args.print_only, command = True, command[1:]
    if command and command[0] == "--":
        command = command[1:]
    settings = load_settings()
    entry, directory, fallback = ssh_target(args, settings)
    transport = transport_for(entry, settings)
    if command:
        # Joined with spaces and handed to a shell, which is what `ssh host CMD`
        # has always done and what anyone typing `-- 'ls | wc -l'` expects.
        # shlex.join would quote the pipe back into a filename.
        argv = ssh_mod.command_argv(transport, directory, " ".join(command), fallback)
        if args.print_only:
            return Answer({}, ssh_mod.print_line(argv))
        return Answer({}, outcome=subprocess.call(argv))
    if args.print_only:
        return Answer(
            {}, ssh_mod.print_line(ssh_mod.interactive_argv(transport, directory, fallback))
        )
    print(f"# {entry.name}:{directory}", file=sys.stderr)
    argv = ssh_mod.interactive_argv(transport, directory, fallback)
    os.execvp(argv[0], argv)


def _jobs_answer(answer: Answer) -> Answer:
    """A job command's last word: each job's warnings and errors on stderr,
    then the document or a line per job it acted on."""
    for job in answer.document["jobs"]:
        for warning in job["warnings"]:
            warn(f"job {job['job_id']}: {warning}")
        if job["error"] is not None:
            print(f"error: {job['error']}", file=sys.stderr)
    return answer


def cmd_cancel(args: argparse.Namespace) -> Answer:
    return _jobs_answer(cancel_jobs(args.job_ids, args.host, load_settings()))


def cmd_fetch(args: argparse.Namespace) -> Answer:
    done = fetch_jobs(
        args.job_ids,
        args.host,
        load_settings(),
        wanted=args.path,
        to=Path(args.to),
        list_only=args.list,
    )
    return _jobs_answer(jobs_answer(done, fetch_line))


def cmd_preempt(args: argparse.Namespace) -> Answer:
    """Stop running jobs and put them back in their hosts' queues. The host
    refuses outright when nothing at all would go first, rather than throw
    away what the job has done to re-run the same job."""
    return _jobs_answer(preempt_jobs(args.job_ids, args.priority, args.host, load_settings()))


def cmd_set(args: argparse.Namespace) -> Answer:
    """Change queued or running jobs' settings after submitting them.

    The fields are the ones whose live copy is the job's state
    (`gpuc.host.settable`): the priority that orders the queue, the estimate
    the next person decides by, and the limit that kills the job -- the one
    most often found wrong only once the job is running and has measured
    itself, when a preempt to change it would throw hours of work away.
    """
    patch: dict[str, Any] = {}
    for settable in settable_mod.FIELDS:
        dest = settable.option.replace("-", "_")
        value = getattr(args, dest)
        if value is not None:
            patch[settable.field] = value
        if settable.clearable and getattr(args, f"clear_{dest}"):
            if value is not None:
                raise UsageError(f"give --{settable.option} or --clear-{settable.option}, not both")
            patch[settable.field] = None
    if not patch:
        raise UsageError(
            "nothing to set: give "
            + ", ".join(f"--{settable.option}" for settable in settable_mod.FIELDS)
        )

    return _jobs_answer(set_jobs(args.job_ids, patch, args.host, load_settings()))


def _follow_argv(transport: Transport, remote_path: str, lines: int) -> list[str]:
    # `-F`, not `-f`: `gpuc submit && gpuc logs -f` is the obvious pair to type,
    # and a job that has not been dispatched yet has no log.txt to open.
    return transport.argv(tail_command(remote_path, lines, follow=True))


def check_interval(args: argparse.Namespace, *, polls: bool) -> None:
    """`--interval` paces a poll, so it is a usage error where nothing polls."""
    if args.interval is None:
        return
    if not polls:
        raise UsageError(
            "--interval paces the check for whether the job has ended, which only "
            "`gpuc logs -f` and `gpuc wait` do. Drop it, or use -f."
        )
    if not args.interval > 0.0:
        raise UsageError(f"--interval must be a positive number of seconds, got {args.interval:g}")


def cmd_logs(args: argparse.Namespace) -> Answer:
    if args.follow and args.follow_forever:
        raise UsageError(
            "-f and --follow-forever are the two different things you can mean by "
            "following: -f stops when the job does, --follow-forever never stops."
        )
    if args.json and (args.follow or args.follow_forever):
        raise UsageError(
            "logs --json cannot follow: the document is printed once, and a follow is a "
            "stream. `gpuc wait <job-id> --json` is the JSON form of waiting for a job."
        )
    check_interval(args, polls=args.follow)
    settings = load_settings()
    if args.follow_forever:
        location = find_job(args.job_id, args.host, settings)
        session = location.session or open_session(location.require_entry(), settings)
        return _follow_forever(session, args.job_id, args.lines)
    if args.follow:
        return _follow_until_done(args, settings)
    host, log = read_log(args.job_id, args.host, args.lines, settings)
    # Bytes for a human; lines plus where they came from for a script.
    return log.answer(args.job_id, host)


def _follow_forever(session: HostSession, job_id: str, lines: int) -> Answer:
    """`--follow-forever`: the stream with no end, and no claim about the job."""
    remote = f"{session.job_dir(job_id)}/log.txt"
    return Answer({}, outcome=subprocess.call(_follow_argv(session.transport, remote, lines)))


def _follow_until_done(args: argparse.Namespace, settings: Settings) -> Answer:
    """`logs -f`: the log while the job runs, its outcome, and exit with it.

    The stream and the polling are two things at once because there is nothing
    in a log that says a job has ended -- the host's state file is the only
    thing that does. So `tail` runs as a child writing straight to our stdout
    while this thread asks the host, and the job's own outcome becomes the exit
    code, which is what makes `gpuc logs -f "$id"` a foreground wait on its own.

    The stream is started on the first poll the host answers, not before: a
    host in trouble is the wait's business (`Watch` retries it and reads the
    mirror once it is gone), and opening a session to it here would turn an
    ssh blip into exit 1 before the wait had its say.
    """
    watched: wait_mod.Watched | None = None
    ended = False
    tail: subprocess.Popen[bytes] | None = None
    reported_stream_end = False
    # Everything is inside, not just the polling: finding the job's host can
    # ask every registered host in turn, 60s each, which is exactly where
    # somebody who mistyped an id reaches for Ctrl-C.
    try:
        watch = wait_mod.Watch([args.job_id], args.host, settings)
        watched = watch.jobs[args.job_id]
        watch.poll()
        watch.check_known()
        if watched.host == wait_mod.NO_HOST and watched.error is not None:
            # Nowhere to read a log from.
            raise CliError(watched.error)
        if watched.settled:
            # Nothing more is coming, and `tail -f` on it would simply hang.
            # The ordinary read, so a purged job falls back to the S3 mirror.
            _, log = read_log(args.job_id, watched.host, args.lines, settings)
            sys.stdout.write(log.text)
            return wait_mod.answer([watched], watched.line())

        def each_round() -> None:
            """Start the stream once the host answers; after that, say so once
            if it died, rather than freeze the log in silence.

            An ssh whose keepalives ran out takes the tail with it. The wait
            itself is fine -- it polls over its own connection -- so this is a
            note and not an ending.
            """
            nonlocal tail, reported_stream_end
            assert watched is not None
            if tail is None:
                if watched.settled or watch.troubled(watched.host):
                    return
                if watched.status == "queued":
                    # Said before tail is started, because tail then says
                    # `cannot open ... No such file or directory` about a log
                    # the host has not opened yet, and alone that reads like a
                    # failure not a queue.
                    note(f"job {args.job_id} is queued; following the log from when it starts")
                # The watch's own session, rather than a second one: opening
                # another costs a round trip to resolve the same home.
                session = watch.session(watched.host)
                remote = f"{session.job_dir(args.job_id)}/log.txt"
                tail = subprocess.Popen(_follow_argv(session.transport, remote, args.lines))
                return
            if reported_stream_end or tail.poll() is None:
                return
            reported_stream_end = True
            note("the log stream ended before the job did; still waiting for the job")

        try:
            each_round()
            wait_mod.block(watch, interval=args.interval, each_round=each_round)
            ended = True
        finally:
            # Only a job that ended has last lines worth waiting for; an
            # interrupt wants the stream gone now.
            if tail is not None:
                _end_tail(tail, flush=ended)
        if tail is None and watched.error is None:
            # The host never answered and the job settled from the mirror:
            # its log is there too. (A job that settled with an error has
            # the wait's line to say so, and nothing to read.)
            _, log = read_log(args.job_id, watched.host, args.lines, settings)
            sys.stdout.write(log.text)
    except KeyboardInterrupt:
        # Ctrl-C reached the tail too: it shares this process group. The job
        # does not care either way -- its host owns it, not us. A second one,
        # landing in the flush above, arrives here with the job already ended,
        # and then its outcome is still the answer.
        if not ended:
            where = f"is still {watched.status} on {watched.host}" if watched else "was not reached"
            raise Interrupted(f"interrupted; job {args.job_id} {where}") from None
    assert watched is not None
    return wait_mod.answer([watched], watched.line())


def _end_tail(tail: subprocess.Popen[bytes], *, flush: bool) -> None:
    """Stop the stream and reap it, whatever happens in the grace.

    The `finally` matters: a second Ctrl-C lands in the sleep below, and a tail
    left behind keeps writing into a terminal gpuc has already left.
    """
    try:
        if flush and tail.poll() is None:
            time.sleep(wait_mod.FLUSH_GRACE_S)
    finally:
        tail.terminate()
        try:
            tail.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            tail.kill()
            tail.wait()


def cmd_wait(args: argparse.Namespace) -> Answer:
    """Block until every named job has ended, then exit with their outcome.

    No log: this is the half of `logs -f` a sweep wants, where twenty jobs'
    output interleaved would be unreadable and only the verdicts matter.
    """
    check_interval(args, polls=True)
    watch: wait_mod.Watch | None = None
    # Under --json stdout belongs to the document, so the outcomes go to stderr
    # as they happen and are in the document at the end.
    announce = progress(args)
    try:
        # `start` is inside too: with no --host and nothing in the index it asks
        # every registered host in turn, 60s each, and that is the wait a user
        # interrupts most.
        watch = wait_mod.Watch(args.job_ids, args.host, load_settings())
        waited = wait_mod.block(
            watch, interval=args.interval, on_settled=lambda watched: announce(watched.line())
        )
    except KeyboardInterrupt:
        # This command exists to be abandoned, so a Ctrl-C is an ordinary way
        # for it to end -- and naming what is still out there is the whole
        # value of saying anything at all.
        pending = [job.job_id for job in watch.pending] if watch else list(args.job_ids)
        raise Interrupted(f"interrupted; still on their hosts: {', '.join(pending)}") from None
    return wait_mod.answer(waited)


def cmd_requeue(args: argparse.Namespace) -> Answer:
    result = requeue_job(
        args.job_id,
        load_settings(),
        host=args.host,
        workdir=Path.cwd(),
        use_git=not args.no_git,
        bootstrap=not args.no_bootstrap,
        report=progress(args),
    )
    return _queued(result)


def cmd_pods(args: argparse.Namespace) -> Answer:
    settings = load_settings()
    providers, missing = every_provider(settings)
    if not providers:
        raise CliError("no provider can be asked: " + "; ".join(missing))
    view = pods_mod.gather(settings, providers, missing=missing, heartbeats=not args.no_heartbeat)
    return Answer(view.document(), pods_mod.render(view), failures=view.failures)


def cmd_version(args: argparse.Namespace) -> Answer:
    """What is installed here, and what each host was running when last read.

    The host commits come from the registry's cache -- no ssh, so this stays a
    command you can run before anything else. That also means it cannot see a
    host somebody else has bootstrapped since it was read: `gpuc status` asks
    each host what it is running.
    """
    read = open_registry()
    document = version_document(read)
    dirty = " (+uncommitted changes)" if document["dirty"] else ""
    lines = [
        f"gpuc {document['version']}",
        f"commit {version_mod.short(document['commit'])} [{document['source']}]{dirty}",
        f"python {document['python']} at {document['executable']}",
    ]
    hosts = document["hosts"]
    if not hosts:
        lines.append("hosts: none read yet")
    else:
        lines.append("hosts (as last read from here):")
        for host in hosts:
            differs = "" if host["current"] else "  DIFFERS: re-bootstrap"
            seen = f"  {status_mod.format_age(host['seen_at'])}" if host["seen_at"] else ""
            lines.append(
                f"  {host['name']:<16} pkg {version_mod.short(host['pkg_commit'])}{seen}{differs}"
            )
        if not all(host["current"] for host in hosts):
            lines.append(
                "upgrade a host with: gpuc host bootstrap <host> (or --all for every host; "
                "running jobs are not disturbed)"
            )
    return registry_answer(read, document, "\n".join(lines))


def cmd_web_set_password(args: argparse.Namespace) -> Answer:
    if args.stdin:
        password = sys.stdin.readline().rstrip("\r\n")
    else:
        password = getpass.getpass("dashboard password: ")
        if password != getpass.getpass("again: "):
            raise UsageError("the two passwords differ; nothing was written")
    path = web_mod.write_password(password)
    return Answer({}, f"wrote {path} (0600)\nserve the dashboard with: gpuc web serve")


def cmd_web_serve(args: argparse.Namespace) -> Answer:
    if args.install:
        web_mod.install_service(args.bind, args.port)
        return Answer({})
    server = web_mod.make_server(args.bind, args.port)
    note(f"gpuc dashboard on http://{args.bind}:{server.server_port}/ (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        note("stopped")
    finally:
        server.server_close()
    return Answer({})


def cmd_skill(args: argparse.Namespace) -> Answer:
    """Print the agent guide, or drop a copy into a project.

    Printing is the point: an agent can pipe `gpuc skill` into its own context
    without being told where the file lives, or which checkout it is in.
    """
    if args.install is None:
        return Answer({}, read_skill())
    return Answer({}, f"wrote {install_skill(Path(args.install), force=args.force)}")


EPILOG = f"""\
a first run:
  gpuc host add local                  register this machine and its GPUs
  gpuc submit job.yaml --host local    queue the current directory as a job
  gpuc status                          every host: cards, queue, running and recent jobs
  gpuc logs JOB_ID -f                  follow the job's log until it ends

`gpuc COMMAND --help` lists every flag. `gpuc skill` prints the guide for AI
agents. Every command that reports something takes --json.

exit codes:
  {EXIT_OK}    everything worked; for `wait` and `logs -f`, the jobs succeeded
  {EXIT_ERROR}    something failed, and the output says what
  {EXIT_USAGE}    bad usage
  {EXIT_LOCAL_STATE}    this machine's own gpuc state is unreadable, so the answer is unknown
  {EXIT_NOT_FOUND}    no such job or host
  {EXIT_INTERRUPTED}  interrupted
"""

Commands = argparse._SubParsersAction  # pyright: ignore[reportPrivateUsage]
"""What `add_subparsers` returns, which argparse has no public name for."""


def add_command(
    commands: Commands[argparse.ArgumentParser],
    name: str,
    *,
    help: str,
    description: str | None = None,
) -> argparse.ArgumentParser:
    """A subcommand whose own `--help` says what it does.

    argparse prints `help` only in the parent's list of commands, so a command
    given nothing else opens its own `--help` with a usage line and its flags.
    """
    summary = help[0].upper() + help[1:] + "."
    return commands.add_parser(
        name, help=help, description=f"{summary} {description}" if description else summary
    )


def add_command_group(
    parser: argparse.ArgumentParser, dest: str
) -> Commands[argparse.ArgumentParser]:
    return parser.add_subparsers(dest=dest, required=True, title="commands", metavar="COMMAND")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpuc",
        description="Queue GPU jobs on this machine, on machines you reach over ssh,\n"
        "and on pods rented from RunPod or Vast.ai.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = add_command_group(parser, "command")

    host = add_command_group(
        add_command(sub, "host", help="add, rent, configure and remove the hosts jobs run on"),
        "host_command",
    )

    add = add_command(
        host,
        "add",
        help="register a host and set it up: this machine, one reached over ssh, or a pod "
        "already rented",
        description="With neither --ssh nor --pod the host is this machine. Unless it "
        "already has this build of gpuc, the host is then bootstrapped: uv, a Python and "
        "gpuc are installed under your home directory there, and its driver, disk and "
        "download speed are checked. A host another of your "
        "machines already set up is adopted as it is: its config and queue are read, not "
        "replaced, so give the same --persistent-root or --gpuc-home that machine used. "
        "`gpuc host rent` rents a new pod; this command's --pod is for one that already "
        "exists.",
    )
    add.add_argument("name", help="what to call the host in every other command")
    add.add_argument("--ssh", metavar="USER@HOST", help="where to reach it; omit for this machine")
    add.add_argument("--port", type=int, default=22, help="ssh port (default 22)")
    add.add_argument(
        "--pod",
        metavar="POD_ID",
        help="adopt a pod (or Vast instance) one of your provider accounts is already "
        "renting, whichever machine created it: its address comes from the provider and its "
        "config from the pod",
    )
    add.add_argument(
        "--gpus",
        metavar="CARDS",
        help=f"the cards this host may use: {GPUS_HELP}. A host with no config of its own "
        f"owns `all` unless this narrows it ('' for none); on a host that has one this "
        f"reassigns its cards, and a list that overlaps the host's is refused",
    )
    add.add_argument("--shared-gpus", metavar="CARDS", help=SHARED_GPUS_HELP)
    add.add_argument("--gpuc-home", metavar="PATH", help="override ~/.gpuc on the host")
    add.add_argument(
        "--persistent-root",
        metavar="PATH",
        help="a directory on a volume that survives restarts; gpuc home "
        "(queue, specs, state, logs, workdirs) moves to PATH/gpuc",
    )
    add.add_argument(
        "--env",
        action="append",
        metavar="KEY=VALUE",
        help="extra environment for every job on this host; repeatable",
    )
    add.add_argument(
        "--cache-dir",
        metavar="PATH",
        help="uv cache for this host (UV_CACHE_DIR); bootstrap picks one on the workdirs' "
        "filesystem when they differ",
    )
    add.add_argument("--scratch-dir", metavar="PATH", help=SCRATCH_DIR_HELP)
    trust = add.add_mutually_exclusive_group()
    trust.add_argument(
        "--trusted",
        dest="trusted",
        action="store_const",
        const=True,
        help="send its jobs your own AWS keys, as named in their `secrets:`. Without this or "
        "--untrusted, a new host is trusted unless it is a --pod, and one already registered "
        "keeps what it was",
    )
    trust.add_argument(
        "--untrusted",
        dest="trusted",
        action="store_const",
        const=False,
        help="send its jobs AWS keys that last 36h and can only use where the job uploads, "
        "never your own (what `host rent` does unless --trusted)",
    )
    add.add_argument(
        "--s3-prefix",
        metavar="S3_URI",
        help="s3://bucket/prefix the host mirrors its jobs' logs and state to; by default, "
        "a place under `s3_bucket` when the config file sets one",
    )
    add.add_argument(
        "--retention-days",
        metavar="DAYS",
        help="auto-purge job dirs older than this, once the host has confirmed their log "
        "and state are mirrored; omit to keep everything forever",
    )
    add.add_argument(
        "--workdir-days",
        metavar="DAYS",
        help="reclaim a finished job's workdir (checkout and venv, never its log or "
        "state) once it ended this long ago; pass '' to keep workdirs until you run "
        "`gpuc clean`. A host being configured for the first time gets 1",
    )
    add.add_argument(
        "--idle-min",
        type=float,
        metavar="MINUTES",
        help="how long a rental may sit with an empty queue before it terminates itself "
        "(the host's own default is 15); ignored for hosts that are not rented",
    )
    add.add_argument(
        "--force",
        action="store_true",
        help="allow a --gpus that claims some but not all of the cards the host is already "
        "configured with",
    )
    add.add_argument(
        "--no-bootstrap",
        action="store_true",
        help="only register the host; without it, a host with no gpuc on it, or another "
        "build than this machine's, is bootstrapped next",
    )
    add.add_argument("--health-args", default="", metavar="FLAGS", help=HEALTH_ARGS_HELP)
    add_json_flag(
        add,
        "the host as `host list --json` reports it, plus what this wrote to it and, under "
        "`bootstrap`, what `host bootstrap --json` would say (null when none ran; "
        "`bootstrap_error` says why when one failed)",
    )
    add.set_defaults(func=cmd_host_add)

    rent = add_command(
        host,
        "rent",
        help="rent the cheapest pod that matches and register it as a host (costs money until "
        "it idles out); refused while a matching rental is free, unless --force",
        description="Needs RUNPOD_API_KEY or VAST_API_KEY in the environment. Prints the "
        "name the pod is registered under: `gpuc submit JOB_FILE --host NAME` queues work on "
        "it. The pod terminates itself once its queue has been empty for --idle-min minutes, "
        "so submit right away; `gpuc host terminate NAME` ends it sooner. `gpuc host quote` "
        "with the same flags shows the price first.",
    )
    add_rent_flags(rent)
    add_json_flag(
        rent, "the host as `host list --json` reports it, and the matching rentals it found"
    )
    rent.set_defaults(func=cmd_host_rent)

    quote = add_command(
        host,
        "quote",
        help="price a rental: the offers `host rent` with the same flags would try, cheapest "
        "first, and whether it would refuse",
        description="Rents nothing. Takes every flag `host rent` does, so the same command "
        "line works for both; the ones that only shape the pod are ignored.",
    )
    add_rent_flags(quote)
    quote.add_argument(
        "--limit",
        type=_at_least_one,
        default=DEFAULT_QUOTE_LIMIT,
        metavar="N",
        help=f"how many offers to list (default {DEFAULT_QUOTE_LIMIT})",
    )
    add_json_flag(
        quote,
        "the offers, how many matched, the matching rentals, and whether `host rent` would refuse",
    )
    quote.set_defaults(func=cmd_host_quote)

    host_list = add_command(
        host,
        "list",
        help="list registered hosts: kind, address, cards and gpuc build",
        description="Read from this machine's record of what each host last said, with its "
        "age; no host is contacted. `gpuc status` asks them, and says which cards are free.",
    )
    add_json_flag(host_list)
    host_list.set_defaults(func=cmd_host_list)

    probe = add_command(
        host,
        "probe",
        help="ask a host what it has: GPUs, driver, disk, uv and Python",
        description="Changes nothing on the host and works before it is bootstrapped (after "
        "`gpuc host add NAME --no-bootstrap`), so it is where the indices and UUIDs for "
        "--gpus come from, and the first thing to run when a host cannot be reached.",
    )
    probe.add_argument("name")
    probe.add_argument(
        "--all-gpus",
        action="store_true",
        help="list every GPU in the machine, not just the ones assigned to this host "
        "(text output; --json always carries them all)",
    )
    add_json_flag(probe)
    probe.set_defaults(func=cmd_host_probe)

    edit = add_command(
        host,
        "set",
        help="change a host's own config, or where its gpuc home is",
        description="Each flag given replaces that setting, and the rest are left alone. "
        "Everything but --persistent-root and --gpuc-home is written to the host itself, so "
        "every machine that drives it sees the change.",
    )
    edit.add_argument("name")
    edit.add_argument(
        "--gpus",
        metavar="CARDS",
        help=f"replace the cards this host owns ('' for none): {GPUS_HELP}",
    )
    edit.add_argument(
        "--shared-gpus",
        metavar="CARDS",
        help=f"replace the cards this host may borrow ('' for none): {SHARED_GPUS_HELP}",
    )
    edit.add_argument(
        "--persistent-root",
        metavar="PATH",
        help="where this machine looks for the host's gpuc home: PATH/gpuc on a volume that "
        "survives restarts; pass '' to go back to $HOME",
    )
    edit.add_argument(
        "--gpuc-home",
        metavar="PATH",
        help="where this machine looks for the host's gpuc home; pass '' for the default "
        "under the root or $HOME",
    )
    edit.add_argument(
        "--env",
        action="append",
        metavar="KEY=VALUE",
        help="replace this host's job environment; repeatable, '' for none",
    )
    edit.add_argument(
        "--cache-dir",
        metavar="PATH",
        help="pin UV_CACHE_DIR in the host's env; pass '' to let bootstrap decide",
    )
    edit.add_argument(
        "--scratch-dir",
        metavar="PATH",
        help=f"{SCRATCH_DIR_HELP}; pass '' to put workdirs back in each job dir. Change it "
        f"only while nothing is queued or running",
    )
    edit.add_argument(
        "--s3-prefix",
        metavar="S3_URI",
        help="s3://bucket/prefix the host mirrors its jobs' logs and state to; pass '' to "
        "stop mirroring",
    )
    edit.add_argument(
        "--retention-days",
        metavar="DAYS",
        help="auto-purge job dirs this many days after they finish, once their log and "
        "state are confirmed mirrored; pass '' to keep everything",
    )
    edit.add_argument(
        "--workdir-days",
        metavar="DAYS",
        help="reclaim a finished job's workdir (checkout and venv, never its log or state) "
        "this many days after it ended; pass '' to keep workdirs until `gpuc clean`",
    )
    edit.add_argument(
        "--idle-min",
        type=float,
        metavar="MINUTES",
        help="how long a rental may sit with an empty queue before it terminates itself; 0 "
        "ends it as soon as its queue is empty and its uploads are done",
    )
    add_json_flag(edit, "the host as `host list --json` reports it, plus what this changed")
    edit.set_defaults(func=cmd_host_set)

    bootstrap = add_command(
        host,
        "bootstrap",
        help="install or upgrade gpuc on a host, check its health, and restart its dispatcher",
        description="Safe to run again at any time, and the fix for most things that look "
        "wrong with a host: `dispatcher DOWN` in `gpuc status`, a warning that it runs "
        "another build, a host whose home directory was wiped. Running jobs are not "
        "disturbed. Installs uv, a Python and this machine's build of gpuc under your home "
        "directory there, and checks the driver, free disk and download speed.",
    )
    bootstrap.add_argument("name", nargs="?", help="the host to bootstrap; omit it with --all")
    bootstrap.add_argument(
        "--all",
        action="store_true",
        help="bootstrap every registered host instead of one, in the order `host list` shows "
        "them; a host that fails does not stop the rest, and the command exits 1 if any did",
    )
    bootstrap.add_argument("--health-args", default="", metavar="FLAGS", help=HEALTH_ARGS_HELP)
    add_json_flag(
        bootstrap,
        "what the bootstrap left on the host; with --all, one entry per registered host "
        "saying whether it was bootstrapped, failed (and why) or was never reached. "
        "Progress goes to stderr, and the exit code is the same as without it",
    )
    bootstrap.set_defaults(func=cmd_host_bootstrap)

    host_clean = add_command(
        host,
        "clean",
        help="prune the host's caches, or remove paths from its data directory",
        description="Finished jobs' workdirs are `gpuc clean --host NAME` instead.",
    )
    host_clean.add_argument("name")
    host_clean.add_argument(
        "--uv-cache", action="store_true", help="run `uv cache prune` on the host"
    )
    host_clean.add_argument(
        "--hf-cache",
        action="store_true",
        help="run `hf cache prune` on the jobs' Hugging Face cache: detached revisions and "
        "unfinished downloads only",
    )
    host_clean.add_argument(
        "--data",
        action="append",
        default=[],
        metavar="PATH",
        help="delete PATH, relative to the host's data directory ($GPUC_DATA_DIR); repeatable",
    )
    add_json_flag(host_clean, "one object per part asked for: uv_cache, hf_cache, data")
    host_clean.set_defaults(func=cmd_host_clean)

    remove = add_command(
        host,
        "remove",
        help="forget a host on this machine",
        description="Nothing on the host changes: its queue and jobs carry on, and a rental "
        "keeps billing until it idles out. `gpuc host terminate` ends a rental.",
    )
    remove.add_argument("name")
    add_json_flag(remove, "what was forgotten: the entry's name, kind and pod id")
    remove.set_defaults(func=cmd_host_remove)

    terminate = add_command(
        host,
        "terminate",
        help="end a rented pod now and forget it here (the pod stops billing)",
        description="Without --force the host is asked first, and this refuses unless it "
        "says it is idle: nothing running or queued, and no outputs still uploading. "
        "`gpuc host set NAME --idle-min 0` lets a busy pod finish and then end itself.",
    )
    terminate.add_argument(
        "name",
        help="a registered rental, or a pod id or pod name from `gpuc pods`",
    )
    terminate.add_argument(
        "--force",
        action="store_true",
        help="terminate without asking the host whether it is idle: kills whatever is "
        "running and loses anything not yet uploaded. The way to end a pod whose host no "
        "longer answers",
    )
    add_json_flag(
        terminate, "what was ended, what it was running, and whether the pod is confirmed gone"
    )
    terminate.set_defaults(func=cmd_host_terminate)

    submit = add_command(
        sub,
        "submit",
        help="queue a job on a host: a job file, plus the directory you run this from",
        description="The job's code is the current directory: every file git tracks plus "
        "untracked ones that are not ignored, uncommitted changes included. The value of "
        "each name under `secrets:` is read from this shell's environment. Prints the job "
        "id, which every other command takes, and where the job sits in the queue.",
    )
    submit.add_argument(
        "job_file", help="the job spec, YAML or JSON: `command`, `gpus`, `outputs`, ..."
    )
    submit.add_argument(
        "--host",
        required=True,
        metavar="NAME",
        help="a registered host to submit to (see `gpuc host list`, or `gpuc host rent` for a "
        "new one)",
    )
    submit.add_argument(
        "--use-shared",
        action="store_true",
        help="let this job run on the host's shared GPUs (`gpuc host set <name> "
        "--shared-gpus`) as well as the ones it owns: cards gpuc does not own and takes "
        "only while nvidia-smi says nobody else is on them. Same as `use_shared: true` "
        "in the spec",
    )
    add_no_git_flag(submit)
    add_bootstrap_flag(submit)
    add_json_flag(submit)
    submit.set_defaults(func=cmd_submit)

    status = add_command(
        sub,
        "status",
        help="every host's cards, queue, running and recent jobs; or exactly the jobs named",
        description="With job ids, those jobs and nothing else, whatever state they are in, "
        "one line each and one question per host; an id no host has is exit 4, after the "
        "rest are reported.",
    )
    status.add_argument("job_ids", nargs="*", metavar="job_id", help="report exactly these jobs")
    status.add_argument(
        "--host",
        metavar="NAME",
        help="only this host; omit for every registered host. With job ids: which host "
        "they are on, if they cannot be found",
    )
    status.add_argument(
        "--all",
        action="store_true",
        help="also list jobs that are in the S3 index and on no host that answered: what a "
        "host that lost its state was holding",
    )
    status.add_argument(
        "--recent",
        type=int,
        metavar="N",
        help=f"how many finished jobs to show per host (default {status_mod.RECENT_FINISHED})",
    )
    status.add_argument(
        "--since",
        metavar="DURATION",
        help="only finished jobs that ended within this long ago, e.g. 24h, 7d, 90m",
    )
    add_json_flag(
        status,
        "one JSON document on stdout: key on hosts[].running, and treat exit 3 "
        "(local state unreadable) as unknown, never as nothing running",
    )
    status.set_defaults(func=cmd_status)

    logs = add_command(
        sub,
        "logs",
        help="print the end of a job's log, or follow it until the job ends",
        description="Read from the job's host, or from the S3 mirror once the host is gone. "
        "With -f this is also a wait: the log streams until the host says the "
        "job has ended, the outcome is the last line, and gpuc exits 0 only if the job "
        "succeeded.",
    )
    logs.add_argument("job_id")
    logs.add_argument(
        "-f",
        "--follow",
        action="store_true",
        help="stream the log until the job ends, then print its outcome and exit with it "
        "(0 succeeded, 1 anything else)",
    )
    logs.add_argument(
        "--follow-forever",
        action="store_true",
        help="stream the log and never stop: for watching a host's own "
        "writing past the end of a run. Ctrl-C is the only way out",
    )
    logs.add_argument(
        "-n", "--lines", type=int, default=200, metavar="N", help="lines of history (default 200)"
    )
    add_interval_flag(logs)
    logs.add_argument(
        "--host", metavar="NAME", help="which host the job is on, if it cannot be found"
    )
    add_json_flag(
        logs,
        "the log as a list of lines, with the host or S3 uri it came from; "
        "not with -f, which has no end",
    )
    logs.set_defaults(func=cmd_logs)

    wait = add_command(
        sub,
        "wait",
        help="block until jobs end; exit non-zero if any of them did not succeed",
        description="Polls each job's host and prints one line per job as it ends. No log "
        "output: `gpuc logs -f <job-id>` is the one-job version that streams. "
        "`gpuc submit --json | jq -r .job_id | xargs gpuc wait` is a script.",
    )
    wait.add_argument("job_ids", nargs="+", metavar="job_id")
    add_interval_flag(wait)
    add_jobs_host_flag(wait)
    add_json_flag(wait, "each job's final state, as `status --json` reports one")
    wait.set_defaults(func=cmd_wait)

    fetch = add_command(
        sub,
        "fetch",
        help="copy jobs' outputs from their workdirs on the host to this machine",
        description="Each job's `outputs:` paths, less the files that were already in the "
        "checkout, land in ./JOB_ID/. Works while the job runs and after it ends, for as "
        "long as its workdir is still on the host.",
    )
    fetch.add_argument("job_ids", nargs="+", metavar="job_id")
    add_jobs_host_flag(fetch)
    fetch.add_argument(
        "--path",
        action="append",
        default=[],
        metavar="PATH",
        help="fetch everything under PATH, relative to the workdir, instead of the job's "
        "`outputs:`; repeatable, and `.` is the whole workdir",
    )
    fetch.add_argument(
        "--to",
        default=".",
        metavar="DIR",
        help="where to put them: each job's files go under DIR/<job_id>/ (default: here)",
    )
    fetch.add_argument(
        "--list", action="store_true", help="say what would be copied, and copy nothing"
    )
    add_json_flag(fetch)
    fetch.set_defaults(func=cmd_fetch)

    ssh = add_command(
        sub,
        "ssh",
        help="a shell on a host, or in a job's workdir; or one command there",
        description="A host name lands in that host's gpuc home. A job id lands in that "
        "job's workdir (on scratch, for a host with one), falling back to the job dir "
        "itself when the workdir has been cleaned away (the log and state are still there).",
    )
    ssh.add_argument("target", help="a registered host name, or a job id")
    ssh.add_argument("--host", help="which host a job id is on, if it is ambiguous")
    ssh.add_argument(
        "--print",
        action="store_true",
        dest="print_only",
        help="print the equivalent command line instead of running it",
    )
    ssh.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="a command line to run there (after `--`), joined with spaces and interpreted "
        "by a login bash on the host, so pipes and redirections work; gpuc exits with the "
        "remote command's own exit code. Omit for an interactive shell",
    )
    ssh.set_defaults(func=cmd_ssh)

    cancel = add_command(
        sub,
        "cancel",
        help="cancel queued or running jobs",
        description=f"A queued job never starts. A running one gets SIGTERM, then SIGKILL "
        f"{KILL_GRACE_S:g}s later, along with everything it started; if it had reached `main`, "
        f"its outputs are uploaded one last time. A cancelled job is not run again: "
        f"`gpuc preempt` is the one that stops a job and queues it again.",
    )
    cancel.add_argument("job_ids", nargs="+", metavar="job_id")
    add_jobs_host_flag(cancel)
    add_json_flag(cancel)
    cancel.set_defaults(func=cmd_cancel)

    preempt = add_command(
        sub,
        "preempt",
        help="stop a running job and queue it again, to run from the start",
        description="Frees a running job's GPUs for something more important without "
        "losing the job: its runner stops it and syncs whatever it produced, and the host "
        "queues it again under the same job id as its next attempt. It re-runs from the "
        "start, in the workdir the stopped attempt left behind -- nothing is re-synced from "
        "here -- so preempt a job that tolerates being re-run over its own leftovers. "
        "Queue the job you want to run FIRST: this is refused unless a job already waiting for "
        "GPUs would be dispatched ahead of the preempted job, since otherwise it would "
        "only stop it and start it again. Use `gpuc requeue` to re-run a finished job, or "
        "to run one on another host.",
    )
    preempt.add_argument("job_ids", nargs="+", metavar="job_id")
    preempt.add_argument(
        "--priority",
        type=int,
        metavar="N",
        help="0-99; queue it again at this priority instead of its own (lower dispatches "
        "first, so a higher number keeps it out of the way)",
    )
    add_jobs_host_flag(preempt)
    add_json_flag(preempt)
    preempt.set_defaults(func=cmd_preempt)

    set_ = add_command(
        sub,
        "set",
        help="change queued or running jobs' priority, estimate or max runtime",
        description="Each job takes every change or none. A running job picks a new estimate "
        "or limit up within a minute, without restarting; priority is for queued jobs only "
        "(`gpuc preempt --priority` re-queues a running one). Times are minutes from the "
        "runner's start. A finished job is refused, and so is a limit a running job has "
        "already outlived.",
    )
    set_.add_argument("job_ids", nargs="+", metavar="job_id")
    for settable in settable_mod.FIELDS:
        set_.add_argument(
            f"--{settable.option}",
            type=settable.kind,
            metavar="N",
            help=settable.help,
        )
        if settable.clearable:
            set_.add_argument(
                f"--clear-{settable.option}",
                action="store_true",
                help=f"remove the job's {settable.option.replace('-', ' ')}",
            )
    add_jobs_host_flag(set_)
    add_json_flag(set_)
    set_.set_defaults(func=cmd_set)

    requeue = add_command(
        sub,
        "requeue",
        help="submit a finished or lost job again, as a new job with a new id",
        description="The spec is the one mirrored to S3 when the job was submitted, so this "
        "needs `s3_bucket` set then and now. The code is NOT the old job's: it is synced "
        "again from the directory you run this in, and the secrets are read from this "
        "shell. Goes to the host the job ran on unless --host names another.",
    )
    requeue.add_argument("job_id")
    requeue.add_argument(
        "--host",
        metavar="NAME",
        help="submit to this host instead of the one the job ran on",
    )
    add_no_git_flag(requeue)
    add_bootstrap_flag(requeue)
    add_json_flag(requeue)
    requeue.set_defaults(func=cmd_requeue)

    clean = add_command(
        sub,
        "clean",
        help="free disk on a host: delete finished jobs' workdirs, or whole job dirs",
        description="Needs one of --all-finished, --older-than, --only or --purge. A workdir "
        "is the job's checkout and whatever it built there, usually a venv; outputs kept on "
        "the host stay where they are, and so do the job's log and state, unless --purge. "
        "Queued and running jobs are not touched. --dry-run lists what would go.",
    )
    clean.add_argument("--host", required=True, metavar="NAME", help="the host to reclaim disk on")
    selection = clean.add_mutually_exclusive_group()
    selection.add_argument(
        "--all-finished",
        action="store_true",
        help="every succeeded, failed or cancelled job, however recently it ended; with "
        "--purge this is an age horizon of 0 and needs --yes (or --dry-run)",
    )
    selection.add_argument(
        "--older-than", type=float, metavar="DAYS", help="only jobs that ended over DAYS ago"
    )
    selection.add_argument(
        "--only",
        metavar="ID[,ID...]",
        help="exactly these job ids, however recently they ended; with --purge the "
        "implied workdir sweep is scoped to them too, and no --yes is needed",
    )
    clean.add_argument(
        "--purge",
        action="store_true",
        help=f"remove the whole jobs/<id>/ of finished jobs whose log and state are "
        f"confirmed mirrored and whose outputs are confirmed uploaded "
        f"(default --older-than {DEFAULT_RETENTION_DAYS:g}); implies the workdir clean",
    )
    clean.add_argument(
        "--force",
        action="store_true",
        help="with --purge: delete job dirs that have no confirmed backup anyway",
    )
    clean.add_argument(
        "--verify",
        action="store_true",
        help="with --purge: list the mirrored logs in S3 yourself and purge only jobs "
        "that have one, on top of the host's own record",
    )
    clean.add_argument(
        "--yes",
        action="store_true",
        help="confirm `--purge --all-finished`, which deletes the whole job dir of every "
        "finished job with no age horizon at all",
    )
    clean.add_argument("--dry-run", action="store_true", help="list what would go, delete nothing")
    add_json_flag(clean)
    clean.set_defaults(func=cmd_clean)

    pods = add_command(
        sub,
        "pods",
        help="what is billing: every gpuc pod at every provider, with its cost, age and host name",
        description="Asks each provider whose API key is set (RUNPOD_API_KEY, VAST_API_KEY) "
        "for the pods whose names start with the configured prefix, registered on this "
        "machine or not, and each running pod that is registered here for its dispatcher's "
        "heartbeat. No heartbeat means the pod is registered on another machine, is still "
        "being set up, or has a dead dispatcher and will never end itself: "
        "`gpuc host add NAME --pod POD_ID` lets this machine ask it, and "
        "`gpuc host terminate POD_ID --force` ends one known to be dead.",
    )
    pods.add_argument(
        "--no-heartbeat",
        action="store_true",
        help="do not ssh to the pods registered here for their dispatchers' heartbeats: "
        "faster, provider data only",
    )
    add_json_flag(pods)
    pods.set_defaults(func=cmd_pods)

    config = add_command_group(
        add_command(sub, "config", help="show or create this machine's settings file"),
        "config_command",
    )
    config_init = add_command(config, "init", help="write a commented config.toml")
    config_init.add_argument("--force", action="store_true", help="overwrite an existing file")
    add_json_flag(config_init, "the path written, and whether a file was already there")
    config_init.set_defaults(func=cmd_config_init)
    config_show = add_command(config, "show", help="print the effective settings")
    add_json_flag(config_show)
    config_show.set_defaults(func=cmd_config_show)

    web = add_command_group(
        add_command(
            sub, "web", help="the web dashboard: serve it, or set the password it asks for"
        ),
        "web_command",
    )
    serve = add_command(
        web,
        "serve",
        help="serve the dashboard over HTTP until Ctrl-C",
        description="Every page and API call is behind the password `gpuc web set-password` "
        "records. The dashboard is a thin view over the same code the CLI runs: what it "
        "shows is `gpuc status --json`, `gpuc host list --json` and `gpuc config show "
        "--json`, and what it can do is `gpuc cancel`, `gpuc preempt`, `gpuc set` "
        "and `gpuc host remove`.",
    )
    serve.add_argument(
        "--bind",
        default=web_mod.DEFAULT_BIND,
        metavar="ADDRESS",
        help=f"address to listen on (default {web_mod.DEFAULT_BIND}; 0.0.0.0 for every "
        f"interface, which is only sensible behind a VPN or a TLS proxy)",
    )
    serve.add_argument(
        "--port",
        type=int,
        default=web_mod.DEFAULT_PORT,
        help=f"port to listen on (default {web_mod.DEFAULT_PORT})",
    )
    serve.add_argument(
        "--install",
        action="store_true",
        help="write (but do not enable) a systemd --user service that serves with these "
        "flags at login, then print the systemctl lines to turn it on",
    )
    serve.set_defaults(func=cmd_web_serve)
    set_password = add_command(
        web, "set-password", help="record the dashboard password (bcrypt-hashed, never stored)"
    )
    set_password.add_argument(
        "--stdin",
        action="store_true",
        help="read the password from the first line of stdin instead of prompting",
    )
    set_password.set_defaults(func=cmd_web_set_password)

    skill = add_command(
        sub,
        "skill",
        help="print the guide for AI agents, or install it into a project",
        description="The guide is markdown, and covers what an agent needs to run and watch "
        "jobs with this build of gpuc.",
    )
    skill.add_argument(
        "--install",
        nargs="?",
        const=".",
        metavar="DIR",
        help="write it to DIR/.claude/skills/gpuc/SKILL.md instead of printing (DIR defaults to .)",
    )
    skill.add_argument("--force", action="store_true", help="overwrite an existing installed copy")
    skill.set_defaults(func=cmd_skill)

    version = add_command(
        sub,
        "version",
        help="this machine's gpuc version and commit, and the commit each host was last seen on",
        description="No host is contacted: `gpuc status` asks each host and warns when its "
        "build differs.",
    )
    add_json_flag(version)
    version.set_defaults(func=cmd_version)
    return parser


JSON_HELP = (
    "one JSON document on stdout and nothing else; progress and warnings go to "
    "stderr. `error` is set (and nothing else but schema_version) when the command "
    "failed, and the exit code is the same as without --json"
)


def add_json_flag(parser: argparse.ArgumentParser, help_text: str = JSON_HELP) -> None:
    parser.add_argument("--json", action="store_true", help=help_text)


def add_jobs_host_flag(parser: argparse.ArgumentParser) -> None:
    help_text = "which host the jobs are on, if they cannot be found"
    parser.add_argument("--host", metavar="NAME", help=help_text)


def add_interval_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--interval",
        type=float,
        metavar="SECONDS",
        help=f"how often to ask the host whether the job has ended; the default backs off "
        f"from {wait_mod.FIRST_INTERVAL_S:g}s to {wait_mod.MAX_INTERVAL_S:g}s as the wait "
        f"gets longer",
    )


def add_bootstrap_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--no-bootstrap",
        action="store_true",
        help="enqueue whatever build the host is on; without it, a host on a different build "
        "gets the package re-synced and its dispatcher restarted first, and a host never "
        "bootstrapped is refused",
    )


def add_no_git_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--no-git",
        action="store_true",
        help="the workdir is not a git repository: rsync all of it except "
        f"{', '.join(NO_GIT_EXCLUDES)}",
    )


def _at_least_one(raw: str) -> int:
    """A pod with no GPU is not a host gpuc rents, whatever the spec asks for,
    and a quote of no offers answers nothing."""
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _country_codes(raw: str) -> list[str]:
    """Two letters each, so `USA` or `UK` (Vast says `GB`) is an error here
    rather than a search that silently finds nothing."""
    codes = [code.strip().upper() for code in raw.split(",") if code.strip()]
    bad = [code for code in codes if len(code) != 2 or not code.isalpha()]
    if bad:
        raise argparse.ArgumentTypeError(f"not two-letter country codes: {', '.join(bad)}")
    return codes


def add_rent_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider", required=True, choices=sorted(PROVIDERS), help="who to rent from"
    )
    parser.add_argument(
        "--gpu",
        metavar="NAMES",
        help="comma-separated GPU names as the provider lists them ('H100 SXM,RTX 4090'; "
        "case, spaces and a leading NVIDIA do not matter), cheapest match wins",
    )
    parser.add_argument(
        "--gpu-count",
        type=_at_least_one,
        default=1,
        metavar="N",
        help="GPUs on the pod (default 1)",
    )
    parser.add_argument(
        "--max-price", type=float, metavar="USD", help="USD per hour, for the whole pod"
    )
    parser.add_argument(
        "--max-price-per-gpu",
        type=float,
        metavar="USD",
        help="USD per hour for each GPU, multiplied by --gpu-count into a cap on the pod; "
        "with --max-price too, the lower cap wins",
    )
    parser.add_argument(
        "--cloud",
        choices=sorted(CLOUDS),
        help="secure is RunPod's secure cloud or a Vast datacenter host; community is anyone's "
        "machine, cheaper and less reliable (default secure)",
    )
    parser.add_argument(
        "--country",
        type=_country_codes,
        metavar="CODES",
        help="Vast only: comma-separated two-letter country codes the machine may be in (US,CA)",
    )
    for key, flag in MINIMUMS.items():
        parser.add_argument(
            flag, dest=key, type=float, metavar=MINIMUM_UNITS[key][0], help=MINIMUM_UNITS[key][1]
        )
    parser.add_argument(
        "--cuda-min",
        default=DEFAULT_CUDA_MIN,
        metavar="VERSION",
        help=f"the CUDA floor the catalog is asked for and the pod is created with "
        f"(default {DEFAULT_CUDA_MIN})",
    )
    parser.add_argument(
        "--idle-min",
        type=float,
        default=DEFAULT_IDLE_MINUTES,
        metavar="MINUTES",
        help=f"terminate the pod once its queue has been empty this long "
        f"(default {DEFAULT_IDLE_MINUTES:g})",
    )
    parser.add_argument(
        "--disk", type=int, metavar="GB", help="container disk in GB; default from config"
    )
    parser.add_argument("--image", help="pod image; default from config")
    parser.add_argument(
        "--force",
        action="store_true",
        help="rent even if a registered rental that matches is free",
    )
    parser.add_argument(
        "--name-hint",
        default="job",
        metavar="TEXT",
        help="goes into the pod's name, and so the host's (default job)",
    )
    parser.add_argument(
        "--trusted",
        action="store_true",
        help="send its jobs your own AWS keys, as named in their `secrets:`; by default a "
        "rental gets keys that last 36h and can only use where the job uploads",
    )
    parser.add_argument("--health-args", default="", metavar="FLAGS", help=HEALTH_ARGS_HELP)


def first_run_note() -> None:
    """One line, once, on stderr: defaults are fine, but say where to change them."""
    if not config_file().exists():
        print(
            f"note: no config file at {config_file()} (using defaults, no S3 mirror); "
            f"run `gpuc config init` to create one",
            file=sys.stderr,
        )


def failed(
    args: argparse.Namespace, message: str, exit_code: int, document: dict[str, Any] | None = None
) -> int:
    """One exit for every failure: the message on stderr, and under `--json` a
    document on stdout saying the same thing, so a caller parsing stdout is
    never handed half an answer or nothing at all. `document` is what a
    command interrupted midway still has to show, beside the error."""
    print(f"error: {message}", file=sys.stderr)
    if getattr(args, "json", False):
        jsonout.emit_error(message, exit_code, **(document or {}))
    return exit_code


def emit(args: argparse.Namespace, answer: Answer) -> int:
    """The one place a command's answer reaches stdout: the document under
    `--json`, the text otherwise, and the exit code the answer says."""
    if getattr(args, "json", False):
        jsonout.emit(answer.document)
    elif answer.text:
        sys.stdout.write(answer.text if answer.text.endswith("\n") else answer.text + "\n")
    return answer.exit_code


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(argv) if argv is not None else sys.argv[1:]
    try:
        args = build_parser().parse_args(raw)
    except SystemExit as exc:
        # argparse writes its own message and exits before `failed()` can be
        # reached. The reason stays on stderr, where every other note goes, but
        # stdout still gets a document: "exit 2 and nothing at all" is the one
        # answer --json promises never to give. `--help` exits 0 and is not one.
        code = exc.code if isinstance(exc.code, int) else EXIT_USAGE
        if code and "--json" in raw:
            jsonout.emit_error("the command line was rejected; the reason is on stderr", code)
        raise
    if args.command not in ("config", "skill"):
        first_run_note()
    try:
        answer = args.func(args)
    except KeyboardInterrupt:
        # Every Ctrl-C out of a blocking command lands here, so none of them can
        # return 0 by accident or leave `--json` with an empty stdout -- the two
        # ways `gpuc wait` and `gpuc logs -f` each got this wrong when they
        # handled it themselves. A command with something specific to say about
        # what was in flight raises `Interrupted` instead, which is the line
        # below.
        return failed(args, "interrupted", EXIT_INTERRUPTED)
    except Interrupted as exc:
        return failed(args, str(exc), EXIT_INTERRUPTED, exc.document)
    except Exception as exc:
        code = exit_code_for(exc)
        if code is None:
            raise
        document = exc.document if isinstance(exc, CliError) else None
        return failed(args, failure_message(exc), code, document)
    return emit(args, answer)


if __name__ == "__main__":
    raise SystemExit(main())
