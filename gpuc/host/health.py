"""Host preflight: driver, the GPUs this host owns, free disk, downloads from
where jobs fetch.

Prints JSON. Every check has a timeout, because the failure shape we care
about (a host whose network or driver is dead) hangs rather than errors.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gpuc.host import USER_AGENT, cleanup, gpus, jobs, paths
from gpuc.host.gpus import SmiRunner

DEFAULT_DOWNLOAD_URLS = (
    # The uv release tarball: ~19 MB, served by GitHub without per-IP rate
    # limits, and a URL that survives releases. speed.cloudflare.com returned
    # 429 after a day of bootstraps from one machine.
    "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz",
    # PyPI's file CDN, where `uv sync` downloads wheels. An old numpy wheel
    # (~18 MB): PyPI keeps yanked files, so this URL lasts as long as PyPI.
    "https://files.pythonhosted.org/packages/3a/d0/"
    "edc009c27b406c4f9cbc79274d6e46d634d139075492ad055e3d68445925/"
    "numpy-1.26.4-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    # Hugging Face, which redirects to its own CDN for the bytes.
    "https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors",
)
"""Where jobs fetch from. Each must deliver bytes at the floor rate: a Vast
pod whose provider-measured bandwidth was fine resolved every name but timed
out connecting to all of them, and its first job failed in `uv sync` (#167)."""
DEFAULT_DOWNLOAD_BYTES = 20 * 1024 * 1024
DEFAULT_MIN_MBPS = 1.0
DEFAULT_MIN_FREE_GB = 5.0
DEFAULT_DOWNLOAD_TIMEOUT_S = 30.0
"""Per URL, from connect to last byte. urllib's own timeout is per socket
operation and per resolved address, and a host that drops packets to a name
with a dozen addresses would spend minutes connecting; three of these must
fit well inside bootstrap's one timeout for the whole health run, so a slow
URL is judged by what it delivered by the deadline."""

Downloader = Callable[[str, int, float], int]
"""(url, max_bytes, timeout) -> bytes actually read. Injectable for tests."""


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    value: float | str | None = None
    warn: bool = False
    path: str | None = None
    """For a check about a directory jobs share: which one. `value` is then
    its size in bytes."""


def check_driver(smi: SmiRunner = gpus.run_nvidia_smi) -> Check:
    try:
        version = gpus.driver_version(smi)
    except gpus.GpuError as exc:
        return Check("driver", False, str(exc))
    return Check("driver", True, f"nvidia driver {version}", version)


def check_gpu_uuids(
    owned: Sequence[str] | None,
    smi: SmiRunner = gpus.run_nvidia_smi,
    *,
    shared: Sequence[str] = (),
) -> Check:
    """No card is named twice, and every entry in `config.gpus` and
    `config.shared_gpus` -- index or UUID -- names a card that is here.

    A card named twice fails: as an index and its own UUID it is a promise of
    two cards, and in both lists it would be handed out as ours *and* have its
    usage second-guessed as somebody else's. An entry that does not resolve
    only warns. The lists are a ceiling, and a card that has died is not a
    reason to refuse the ones still working; but a typo or a renumbered shared
    box would otherwise quietly leave the host with fewer cards than anyone
    thinks. `gpus.resolve` is the rule, the same one the dispatcher hands
    cards out by.
    """
    if owned is not None and not owned and not shared:
        return Check("gpu_uuids", True, "no GPUs owned by this host", 0)
    try:
        table = gpus.list_gpus(smi)
    except gpus.GpuError as exc:
        return Check("gpu_uuids", False, str(exc))
    cards = gpus.resolve(owned, table, shared)
    absent: list[str] = []
    if cards.missing:
        absent.append(f"config.gpus entries not present on this host: {', '.join(cards.missing)}")
    if cards.shared_missing:
        absent.append(
            f"config.shared_gpus entries not present on this host: "
            f"{', '.join(cards.shared_missing)}"
        )
    if cards.duplicates:
        return Check(
            "gpu_uuids",
            False,
            f"entries naming a card already named: {', '.join(cards.duplicates)}. An index "
            f"and its own UUID are one card, and a card is either ours to hand out or "
            f"somebody else's to borrow, not both; nvidia-smi reports: "
            f"{gpus.describe_table(table)}",
        )
    detail = f"{len(cards.owned)} owned GPU(s) present"
    if cards.shared:
        detail += f", {len(cards.shared)} shared"
    if absent:
        detail += f"; {'; '.join(absent)}; nvidia-smi reports: {gpus.describe_table(table)}"
    return Check("gpu_uuids", True, detail, len(cards.owned), warn=bool(absent))


def check_disk(
    min_free_gb: float = DEFAULT_MIN_FREE_GB, root: Path | None = None, name: str = "disk"
) -> Check:
    """Free space where the queue lives, or under `root`: the scratch that
    holds workdirs needs the room for checkouts, venvs and outputs too."""
    root = root or paths.home()
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        free_gb = shutil.disk_usage(root).free / 1e9
    except OSError as exc:
        return Check(name, False, f"cannot use {root}: {exc}", None)
    ok = free_gb >= min_free_gb
    detail = f"{free_gb:.1f} GB free on the {root} volume (floor {min_free_gb:.1f} GB)"
    if not ok:
        detail += (
            "; jobs sync outputs through this volume, so free space here or raise "
            "--min-free-gb if you know the job is small"
        )
    return Check(name, ok, detail, round(free_gb, 1))


def uv_cache_dir(config: jobs.HostConfig | None = None) -> Path:
    """Where uv will cache wheels for this host's jobs.

    The host config's `env` first, because that is what the dispatcher exports
    to every job; then this process's own environment; then uv's own default
    (`$XDG_CACHE_HOME/uv`, else `~/.cache/uv`). The one place this question
    is answered: the health check reports it, and bootstrap asks the host's
    own code for it (`uv_cache_placement`) before deciding `UV_CACHE_DIR`.
    """
    configured = (config.env.get("UV_CACHE_DIR") if config else None) or os.environ.get(
        "UV_CACHE_DIR"
    )
    if configured:
        return Path(configured).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "uv"


def _nearest_existing(path: Path) -> Path:
    for candidate in [path, *path.parents]:
        if candidate.exists():
            return candidate
    return Path("/")


def same_filesystem(left: Path, right: Path) -> bool | None:
    """Do these two paths live on one filesystem? None when it cannot be read.

    Compared at the nearest existing ancestor, because the interesting case is
    a cache directory that has not been created yet.
    """
    try:
        return _nearest_existing(left).stat().st_dev == _nearest_existing(right).stat().st_dev
    except OSError:
        return None


def uv_cache_placement(config: jobs.HostConfig | None = None) -> dict[str, Any]:
    """The uv cache's location, size, and whether it shares the filesystem
    jobs' venvs are built on (None when that could not be read). What
    `check_uv_cache` reports and what bootstrap decides `UV_CACHE_DIR` on, so
    both agree.

    That is gpuc home, or scratch on a host with one. The keys still say
    `gpuc_home`, because a client from before scratch reads them."""
    cache = uv_cache_dir(config)
    home = paths.workdirs_root(job_environ(config))
    return {
        "dir": str(cache),
        "gpuc_home": str(home),
        "shares_gpuc_home_fs": same_filesystem(cache, home),
        "size_bytes": cleanup.dir_size(cache) if cache.is_dir() else 0,
    }


def check_uv_cache(config: jobs.HostConfig | None = None) -> Check:
    """Report the uv cache's size and whether uv can link out of it into a venv.

    Always a warning, never a failure: uv falls back to copying when the cache
    and the venv are on different filesystems, so this costs a full ~6.5 GB
    torch venv per job in disk and minutes in wall clock, but nothing breaks.
    """
    placement = uv_cache_placement(config)
    cache = Path(placement["dir"])
    home = Path(placement["gpuc_home"])
    shared = placement["shares_gpuc_home_fs"]
    size = placement["size_bytes"]
    where = f"{cache} holds {cleanup.human_bytes(size)}" if cache.is_dir() else f"{cache} is empty"
    if shared is True:
        detail = f"{where}, on the same filesystem as {home}"
        return Check("uv_cache", True, detail, size, path=str(cache))
    if shared is None:
        detail = f"{where}; could not compare filesystems"
        return Check("uv_cache", True, detail, size, warn=True, path=str(cache))
    return Check(
        "uv_cache",
        True,
        f"{where}, on a DIFFERENT filesystem from the workdirs under {home}, so uv "
        f"cannot hardlink or reflink into a job's venv and copies every wheel instead. "
        f"Set a cache on that volume: "
        f"gpuc host set {config.host if config else '<host>'} "
        f"--cache-dir {home.parent}/.cache/uv && gpuc host bootstrap ...",
        size,
        warn=True,
        path=str(cache),
    )


def job_environ(config: jobs.HostConfig | None = None) -> dict[str, str]:
    """This process's environment under the host config's `env`: what a job
    would see, for the keys that decide where its caches and data go."""
    return {**os.environ, **(config.env if config else {})}


def hf_hub_cache_dir(config: jobs.HostConfig | None = None) -> Path:
    """Where `huggingface_hub` keeps a job's downloads, by its own precedence:
    `HF_HUB_CACHE`, then `HF_HOME/hub`, then the XDG cache."""
    environ = job_environ(config)
    if environ.get("HF_HUB_CACHE"):
        return Path(environ["HF_HUB_CACHE"]).expanduser()
    if environ.get("HF_HOME"):
        return Path(environ["HF_HOME"]).expanduser() / "hub"
    xdg = environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "huggingface" / "hub"


SIZE_BUDGET_S = 20.0
"""How long the health check spends measuring each shared directory. A data
directory can hold millions of files on a network volume, and bootstrap's
whole health run has one timeout: a size is worth a line, not a failed
bootstrap."""


def check_size(name: str, path: Path, budget_s: float = SIZE_BUDGET_S) -> Check:
    """Where a directory jobs share is, and how much it holds. Never a warning:
    a big cache is what a cache is for, and this is here so a full disk has
    somewhere to look."""
    if not path.is_dir():
        return Check(name, True, f"{path} is empty", 0, path=str(path))
    size = cleanup.dir_size_within(path, budget_s)
    if size is None:
        detail = f"{path}: too large to measure within {budget_s:g}s"
        return Check(name, True, detail, None, path=str(path))
    return Check(name, True, f"{path} holds {cleanup.human_bytes(size)}", size, path=str(path))


def http_download(url: str, max_bytes: int, timeout: float) -> int:
    """Bytes read by `timeout` seconds after the call. Runs the GET on a daemon
    thread so connecting and every read share one deadline. A thread still
    connecting at the deadline is abandoned and dies with the process."""
    deadline = time.monotonic() + timeout
    read = 0
    error: list[BaseException] = []

    def fetch() -> None:
        nonlocal read
        request = urllib.request.Request(
            url,
            headers={"Range": f"bytes=0-{max_bytes - 1}", "User-Agent": USER_AGENT},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                while read < max_bytes and time.monotonic() < deadline:
                    chunk = response.read1(1 << 16)
                    if not chunk:
                        break
                    read += len(chunk)
        except BaseException as exc:
            error.append(exc)

    worker = threading.Thread(target=fetch, daemon=True)
    worker.start()
    worker.join(max(deadline - time.monotonic(), 0))
    if error:
        raise error[0]
    if worker.is_alive() and read == 0:
        raise TimeoutError(f"no bytes within {timeout:g}s")
    return read


def download_check_name(url: str) -> str:
    return f"download:{urllib.parse.urlsplit(url).netloc or url}"


def check_download(
    url: str,
    *,
    max_bytes: int = DEFAULT_DOWNLOAD_BYTES,
    min_mbps: float = DEFAULT_MIN_MBPS,
    timeout: float = DEFAULT_DOWNLOAD_TIMEOUT_S,
    downloader: Downloader = http_download,
) -> Check:
    """A failed GET fails the host, not just warns. A warning was rejected on
    the theory that one dead measurement endpoint says nothing about the host:
    every default URL is somewhere jobs fetch from, and a rental that cannot reach
    them is terminated for the next offer in a minute, where passing it costs
    a failed job and an idle pod. A host that legitimately cannot reach one of
    them is given its own `--download-url`s."""
    name = download_check_name(url)
    start = time.monotonic()
    try:
        read = downloader(url, max_bytes, timeout)
    except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError) as exc:
        return Check(name, False, f"GET {url} failed: {exc}", None)
    elapsed = max(time.monotonic() - start, 1e-6)
    mbps = (read / 1e6) / elapsed
    if read == 0:
        return Check(name, False, f"GET {url} returned 0 bytes in {elapsed:.1f}s", 0.0)
    ok = mbps >= min_mbps
    return Check(
        name,
        ok,
        f"{read / 1e6:.0f} MB in {elapsed:.1f}s = {mbps:.1f} MB/s "
        f"(floor {min_mbps:.1f} MB/s) from {url}",
        round(mbps, 2),
    )


def run_checks(
    *,
    smi: SmiRunner | None = None,
    downloader: Downloader | None = None,
    urls: Sequence[str] = DEFAULT_DOWNLOAD_URLS,
    min_mbps: float = DEFAULT_MIN_MBPS,
    min_free_gb: float = DEFAULT_MIN_FREE_GB,
    download_timeout: float = DEFAULT_DOWNLOAD_TIMEOUT_S,
) -> dict[str, Any]:
    config = jobs.read_config()
    scratch = paths.scratch_dir(job_environ(config))
    smi = smi or gpus.run_nvidia_smi
    downloader = downloader or http_download
    checks = [
        check_driver(smi)
        if (config.gpus is None or config.gpus or config.shared_gpus)
        else Check("driver", True, "no GPUs owned", None),
        check_gpu_uuids(config.gpus, smi, shared=config.shared_gpus),
        check_disk(min_free_gb),
        *([check_disk(min_free_gb, scratch, "scratch_disk")] if scratch else []),
        check_uv_cache(config),
        check_size("hf_cache", hf_hub_cache_dir(config)),
        check_size("data_dir", paths.data_dir(job_environ(config))),
        *(
            check_download(url, min_mbps=min_mbps, timeout=download_timeout, downloader=downloader)
            for url in urls
        ),
    ]
    return {
        "host": config.host,
        "gpus": config.gpus,
        "shared_gpus": config.shared_gpus,
        "ok": all(c.ok for c in checks),
        "warnings": [c.detail for c in checks if c.warn],
        "checks": [asdict(c) for c in checks],
    }


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--download-url",
        action="append",
        dest="download_urls",
        help="a URL the host must download from at --min-mbps; repeat for several. "
        "Replaces the defaults: " + ", ".join(DEFAULT_DOWNLOAD_URLS),
    )
    parser.add_argument("--min-mbps", type=float, default=DEFAULT_MIN_MBPS)
    parser.add_argument("--min-free-gb", type=float, default=DEFAULT_MIN_FREE_GB)
    parser.add_argument("--download-timeout", type=float, default=DEFAULT_DOWNLOAD_TIMEOUT_S)


def main(args: argparse.Namespace) -> int:
    report = run_checks(
        urls=args.download_urls or DEFAULT_DOWNLOAD_URLS,
        min_mbps=args.min_mbps,
        min_free_gb=args.min_free_gb,
        download_timeout=args.download_timeout,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1
