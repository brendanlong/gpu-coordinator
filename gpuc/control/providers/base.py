from __future__ import annotations

import os
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Literal, get_args

from pydantic import BaseModel, Field

from gpuc.control.tolerant import TolerantModel

Cloud = Literal["SECURE", "COMMUNITY"]
Availability = Literal["NONE", "LOW", "MEDIUM", "HIGH"]

DEFAULT_PREFIX = "gpuc-"
DEFAULT_DISK_GB = 50
LOG_TAIL_LINES = 100
"""How much of a pod's log a provisioning failure shows."""
DEFAULT_CUDA_MIN = "12.8"
"""The CUDA floor a request carries unless `--cuda-min` says otherwise: the
one default, so the catalog query and the create ask for the same thing."""


def cuda_key(version: str) -> tuple[int, ...]:
    """CUDA versions compare numerically per component, so 12.11 is above 12.2."""
    return tuple(int(part) for part in version.split("."))


class ProviderError(RuntimeError):
    pass


class HttpError(ProviderError):
    """A provider's API answered with an HTTP error status."""

    def __init__(self, method: str, url: str, status: int, body: str) -> None:
        super().__init__(f"{method} {url} -> HTTP {status}: {body[:500]}")
        self.status = status


class CreateRefused(ProviderError):
    """The provider answered a create, and the answer was no: nothing was
    created. Any other way a create fails may have left a pod behind."""


class Unauthorized(CreateRefused):
    """The provider refused the account's key itself. On a create that is
    refused like any other offer, but no other offer can do better, so the
    attempt stops: a read-only Vast key was refused on all 51 offers in turn
    before this. Anywhere else it is a provider that could not be asked,
    never an answer about a pod."""


MINIMUMS: dict[str, str] = {
    "gpu_ram_gb": "--min-gpu-ram",
    "tflops": "--min-tflops",
    "inet_down_mbps": "--min-inet-down",
    "inet_up_mbps": "--min-inet-up",
    "disk_bw_mbps": "--min-disk-bw",
    "reliability": "--min-reliability",
}
"""Every floor a rental request can set on an offer, by the `Offer` field it
is a floor on, and the flag that sets it. They choose which machine is
rented and nothing else: a job states only a GPU count."""


class Constraints(BaseModel):
    gpu_names: list[str] = Field(default_factory=list)
    max_price_usd_hr: float | None = None
    clouds: list[Cloud] = Field(default_factory=list)
    """Empty or every tier is any, so an offer recorded before its provider
    had tiers still matches `--cloud any`."""
    countries: list[str] = Field(default_factory=list)
    """ISO country codes the machine may be in; empty is anywhere."""
    cuda_min: str = DEFAULT_CUDA_MIN
    gpu_count: int = 1
    disk_gb: int = DEFAULT_DISK_GB
    minimums: dict[str, float] = Field(default_factory=dict)
    """Floors on `Offer` fields, keyed as `MINIMUMS` is."""


class Offer(TolerantModel):
    """One catalog entry. Read tolerantly because the `offer` a pod's own
    config records was written by whichever build rented it: a pod that
    cannot be compared with a request is a smaller failure than one that
    cannot be read at all."""

    gpu_id: str = ""
    name: str = ""
    price_usd_hr: float = 0.0
    cloud: Cloud | None = None
    availability: Availability = "NONE"
    cuda_versions: list[str] = Field(default_factory=list)
    offer_id: str = ""
    """The provider's id for this one offer, where it rents a particular
    machine rather than a GPU type (Vast)."""
    gpu_ram_gb: float | None = None
    tflops: float | None = None
    inet_down_mbps: float | None = None
    inet_up_mbps: float | None = None
    disk_bw_mbps: float | None = None
    reliability: float | None = None
    """What the provider says about the machine, for `Constraints.minimums`.
    None is unknown, and an unknown never meets a floor."""
    location: str | None = None
    """Where the machine is, in the provider's words, ending in its country
    code (Vast's `Texas, US`)."""

    @property
    def country(self) -> str | None:
        if not self.location:
            return None
        code = self.location.rsplit(",", 1)[-1].strip().upper()
        return code if len(code) == 2 else None

    @property
    def label(self) -> str:
        tier = f"/{self.cloud.lower()}" if self.cloud else ""
        return f"{self.name}{tier} ${self.price_usd_hr:.3f}/h"

    def matches_cuda_floor(self, cuda_min: str) -> bool:
        floor = cuda_key(cuda_min)
        return any(cuda_key(v) >= floor for v in self.cuda_versions)


def gpu_name_key(name: str) -> str:
    """A GPU name as `--gpu` matches it: case, spaces, punctuation and a
    leading NVIDIA ignored, so `RTXPRO6000` and `rtx-pro-6000` both name the
    catalog's `RTX PRO 6000`. Exact rather than a prefix, so `L40` never
    means `L40S` too."""
    return re.sub(r"[^a-z0-9]", "", name.casefold()).removeprefix("nvidia")


def matches_gpu_names(constraints: Constraints, gpu_id: str, name: str) -> bool:
    if not constraints.gpu_names:
        return True
    wanted = {gpu_name_key(n) for n in constraints.gpu_names}
    return bool(wanted & {gpu_name_key(gpu_id), gpu_name_key(name)})


def offer_satisfies(offer: Offer, constraints: Constraints) -> bool:
    if not matches_gpu_names(constraints, offer.gpu_id, offer.name):
        return False
    cap = constraints.max_price_usd_hr
    if cap is not None and offer.price_usd_hr > cap:
        return False
    every_tier = set(constraints.clouds) == set(get_args(Cloud))
    if constraints.clouds and not every_tier and offer.cloud not in constraints.clouds:
        return False
    if constraints.countries and offer.country not in constraints.countries:
        return False
    for key, floor in constraints.minimums.items():
        value = getattr(offer, key, None)
        if not isinstance(value, int | float) or value < floor:
            return False
    return offer.matches_cuda_floor(constraints.cuda_min)


class SshEndpoint(BaseModel):
    host: str
    port: int
    username: str


class Pod(BaseModel):
    id: str
    name: str
    status: str
    """In the provider's own words: each provider says which of its statuses
    are running, dead and gone."""
    cost_usd_hr: float
    gpu_name: str | None = None
    gpu_count: int = 0
    cuda_version: str | None = None
    ssh_direct: SshEndpoint | None = None
    gpu_utils: list[int] = Field(default_factory=list)
    created_at: datetime | None = None

    @property
    def age(self) -> timedelta | None:
        if self.created_at is None:
            return None
        return datetime.now(UTC) - self.created_at


def owned_pods(pods: list[Pod], prefix: str = DEFAULT_PREFIX) -> list[Pod]:
    return [p for p in pods if p.name.startswith(prefix)]


class Provider(ABC):
    """One rental provider. Everything the control side needs to know about a
    provider's vocabulary lives on the instance, so the provisioning and
    teardown flows are written once and read it from here.

    The defaults below are RunPod's; a provider with another vocabulary
    overrides them, and nothing outside `providers/` names a status.
    """

    name: str
    """What a registry entry's `rental.provider` calls this provider, and
    the key `actions.PROVIDERS` builds it from again."""
    prefix: str
    api_key_env: str
    """Where the account key is read from on the client."""
    default_image: str
    """The image a rental gets when neither `--image` nor the config names one."""
    filters: frozenset[str] = frozenset()
    """The `MINIMUMS` this provider's catalog can be searched by."""
    clouds: tuple[Cloud, ...] = ()
    """Its tiers, the first being the default; empty for a provider without."""
    searches_countries: bool = False
    """Whether its offers say where the machine is, for `--country`."""
    dead_statuses: tuple[str, ...] = ("EXITED", "ERROR", "TERMINATED")
    """Pod statuses nothing can run on. A pod in one is a failed host."""
    gone_statuses: tuple[str, ...] = ("TERMINATED",)
    """Statuses that mean the rental has ended: forget the pod, never terminate it."""
    running_statuses: tuple[str, ...] = ("RUNNING",)
    """Statuses under which the pod can be dialled and a job enqueued."""
    broken_host: re.Pattern[str] = re.compile(
        r"card[0-9]|device nodes|OCI runtime|runc create|failed to create shim", re.IGNORECASE
    )
    """Log signatures of a host whose GPU device nodes are broken: re-place, never retry."""
    terminate_attempts: int = 3
    terminate_retry_s: float = 5.0
    confirm_polls: int = 60
    confirm_poll_s: float = 5.0

    def __init__(
        self,
        api_key: str | None = None,
        *,
        prefix: str = DEFAULT_PREFIX,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """`sleep` is every pause taken on the API's behalf -- a `Retry-After`,
        a rate-limit window -- so a test can run the whole flow without
        waiting them out."""
        key = api_key or os.environ.get(self.api_key_env)
        if not key:
            raise ProviderError(f"{self.api_key_env} is not set")
        self._api_key = key
        self.prefix = prefix
        self._sleep = sleep

    def is_dead(self, pod: Pod | None) -> bool:
        return pod is None or pod.status in self.dead_statuses

    def is_gone(self, pod: Pod | None) -> bool:
        return pod is None or pod.status in self.gone_statuses

    def is_running(self, pod: Pod | None) -> bool:
        return pod is not None and pod.status in self.running_statuses

    def list_ours(self) -> list[Pod]:
        return owned_pods(self.list(), self.prefix)

    def terminate_confirmed(
        self,
        pod_id: str,
        *,
        report: Callable[[str], None],
    ) -> None:
        """End `pod_id` and return only once the provider says it is gone.

        The one place a terminate is retried, for the provisioning failure
        path and `gpuc host terminate` alike: a 5xx or a rate limit on the
        call that stops the bill is the worst place to give up after one try,
        and once the caller has moved on nothing tries again. `terminate`
        itself is the bare API call; a pod the provider no longer has counts
        as ended. Raises `ProviderError` when the pod could not be confirmed
        gone, so the caller can say it is still billing.
        """
        for attempt in range(1, self.terminate_attempts + 1):
            try:
                self.terminate(pod_id)
                break
            except ProviderError as exc:
                if attempt == self.terminate_attempts:
                    raise ProviderError(
                        f"could not terminate pod {pod_id} in {attempt} attempts: {exc}"
                    ) from exc
                report(
                    f"terminate {pod_id} failed ({exc}); retrying in {self.terminate_retry_s:g}s"
                )
                self._sleep(self.terminate_retry_s)
        status = "unread"
        for _ in range(self.confirm_polls):
            try:
                pod = self.get(pod_id)
            except ProviderError as exc:
                # The terminate went through; one 5xx on the read must not
                # turn that into "could not confirm, still billing".
                report(f"could not read pod {pod_id} after the terminate ({exc}); asking again")
                self._sleep(self.confirm_poll_s)
                continue
            if self.is_gone(pod):
                return
            assert pod is not None
            status = pod.status
            self._sleep(self.confirm_poll_s)
        raise ProviderError(
            f"pod {pod_id} still {status} {self.confirm_polls * self.confirm_poll_s:.0f}s "
            f"after terminate"
        )

    @abstractmethod
    def offers(self, constraints: Constraints) -> list[Offer]: ...

    @abstractmethod
    def create(
        self,
        offer: Offer,
        name: str,
        *,
        image: str,
        constraints: Constraints,
        public_key: str,
    ) -> Pod:
        """Rent `offer` as `name`, reachable as root over ssh with `public_key`."""

    @abstractmethod
    def authorize(self, pod_id: str, public_key: Callable[[], str]) -> None:
        """Let this machine's key reach the running pod `pod_id` over ssh, so
        a client other than the one that rented it can adopt it. The key is
        read only by a provider that uses it: ssh itself may be reaching the
        pod through an agent with no `.pub` file on disk."""

    @abstractmethod
    def get(self, pod_id: str) -> Pod | None: ...

    @abstractmethod
    def logs(self, pod_id: str) -> str: ...

    @abstractmethod
    def terminate(self, pod_id: str) -> None:
        """The bare terminate call, once. `terminate_confirmed` is what callers use."""

    @abstractmethod
    def list(self) -> list[Pod]: ...


Providers = Mapping[str, "Provider"]
"""The providers a command can ask about rentals, by `Provider.name`. Each
rental is asked about at its own; one whose provider is missing is asked
about at none, and says so."""
