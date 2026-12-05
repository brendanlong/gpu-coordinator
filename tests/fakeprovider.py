"""An in-memory provider, so the whole provisioning flow is testable offline.

Pods follow a script: how many `get` polls before `ssh.direct` appears, what
the pod log says, whether `create` fails with a capacity error. That is enough
to reproduce every failure the real flow has to survive. The host behind a
pod is `fakehost.FakeHost`, a real one in a temporary home.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from gpuc.control.providers.base import (
    DEFAULT_PREFIX,
    Cloud,
    Constraints,
    CreateRefused,
    Offer,
    Pod,
    Provider,
    ProviderError,
    SshEndpoint,
    offer_satisfies,
)

CAPACITY_ERROR = "no capacity for this gpu type right now"
BROKEN_LOG = "system: error: failed to create shim task: OCI runtime create failed"


def make_offer(
    name: str = "A40",
    price: float = 0.49,
    cloud: Cloud = "SECURE",
    cuda_versions: tuple[str, ...] = ("12.8",),
    gpu_id: str | None = None,
) -> Offer:
    """The catalog's `name` is short ("A40") and its `id` is long ("NVIDIA A40")."""
    return Offer(
        gpu_id=gpu_id or ("NVIDIA A40" if name == "A40" else name),
        name=name,
        price_usd_hr=price,
        cloud=cloud,
        availability="HIGH",
        cuda_versions=list(cuda_versions),
    )


@dataclass
class PodScript:
    """How the pod created for one offer behaves."""

    ssh_after_polls: int = 1
    log_text: str = ""
    create_error: str | None = None
    lost_create: BaseException | None = None
    """Raised by `create` after the pod was made: an answer lost on the way back."""
    hidden_for_lists: int = 0
    """How many `list` calls miss a pod whose create was lost."""
    status_after_polls: dict[int, str] = field(default_factory=dict)
    cuda_version: str = "12.8"


@dataclass
class _FakePod:
    pod: Pod
    script: PodScript
    polls: int = 0


class FakeProvider(Provider):
    """Speaks the base class's vocabulary, as the real provider does."""

    name = "runpod"
    api_key_env = "RUNPOD_API_KEY"
    default_image = "runpod/pytorch:test-default"
    clouds = ("SECURE", "COMMUNITY")

    def __init__(
        self,
        offers: list[Offer] | None = None,
        *,
        prefix: str = DEFAULT_PREFIX,
        scripts: list[PodScript] | None = None,
        existing: list[Pod] | None = None,
    ) -> None:
        self.prefix = prefix
        self._sleep = lambda _: None
        self._offers = offers if offers is not None else [make_offer()]
        self._scripts = iter(scripts or [])
        self._ids = itertools.count(1)
        self._pods: dict[str, _FakePod] = {}
        self.foreign = list(existing or [])
        self._hidden: dict[str, int] = {}
        self.list_error: ProviderError | None = None
        self.created: list[dict[str, Any]] = []
        self.terminated: list[str] = []
        self.authorized: list[tuple[str, Callable[[], str]]] = []

    # -- Provider ---------------------------------------------------------
    def offers(self, constraints: Constraints) -> list[Offer]:
        """Filtered, like a real catalog query.

        A fake that hands back everything lets a selection test pass on an
        offer the real provider would never have shown it -- which is the one
        thing those tests exist to check. `offer_satisfies` is the same
        predicate `provision` applies, and `availability` is the one further
        ground `RunpodProvider._offers_from_catalog` drops a GPU on.
        """
        return sorted(
            (
                offer
                for offer in self._offers
                if offer.availability != "NONE" and offer_satisfies(offer, constraints)
            ),
            key=lambda o: (o.price_usd_hr, o.gpu_id, o.cloud),
        )

    def create(
        self,
        offer: Offer,
        name: str,
        *,
        image: str,
        constraints: Constraints,
        public_key: str,
    ) -> Pod:
        if not name.startswith(self.prefix):
            raise ProviderError(f"pod name {name!r} must start with {self.prefix!r}")
        script = next(self._scripts, PodScript())
        self.created.append(
            {
                "name": name,
                "offer": offer,
                "image": image,
                "disk_gb": constraints.disk_gb,
                "cuda_min": constraints.cuda_min,
                "gpu_count": constraints.gpu_count,
                "public_key": public_key,
            }
        )
        if script.create_error:
            raise CreateRefused(f"{script.create_error} ({offer.gpu_id})")
        pod = Pod(
            id=f"pod{next(self._ids)}",
            name=name,
            status="PROVISIONING",
            cost_usd_hr=offer.price_usd_hr,
            gpu_name=offer.gpu_id,
            gpu_count=constraints.gpu_count,
            cuda_version=script.cuda_version,
            created_at=datetime.now(UTC),
        )
        self._pods[pod.id] = _FakePod(pod=pod, script=script)
        if script.lost_create is not None:
            self._hidden[pod.id] = script.hidden_for_lists
            raise script.lost_create
        return pod

    def authorize(self, pod_id: str, public_key: Callable[[], str]) -> None:
        self.authorized.append((pod_id, public_key))

    def get(self, pod_id: str) -> Pod | None:
        entry = self._pods.get(pod_id)
        if entry is None:
            return next((p for p in self.foreign if p.id == pod_id), None)
        if self.is_gone(entry.pod):
            return entry.pod
        entry.polls += 1
        status = entry.script.status_after_polls.get(entry.polls)
        if status is not None:
            entry.pod = entry.pod.model_copy(update={"status": status})
        elif entry.pod.status == "PROVISIONING":
            entry.pod = entry.pod.model_copy(update={"status": "RUNNING"})
        ready = entry.script.ssh_after_polls >= 0 and entry.polls >= entry.script.ssh_after_polls
        if ready and entry.pod.ssh_direct is None and entry.pod.status == "RUNNING":
            entry.pod = entry.pod.model_copy(
                update={
                    "ssh_direct": SshEndpoint(host="1.2.3.4", port=22000, username="root"),
                    "gpu_utils": [0],
                }
            )
        return entry.pod

    def logs(self, pod_id: str) -> str:
        entry = self._pods.get(pod_id)
        return entry.script.log_text if entry else ""

    def terminate(self, pod_id: str) -> None:
        entry = self._pods.get(pod_id)
        if entry is None:
            raise ProviderError(f"unknown pod {pod_id}")
        self.terminated.append(pod_id)
        entry.pod = entry.pod.model_copy(update={"status": "TERMINATED"})

    def list(self) -> list[Pod]:
        if self.list_error is not None:
            raise self.list_error
        visible = [e.pod for e in self._pods.values() if self._hidden.get(e.pod.id, 0) <= 0]
        for pod_id in self._hidden:
            self._hidden[pod_id] -= 1
        return visible + list(self.foreign)

    # -- test helpers -----------------------------------------------------
    def adopt(self, pod: Pod, script: PodScript | None = None) -> Pod:
        """Put an already-running pod in the provider, as another session would."""
        self._pods[pod.id] = _FakePod(pod=pod, script=script or PodScript(ssh_after_polls=0))
        return pod

    def live_names(self) -> list[str]:
        return sorted(p.name for p in self.list() if not self.is_gone(p))


def running_pod(name: str, pod_id: str, *, cost: float = 0.49, age_minutes: float = 30.0) -> Pod:
    return Pod(
        id=pod_id,
        name=name,
        status="RUNNING",
        cost_usd_hr=cost,
        gpu_name="NVIDIA A40",
        gpu_count=1,
        cuda_version="12.8",
        created_at=datetime.now(UTC) - timedelta(minutes=age_minutes),
        ssh_direct=SshEndpoint(host="1.2.3.4", port=22000, username="root"),
    )
