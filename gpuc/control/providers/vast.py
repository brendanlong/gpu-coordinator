"""Vast.ai, through its REST API (`https://console.vast.ai/api`).

Vast is a marketplace: an offer is one machine, not a GPU type, so the search
does the filtering (`Constraints.minimums` included) and every offer carries
the id `create` rents it by. Machines are of uneven quality, which is what the
floors and the health check before handoff are for.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from gpuc._version import user_agent

from .base import (
    LOG_TAIL_LINES,
    Cloud,
    Constraints,
    CreateRefused,
    HttpError,
    Offer,
    Pod,
    Provider,
    ProviderError,
    SshEndpoint,
    Unauthorized,
    offer_satisfies,
)

BASE_URL = "https://console.vast.ai/api"
LIST_PAGE_SIZE = 25
"""The most `GET /v1/instances/` answers per page."""
IMAGE = "vastai/base-image:@vastai-automatic-tag"
"""Vast's own base image; the automatic tag picks a CUDA build the machine's
driver runs. gpuc's bootstrap brings uv and a Python, and each job its own
torch, so nothing more is needed in the image."""
REQUEST_TIMEOUT_S = 30.0
RATE_LIMIT_RETRIES = 5
OFFER_LIMIT = 10_000
"""Every offer, in effect: the search cannot match GPU names loosely, so
names are matched here, over all of them (~600 for one GPU, 1.7 MB)."""
MB_PER_GB = 1000
"""`gpu_ram` is in MB, and a little under the card's name in MiB: a 24 GB
RTX 4090 is 24564 and an 80 GB H100 81559, so `--min-gpu-ram 24` would miss
the card it names at 1024."""
LOG_FETCH_ATTEMPTS = 5
LOG_FETCH_WAIT_S = 2.0

SEARCH_FIELDS: dict[str, str] = {
    "gpu_ram_gb": "gpu_ram",
    "tflops": "total_flops",
    "inet_down_mbps": "inet_down",
    "inet_up_mbps": "inet_up",
    "disk_bw_mbps": "disk_bw",
    "reliability": "reliability",
}
"""Each `MINIMUMS` key, by the search field it is a floor on."""
HOSTING_TYPES: dict[int, Cloud] = {1: "SECURE", 0: "COMMUNITY"}
"""An offer's `hosting_type`, datacenter or not, as the tier `--cloud` names."""


class VastProvider(Provider):
    name = "vast"
    api_key_env = "VAST_API_KEY"
    default_image = IMAGE
    filters = frozenset(SEARCH_FIELDS)
    clouds = ("SECURE", "COMMUNITY")
    """Secure is a datacenter host (`hosting_type` 1), community anyone's
    machine: the same split RunPod's tiers make. Secure by default because a
    cheap non-datacenter A100 came up with no working outbound network (#167)."""
    searches_countries = True
    running_statuses = ("running",)
    dead_statuses = ("exited", "stopped", "destroyed")
    """Not `offline` or `unknown`: those are Vast losing touch with the
    machine, which may still be running a job over ssh."""
    gone_statuses = ("destroyed",)

    def _json(self, method: str, path: str, body: Any = None) -> Any:
        url = BASE_URL + path
        data = json.dumps(body).encode() if body is not None else None
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
            "User-Agent": user_agent(),
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        for attempt in range(RATE_LIMIT_RETRIES):
            request = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
                    raw = response.read()
            except urllib.error.HTTPError as error:
                text = error.read().decode(errors="replace")
                if error.code == 429 and attempt < RATE_LIMIT_RETRIES - 1:
                    self._sleep(2.0 * (attempt + 1))
                    continue
                if error.code == 401 or (error.code == 404 and '"auth_error"' in text):
                    # Vast answers a key it does not know with a 404, and a
                    # 404 read as "no such instance" forgets a rental that is
                    # still billing.
                    raise Unauthorized(
                        f"{method} {url} -> HTTP {error.code}: {text[:500]}"
                    ) from error
                raise HttpError(method, url, error.code, text) from error
            except OSError as error:
                raise ProviderError(f"{method} {url}: {error}") from error
            try:
                return json.loads(raw) if raw else None
            except ValueError as error:
                raise ProviderError(f"{method} {url}: unreadable answer: {error}") from error
        raise AssertionError("unreachable: the last attempt raises")

    def offers(self, constraints: Constraints) -> list[Offer]:
        """Search on everything but the GPU names, which Vast matches only
        as it spells them (`RTX 4090`, never `rtx4090`), then keep the offers
        `offer_satisfies` takes: the same rule a registered rental is
        matched by, so the two never disagree."""
        payload = self._json("POST", "/v0/bundles/", search_query(constraints))
        found = [offer_from_api(row) for row in (payload or {}).get("offers") or []]
        kept = [offer for offer in found if offer_satisfies(offer, constraints)]
        if constraints.gpu_names and not kept:
            on_offer = sorted({offer.name for offer in found})
            raise ProviderError(
                f"no Vast offer that meets the other constraints is a "
                f"{' or '.join(repr(n) for n in constraints.gpu_names)} (the GPUs that do: "
                f"{', '.join(on_offer) or 'none'})"
            )
        kept.sort(key=lambda offer: (offer.price_usd_hr, offer.offer_id))
        return kept

    def create(
        self,
        offer: Offer,
        name: str,
        *,
        image: str,
        constraints: Constraints,
        public_key: str,
    ) -> Pod:
        """Rent the machine behind `offer`, then attach `public_key` to it.
        The key goes on the instance, not the account, because a team account
        cannot hold ssh keys (`team_ssh_keys_not_supported`) and a team's key
        is how its credit is spent. An instance the key could not be attached
        to is destroyed here, by the id only this call knows. The CUDA floor
        and the GPU count were the search's: a Vast offer is already one
        machine with them."""
        if not name.startswith(self.prefix):
            raise ProviderError(f"instance label {name!r} must start with {self.prefix!r}")
        body = {
            "image": image,
            "disk": constraints.disk_gb,
            "label": name,
            "runtype": "ssh_direct",
            "cancel_unavail": True,
        }
        try:
            created = self._json("PUT", f"/v0/asks/{offer.offer_id}/", body)
        except HttpError as error:
            # An offer someone else rented first is a 404 or a 410, and the
            # ordinary outcome on a marketplace: nothing was created.
            if 400 <= error.status < 500 and error.status != 429:
                raise CreateRefused(str(error)) from error
            raise
        contract = (created or {}).get("new_contract")
        if not contract:
            raise ProviderError(f"PUT /v0/asks/{offer.offer_id}/: unexpected answer: {created!r}")
        try:
            self._attach(str(contract), public_key)
        except BaseException:
            self.terminate_confirmed(str(contract), report=lambda _: None)
            raise
        return Pod(
            id=str(contract),
            name=name,
            status="created",
            cost_usd_hr=offer.price_usd_hr,
            gpu_name=offer.name,
            gpu_count=constraints.gpu_count,
        )

    def authorize(self, pod_id: str, public_key: Callable[[], str]) -> None:
        """Attach the key unless the instance already has it: adopting a pod
        is repeatable, and Vast does not document what a second attach of
        the same key does. Vast allows adding keys after create only to a
        Docker instance, which is all gpuc rents."""
        entry = public_key().strip()
        path = f"/v0/instances/{pod_id}/ssh/"
        answer = self._json("GET", path)
        try:
            blob = entry.split()[1]
            listed = answer.get("ssh_keys") or []
            # Documented as a JSON-encoded string, not a list.
            keys = json.loads(listed) if isinstance(listed, str) else listed
            held = any(blob in str(key.get("public_key", "")).split() for key in keys)
        except (AttributeError, IndexError, TypeError, ValueError) as error:
            raise ProviderError(f"GET {path}: unexpected answer {answer!r}: {error!r}") from error
        if not held:
            self._attach(pod_id, entry)

    def _attach(self, pod_id: str, public_key: str) -> None:
        self._json("POST", f"/v0/instances/{pod_id}/ssh/", {"ssh_key": public_key.strip()})

    def get(self, pod_id: str) -> Pod | None:
        """None only when Vast answers that the account has no such
        instance (`instances: null`); every error raises, since a rental
        read as gone over one is forgotten while it bills."""
        payload = self._json("GET", f"/v0/instances/{pod_id}/")
        if not isinstance(payload, dict) or "instances" not in payload:
            raise ProviderError(f"GET /v0/instances/{pod_id}/: unexpected answer: {payload!r}")
        instance = payload["instances"]
        if instance is None:
            return None
        if not isinstance(instance, dict):
            raise ProviderError(f"GET /v0/instances/{pod_id}/: unexpected answer: {payload!r}")
        return pod_from_api(instance)

    def logs(self, pod_id: str) -> str:
        """The container log, which Vast writes to a URL it hands back and
        fills a moment later."""
        answer = self._json(
            "PUT", f"/v0/instances/request_logs/{pod_id}/", {"tail": str(LOG_TAIL_LINES)}
        )
        url = (answer or {}).get("result_url")
        if not url:
            return ""
        for _ in range(LOG_FETCH_ATTEMPTS):
            request = urllib.request.Request(url, headers={"User-Agent": user_agent()})
            try:
                with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
                    return response.read().decode(errors="replace")
            except urllib.error.HTTPError as error:
                if error.code not in (403, 404):
                    raise ProviderError(f"GET {url} -> HTTP {error.code}") from error
            except OSError as error:
                raise ProviderError(f"GET {url}: {error}") from error
            self._sleep(LOG_FETCH_WAIT_S)
        return ""

    def terminate(self, pod_id: str) -> None:
        """Destroy, not stop: a stopped instance goes on billing for its disk."""
        try:
            self._json("DELETE", f"/v0/instances/{pod_id}/")
        except HttpError as error:
            if error.status != 404:
                raise

    def list(self) -> list[Pod]:
        """`/v0/instances/` answers 410 since 2026-12; v1 pages by token."""
        pods: list[Pod] = []
        token: str | None = None
        while True:
            query = {"limit": str(LIST_PAGE_SIZE)}
            if token:
                query["after_token"] = token
            path = "/v1/instances/?" + urllib.parse.urlencode(query)
            payload = self._json("GET", path)
            if not isinstance(payload, dict) or not isinstance(payload.get("instances"), list):
                raise ProviderError(f"GET {path}: unexpected answer: {payload!r}"[:500])
            pods.extend(pod_from_api(row) for row in payload["instances"])
            token = payload.get("next_token")
            if not token:
                return pods


def search_query(constraints: Constraints) -> dict[str, Any]:
    """The `bundles` search for these constraints: on-demand, verified
    machines with a directly reachable port (rsync cannot go through Vast's
    ssh proxy), room for the disk, and every floor asked for."""
    query: dict[str, Any] = {
        "type": "on-demand",
        "limit": OFFER_LIMIT,
        "order": [["dph_total", "asc"]],
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "num_gpus": {"eq": constraints.gpu_count},
        "direct_port_count": {"gte": 1},
        "disk_space": {"gte": constraints.disk_gb},
        "cuda_max_good": {"gte": float(constraints.cuda_min)},
        "cpu_arch": {"eq": "amd64"},
        # Prices include storage, at Vast's default size unless told the disk.
        "allocated_storage": constraints.disk_gb,
    }
    if constraints.max_price_usd_hr is not None:
        query["dph_total"] = {"lte": constraints.max_price_usd_hr}
    if len(set(constraints.clouds)) == 1:
        query["datacenter"] = {"eq": constraints.clouds[0] == "SECURE"}
    if constraints.countries:
        query["geolocation"] = {"in": constraints.countries}
    for key, floor in constraints.minimums.items():
        query[SEARCH_FIELDS[key]] = {"gte": floor * MB_PER_GB if key == "gpu_ram_gb" else floor}
    return query


def offer_from_api(row: dict[str, Any]) -> Offer:
    gpu_ram = row.get("gpu_ram")
    cuda = row.get("cuda_max_good")
    hosting = row.get("hosting_type")
    return Offer(
        gpu_id=str(row.get("gpu_name") or ""),
        name=str(row.get("gpu_name") or ""),
        price_usd_hr=float(row.get("dph_total") or 0.0),
        cloud=HOSTING_TYPES.get(hosting) if isinstance(hosting, int) else None,
        availability="HIGH",
        cuda_versions=[f"{float(cuda):g}"] if cuda else [],
        offer_id=str(row.get("id") or ""),
        gpu_ram_gb=round(float(gpu_ram) / MB_PER_GB, 1) if gpu_ram else None,
        tflops=_number(row.get("total_flops")),
        inet_down_mbps=_number(row.get("inet_down")),
        inet_up_mbps=_number(row.get("inet_up")),
        disk_bw_mbps=_number(row.get("disk_bw")),
        reliability=_number(row.get("reliability2", row.get("reliability"))),
        location=str(row["geolocation"]) if row.get("geolocation") else None,
    )


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def pod_status(instance: dict[str, Any]) -> str:
    """One word for an instance: `destroyed` once its contract is released,
    else what its container is doing (`created` before Vast says)."""
    if instance.get("cur_state") == "unloaded":
        return "destroyed"
    return str(instance.get("actual_status") or "created")


def pod_from_api(instance: dict[str, Any]) -> Pod:
    started = instance.get("start_date")
    utils = instance.get("gpu_util")
    return Pod(
        id=str(instance["id"]),
        name=str(instance.get("label") or ""),
        status=pod_status(instance),
        cost_usd_hr=float(instance.get("dph_total") or 0.0),
        gpu_name=instance.get("gpu_name"),
        gpu_count=int(instance.get("num_gpus") or 0),
        cuda_version=f"{float(instance['cuda_max_good']):g}"
        if instance.get("cuda_max_good")
        else None,
        ssh_direct=_direct_ssh(instance),
        gpu_utils=[round(float(utils))] if isinstance(utils, int | float) else [],
        created_at=datetime.fromtimestamp(float(started), UTC)
        if isinstance(started, int | float)
        else None,
    )


def _direct_ssh(instance: dict[str, Any]) -> SshEndpoint | None:
    """The machine's own address and the host port its 22 is mapped to; None
    until Vast has mapped it."""
    address = instance.get("public_ipaddr")
    ports = instance.get("ports")
    bindings = ports.get("22/tcp") if isinstance(ports, dict) else None
    mapped = bindings[0].get("HostPort") if isinstance(bindings, list) and bindings else None
    if not address or not mapped:
        return None
    return SshEndpoint(host=str(address).strip(), port=int(mapped), username="root")
