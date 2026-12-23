# Usage

Running jobs once you have a host ([setup.md](setup.md)). This covers what
each part does; `gpuc <command> --help` lists every flag. A pipeline of many
dependent jobs is [snakemake.md](snakemake.md), and `gpuc skill` prints a
shorter guide written for AI agents.

## Quick start

```yaml
# job.yaml
name: train-small
setup: uv sync
command: uv run python train.py --out results
gpus: 1
secrets: [AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY]
outputs:
  - path: results
    s3: s3://my-bucket/runs/{job_id}
```

```sh
gpuc submit job.yaml --host gpubox    # prints the job id and its place in the queue
gpuc status                           # every host: cards, queue, running and recent jobs
gpuc logs <job-id> -f                 # follow the log until the job ends
gpuc wait <job-id> ...                # block until the jobs end; exits 0 only if all succeeded
gpuc fetch <job-id>                   # copy its outputs to ./<job-id>/ while it is still on the host
```

The job runs in a copy of the directory you submit from: every file git
tracks plus untracked ones that are not `.gitignore`d, uncommitted changes
included. (`--no-git` for a directory that is not a repository.) Keep large
data out of it; see [the data directory](#the-hosts-data-directory).

The job id that `submit` prints (`20260928-175415-222203`) is what every other
command takes. `name` is only a label.

## The job spec

YAML or JSON. `job.example.yaml` in the repo root is a commented example of
every field.

| field | default | meaning |
| --- | --- | --- |
| `command` | required | bash to run. Anything longer than a line or two belongs in a script: `command: bash run.sh` |
| `setup` | none | bash to run first, e.g. `uv sync` |
| `name` | none | a label for `gpuc status` |
| `gpus` | `1` | how many GPUs. `0` for a CPU-only job |
| `priority` | `50` | `0`–`99`, **lower runs first** |
| `env` | none | plain environment variables |
| `secrets` | none | names of environment variables to copy from your shell at submit |
| `outputs` | none | what to keep: see [outputs](#outputs) |
| `max_runtime_min` | none | kill the job after this long |
| `estimated_runtime_min` | none | your guess, used to show when queued jobs will start |
| `progress_command` | none | prints how far along the job is: see [progress](#progress-and-estimates) |
| `auto_preempt` | `false` | let the job be bumped by higher-priority work: see [preemption](#preemption) |
| `use_shared` | `false` | may use the host's [shared GPUs](#shared-gpus) |
| `cleanup` | `on_success` | when the job's checkout is deleted: `on_success`, `always` or `never` |
| `python` | `uv run --no-sync python` | how to run Python in the job's environment, for the GPU check below. Set it when the project is not a uv project: `.venv/bin/python` |
| `sync_interval_s` | `180` | how often outputs are uploaded while the job runs |
| `progress_interval_s` | `60` | how often `progress_command` is run |

A key gpuc does not know is refused at submit, so a typo cannot silently do
nothing.

Before `command` runs, gpuc checks inside the job's environment that the CUDA
driver can use its GPUs (and, if the job has torch, that torch can too) and
that every output destination is writable. A job fails early, with the reason
in its log, rather than after hours of training.

## Outputs

```yaml
outputs:
  - path: checkpoints                          # relative to the job's directory
    s3: s3://my-bucket/lego/{job_id}/ckpt      # uploaded as the job runs, and at the end
  - path: model
    hf: me/lego-models                         # a Hugging Face repo, under <job-id>/
  - path: plots                                # no destination: kept on the host
```

- `s3` destinations must contain `{job_id}`, so runs never overwrite each other.
  An `hf` output goes under `<job-id>/` in the repo unless `hf_path` says
  where, and then `{job_id}` must be in `hf_path` or in `hf`. `hf_create: true` creates
  the repo if it does not exist.
- The job needs credentials for its destinations in `secrets`: the two AWS
  keys for `s3`, `HF_TOKEN` for `hf`.
- Uploads happen every few minutes while the job runs, not just at the end.
- Files that were already in your checkout are not treated as outputs.
- An output with no destination stays on the host until you delete it;
  `gpuc fetch <job-id>` copies it to you. Rentals refuse these, since the pod
  goes away.
- `gpuc fetch` works on any job whose directory is still on its host, running
  or finished, and `--path` copies any other file from it.

## The host's data directory

Each job gets `$GPUC_DATA_DIR`, a directory on the host shared by every job
and never cleaned automatically. Download datasets there once:

```sh
data="$GPUC_DATA_DIR/lego-v3"
[ -d "$data" ] || aws s3 sync s3://my-bucket/datasets/lego-v3 "$data"
```

`gpuc host clean <host> --data lego-v3` deletes an entry. Hugging Face
downloads already share one cache per host.

## Priority and the queue

Lower `priority` runs first, strictly: a job that is waiting for cards to free
up holds them, and lower-priority jobs will not take them even if that leaves
cards idle for a while. If you would rather a big job wait than block smaller
ones, give it a higher number. Jobs with `gpus: 0` are never blocked.

`gpuc set <job-id> --priority N` reorders a queued job.

### Preemption

`gpuc preempt <job-id>` stops a running job and puts it back in the queue, so
something ahead of it can start. Queue the job you are making room for first,
at a lower priority number, then preempt.

A job with `auto_preempt: true` may run on cards a higher-priority job is
waiting for, and is preempted automatically when that job can start.

A preempted job **starts over from the beginning** (`setup` included) in the
same directory. If it is long, have it save checkpoints and resume from them.

### Shared GPUs

A shared card (`gpuc host set <host> --shared-gpus 4,5`) is one gpuc may borrow
but does not own. Only jobs with `use_shared: true` (or `gpuc submit
--use-shared`) use one, only after every owned card is busy, and only while
nvidia-smi shows nobody else on it. Once borrowed it is held until the job
ends, even if its owner comes back.

## Progress and estimates

`gpuc status` shows when running jobs should end and queued jobs should start,
if it has something to go on. Either give an estimate:

```yaml
estimated_runtime_min: 240
```

or have the job report its progress and let gpuc extrapolate:

```yaml
progress_command: "tail -1 progress.txt"    # the job writes 0.37, or 37%
```

`gpuc set <job-id> --estimate N` changes the estimate on a queued or running
job.

## Reading `gpuc status`

`gpuc status` asks every host and prints a block for each:

```
host gpubox [ssh]  gpus 0/2 free (driver 580.126.09)
  dispatcher up, heartbeat 2s ago
  gpu     [2] busy NVIDIA A40 45 GB (41210 MiB, 98% util)
  gpu     [3] busy NVIDIA A40 45 GB (38112 MiB, 100% util)
  shared  [4] IN USE NVIDIA A40 45 GB (20480 MiB, 87% util)
  running train-small (20260928-175415-222203) phase=main 1h12m util 99% gpu=2,3 eta 2h10m (36%)
  queued  eval-checkpoints (20260928-175419-d5876b) prio=30 est 1h00m starts in ~2h10m
  queued  sweep-lr (20260928-180102-9c41aa) prio=50 needs 2 gpus starts in ~3h10m auto-preempt
  free    next card in ~2h10m (20260928-175415-222203)
  done    train-tiny (20260928-175352-6be5c4) succeeded 13s ago, avg util 93% on 1 gpu
  done    eval-old (20260928-171120-0a77e1) failed (exit 1) 40m ago
```

| line | what it says |
| --- | --- |
| `host` | the host's name and kind, and how many of the cards it owns are free right now |
| `dispatcher` | `up`, and how long ago the host's queue last checked in. `DOWN` means nothing new will start until `gpuc host bootstrap <host>` or the next submit restarts it; running jobs carry on |
| `gpu`, `shared` | one card each, by nvidia-smi index, with the memory and utilization nvidia-smi reports. `free`; `busy`: a gpuc job has it; `IN USE`: a shared card somebody else is on; `UNAVAILABLE`: configured, but nvidia-smi does not report it |
| `pod` | on a rental: the provider's pod id, status, hourly price and age |
| `running` | the phase (`setup`, `preflight`, `main`, then `sync` for the last upload), how long it has run, its cards' utilization, which cards it holds, and how long is left: `(36%)` is measured by the job's `progress_command`, `(est)` is only your estimate |
| `queued` | jobs in the order they will be taken, with their priority. `starts in` is projected from the estimates of the jobs ahead, and is missing when they gave none |
| `free` | when the next card is expected to come free, on a host with none |
| `done` | the last five finished jobs (`--recent N`, `--since 24h`): outcome, [reason](#when-a-job-fails), how long ago, and mean GPU utilization over `main` |

Words in capitals are things to act on:

| flag | meaning |
| --- | --- |
| `ERROR`, `WARNING` | under the host line: something about the host itself, with what to do |
| `UPLOAD FAILING` | a running job's output is not reaching its destination. Check it now rather than after the job has run for hours |
| `outputs not uploaded` | a finished job's results are still only on the host. Its dispatcher retries the upload, less often each time, for as long as it runs (on a host other than a rental, until it next goes idle); the job's log says why it fails. `gpuc fetch <job-id>` gets a copy now |
| `OUTPUTS LOST` | a rental shut down without managing to upload them. Only running the job again brings them back |
| `kept on host: ...` | outputs with no destination, waiting on the host for `gpuc fetch` |
| `DRAINING` | a rental that is finishing its uploads before it shuts down |
| `auto-preempt` | the job gives its cards up to any job ahead of it: see [preemption](#preemption) |
| `UNASKABLE`, `GONE` | instead of the block: see [below](#when-a-job-fails) |

`gpuc status <job-id> ...` prints one line for each job named instead, whatever
state it is in.

## Managing jobs

```sh
gpuc cancel <job-id> ...                     # stop and don't retry
gpuc preempt <job-id> ...                    # stop and requeue
gpuc set <job-id> ... --priority 10          # also --estimate, --max-runtime
gpuc requeue <job-id>                        # submit a finished job again, from your current directory
gpuc ssh <job-id>                            # a shell in the job's directory
```

`cancel`, `preempt`, `set`, `wait`, `fetch` and `status` take any number of job
ids. `--host` is only needed when gpuc cannot find a job itself.

`requeue` makes a new job with a new id. It reads the original spec from S3,
so it needs `s3_bucket` set when the job was submitted, but the code is synced
again from the directory you run it in, and the secrets are read from your
shell again. It goes to the host the job ran on unless `--host` names another.

**How a job is stopped.** Cancel, preempt and `max_runtime_min` send the job
SIGTERM, then SIGKILL 15 seconds later; trap SIGTERM if you want to save
something. If it had reached `main`, its outputs are uploaded one last time
afterwards. Anything the job
started (dataloader workers, servers) is stopped with it, except that on a
host without systemd user sessions (RunPod included) a process that
daemonizes itself can escape.

## Rentals

```sh
gpuc host rent --provider runpod --gpu "A40,RTX 4090" --max-price 0.60
gpuc submit job.yaml --host <the name it printed>
```

A rental is a host like any other once `host rent` has registered it: submit
to it, `status` it and `wait` on its jobs by name.

`--provider` is `runpod` or `vast`, with `RUNPOD_API_KEY` or `VAST_API_KEY`
set. `--gpu` takes one or more GPU names, comma-separated and spelled as the
provider does (case, spaces and an `NVIDIA` prefix do not matter). A name
picks one GPU type, not a family: list `H100 SXM,H100 PCIe` to take either. A
name the provider does not have is an error that lists the ones it does.
The cheapest available match is rented; `--gpu-count` narrows the choice, and
`gpuc host rent --help` lists the rest. `--max-price` caps the whole pod and
`--max-price-per-gpu` each card, for comparing GPU types.

`--cloud secure` rents from RunPod's secure cloud or, on Vast, only datacenter
hosts; `--cloud community` is anyone's machine, cheaper and less reliable.
Both rent secure unless told otherwise.

Vast.ai is a marketplace of other people's machines, cheaper and more uneven.
Its offers can be held to floors, each of which only Vast can search by:

```sh
gpuc host rent --provider vast --gpu "RTX 4090" --max-price 0.50 \
  --min-inet-down 500 --min-reliability 0.98 --min-gpu-ram 24
```

`--min-inet-up`, `--min-disk-bw` and `--min-tflops` are the others, and
`--country US,CA` keeps to machines in those countries. A machine
that passes them still has to pass the health check before anything runs on
it, which downloads from GitHub, PyPI and Hugging Face: the provider's
bandwidth figures are its own past measurements.

Rent at least as many cards as the job's `gpus:`. If a pod fails to come up
it is terminated and the next offer tried, for up to 15 minutes.

To see what a rent would cost first, run it as `gpuc host quote` with the
same flags. It lists the cheapest offers in the order `host rent` would try
them, each with the hourly price of the whole pod, and says whether the rent
would be refused. It rents nothing.

`host rent` refuses while a rental you already have matches the request and
is free: it names that host and how soon it idles out, so you can submit
there instead. `--force` rents another anyway. Rentals that match but are
busy are listed and do not stop it. Local and ssh hosts are not compared.

The pod terminates itself once its queue has been empty for `--idle-min`
(default 15), after finishing its uploads, so submit to it right away.
Nothing on your machine needs to stay running. A rental's disk goes with it,
so give every output an `s3` or `hf` destination and set `s3_bucket` so its
logs outlive it.

A rental you rent gives its jobs narrowed, 36-hour AWS keys instead of yours
([setup.md](setup.md#credentials-for-jobs)); rent with `--trusted` if a job
needs more.

```sh
gpuc pods                            # every gpuc pod at every provider, with its cost
gpuc host terminate <name>           # end one now; refuses unless it is idle (--force)
gpuc host set <name> --idle-min 0    # or: let it finish its queue, then stop
```

A pod whose setup was interrupted, or whose gpuc died, will not stop itself.
`gpuc pods` shows it with no heartbeat, but so does a pod that is registered
on another of your machines or is still being set up. Once you know which it
is, `gpuc host terminate <pod-id> --force` ends it.

## Disk cleanup

A finished job's directory holds its checkout and whatever it built there
(usually a virtualenv). Its log and state are kept; the rest is deleted:

- when the job succeeds (`cleanup: on_success`, the default),
- or a day after it ends, whatever happened, unless `cleanup: never`
  (`--workdir-days` on `gpuc host set` changes the day),

but never while outputs are waiting to upload, and never outputs that are kept
on the host. To clean up by hand:

```sh
gpuc clean --host gpubox --all-finished --dry-run
gpuc clean --host gpubox --all-finished
```

`--purge` also deletes logs and state, for jobs whose logs are safely in S3.

## Scripting

Every command that reports something takes `--json` and prints exactly one
JSON document on stdout. Fields are added over time, never changed; ignore
ones you don't know. Exit codes:

| code | meaning |
| --- | --- |
| 0 | everything worked. For `wait` and `logs -f`: the job succeeded |
| 1 | something failed (the command says what), or for `wait`/`logs -f`, the job did |
| 2 | bad usage |
| 3 | gpuc's local state is unreadable, so the answer is unknown |
| 4 | no such job or host |
| 130 | interrupted with Ctrl-C |

A command reports everything it can: one unreachable host or bad job id is
reported, the rest carry on, and the exit code is non-zero.

```sh
id=$(gpuc submit job.yaml --host gpubox --json | jq -r .job_id)
gpuc wait "$id" || gpuc logs "$id" -n 50
```

Use `gpuc wait` rather than a loop around `gpuc status`: it is that loop, and
it keeps going through a host that is briefly unreachable.

## When a job fails

`gpuc status <job-id>` gives the reason and `gpuc logs <job-id>` the detail.

| reason | meaning |
| --- | --- |
| `exit N` / `setup` | your command, or `setup`, exited non-zero |
| `gpu-assert` | a card assigned to the job has disappeared from nvidia-smi |
| `gpu-preflight` | the CUDA driver could not use the job's GPUs, or the job's torch could not; check the torch build against the host's driver |
| `sync-preflight` | an output destination is not writable: usually a missing secret or a typo in the bucket |
| `sync` | the final upload failed; `gpuc fetch <job-id>` gets the outputs from the host |
| `no-outputs` | an `outputs:` path was never written; if the job wrote elsewhere, `gpuc fetch <job-id> --path <where>` |
| `timeout` | it ran past `max_runtime_min` |
| `needs N GPUs, host owns M` | the host lost cards after the job was queued |
| `runner-died`, `spawn-failed`, `terminated` | gpuc itself was killed or crashed on the host |
| `checkout-lost` | the host keeps workdirs on scratch, and the job's code could not be put back there: the archive is gone, or scratch is full or not writable |
| `host-restarted` | the host kept restarting under the job; each earlier restart queued it again from the start |

Other things that go wrong:

| symptom | what to do |
| --- | --- |
| `gpuc status` says `dispatcher DOWN` | `gpuc host bootstrap <host>`. Running jobs are not affected |
| a warning that a host runs a different gpuc build | `gpuc host bootstrap <host>`, or just submit to it |
| `uv sync` re-downloads everything on each job | `gpuc host bootstrap <host>` puts uv's cache somewhere it can be reused |
| a host is out of disk | `gpuc clean --host <host> --all-finished` |
| a host shows `GONE` | the rental ended; with `s3_bucket` set, its jobs' logs can still be read and the jobs requeued |
| a host shows `UNASKABLE` | gpuc could not reach it: `gpuc host probe <host>` says why. If it is gone for good, `gpuc host remove <host>`, or every `status` waits out its connect timeout. If it is a rental, it may still be billing |
| a rental's outputs show `OUTPUTS LOST` | it could not upload them before shutting down; fix the credentials and `gpuc requeue` |
