---
name: gpuc
description: Run GPU jobs with gpu-coordinator (gpuc) on this machine, a box you reach over ssh, or a rented RunPod pod or Vast.ai instance. Use when asked to train, evaluate, or run anything on a GPU, to check on or cancel a GPU job, or to read its logs.
---

# Running GPU jobs with gpuc

`gpuc` queues jobs on GPU hosts: this machine (`local`), a machine reached
over ssh, or a rented RunPod or Vast.ai pod. A job is a YAML spec plus the
directory you submit from. Each host owns its own queue and state, and `gpuc`
asks it over ssh; S3 is only a mirror. Hosts registered once stay registered
for every session of this user.

## The short version

```bash
gpuc status                                   # which hosts exist, and what they are doing
gpuc submit job.yaml --host <host> --json     # from the project directory; .job_id is the id
gpuc logs <jobid> -n 50                       # check it reached phase `main` and looks right
gpuc wait <jobid>                             # block until it ends; exit 0 only if it succeeded
gpuc fetch <jobid>                            # copy its outputs from the host to ./<jobid>/
```

- **Use a host that is already registered** before renting one. Renting costs
  the user money.
- **Never fire-and-forget, and never poll `gpuc status` in a loop.** Check the
  job started properly, then `gpuc wait`.
- **Script against `--json` and the exit code together**, never scraped text.
  Exit 3 means "unknown", not "nothing is running".
- **Do not `--force` past a refusal on your own.** Ask the user.

`gpuc skill` prints this file, and `gpuc <command> --help` lists every flag.
If `gpuc` is not on PATH, run it as `uv run gpuc` from a checkout. Registering,
bootstrapping and configuring hosts is `docs/setup.md` in the repo, not this
guide.

## Before you start

```bash
gpuc version     # this build's commit, and the one each host was last seen running
gpuc status      # registered hosts, their queues, and what is running
```

`gpuc status` asks the hosts themselves. Two things it may say about a host:

- A `WARNING` that the host runs another build needs nothing from you:
  `gpuc submit` and `gpuc requeue` re-ship the package and restart that host's
  dispatcher before enqueueing (`--no-bootstrap` skips it).
- A host that was never bootstrapped (added with `--no-bootstrap`, or its
  bootstrap failed) is refused by `submit` until `gpuc host bootstrap <host>`
  has run.

## Pick a host

`gpuc host list` is every registered host with its kind and its cards, each as
`[index] name vram uuid`. Which are busy is `gpuc status`.

| kind | when | notes |
|---|---|---|
| `local` | the job fits on this machine's own cards | free, and shared with everything else using that GPU |
| `ssh` | a bigger or shared box already registered | free to you; only the cards registered to that host are ever used |
| `rental` (`gpuc host rent`) | nothing registered is big enough, or they are all busy | costs money (`gpuc host quote` with the same flags prices it first); rents the cheapest matching pod and registers it as a host |

Prefer a host you already have over a pod you pay for; a busy host queues your
job behind the running one, which is usually fine. If nothing is registered,
`gpuc host add local` gives you this machine with every card nvidia-smi
reports, including cards added later.

## Write a job spec

Only `command` is required. A key gpuc does not know is refused at submit.

```yaml
name: lego-s4                      # a label only; the job id is what commands take
setup: uv sync --frozen            # runs first; the venv is cached across jobs on the host
command: uv run --no-sync python -m experiments.lego.train --k-max 6 --device cuda
gpus: 1                            # 0 for a CPU-only job
priority: 50                       # 0 runs first, 99 last
env:
  REQUIRE_CUDA: "1"
  PYTHONUNBUFFERED: "1"
secrets: [AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, HF_TOKEN, WANDB_API_KEY]
outputs:
  - path: results                  # relative to the workdir
    s3: s3://my-bucket/lego/{job_id}/results
  - path: checkpoints
    hf: my-org/lego-checkpoints
    hf_path: "{job_id}"
  - path: figures                  # no s3/hf: kept on the host for `gpuc fetch`
max_runtime_min: 720               # optional: kill the job after this long
estimated_runtime_min: 480         # optional: your guess, shown in `gpuc status`
progress_command: "tail -1 results/progress.txt"   # optional: prints `0.42` or `42%`
# The rest are the defaults:
use_shared: false                  # true: may also use cards the host borrows
auto_preempt: false                # true: may be stopped and re-run for jobs ahead of it
sync_interval_s: 180               # how often outputs upload while running; minimum 10
progress_interval_s: 60            # how often progress_command runs; minimum 5
cleanup: on_success                # delete the workdir after a successful run
# python: .venv/bin/python         # only if the repo is not a uv project
```

What the fields do that is not obvious:

- **The code is your working directory.** Run `gpuc submit` from inside the
  project: git-tracked *and* untracked files are synced, `.gitignore` is
  obeyed, and uncommitted changes go too.
- **Data does not go in the checkout.** Large data comes from S3 or HF inside
  the job. Download it into `$GPUC_DATA_DIR/<name>` and skip the download when
  it is already there: that directory outlives the job, every job on the host
  sees it, and only `gpuc host clean <host> --data <name>` removes anything
  from it. Hugging Face models and datasets are the exception: they already
  share one cache per host, so leave `HF_HOME` unset rather than pointing it
  into `$GPUC_DATA_DIR`, which would keep a second copy.
- **`secrets`** are names of environment variables, read from the shell that
  runs `gpuc submit`. Always list the ones your outputs need: a job with S3 or
  HF outputs and no credentials fails at preflight, in seconds.
- **`gpus`**: a job asking for more cards than the host has (the cards
  nvidia-smi reports there now) is refused at submit, or failed at dispatch if
  the host lost cards since. A `gpus: 0` job never waits and sees no card.
- **`priority`** is strict. The queue is taken in order, and a job that does
  not fit yet *holds* the free cards it is waiting for, so nothing behind it
  takes them. A job that needs none of those cards goes ahead.
- **`auto_preempt: true`** lets the host stop this job whenever that lets a
  job queued ahead of it start, and queue it again. It **re-runs from the
  start**, any number of times. In return it may run on cards held for a job
  ahead, until that job can start. For work that is cheap to repeat.
- **`use_shared: true`** (or `gpuc submit --use-shared`) lets the job onto the
  host's **shared** cards, which gpuc takes only while nvidia-smi says nobody
  else is on them. Owned cards are always used first.
- **`outputs`**: `{job_id}` is required in every destination. An `s3` without
  it is refused at submit, and so is an `hf` output with it in neither `hf`
  nor `hf_path` (`hf_path` left out means the job id itself).
- **An output with no `s3` or `hf` is kept on the host** in the job's workdir.
  The sweeps delete the checkout around it, and only a forced purge
  (`gpuc clean --host H --purge --force --only <id>`) deletes it. A rental
  refuses one at submit. Use it for results you will `gpuc fetch`, not for
  anything that must survive the host.
- **`progress_command`** runs during `main`, and the last line it prints is
  how far along the job is: `0.42` or `42%` (a bare `42` is refused). It
  gives `gpuc status` a measured end time instead of your guess. One that
  breaks is ignored, never fatal.
- **`python`** is how the GPU check before `main` runs Python in the job's
  environment. The default suits a uv project.

Rules that avoid the classic failures:

- **Keep `command:` and `setup:` to a line.** Loops, heredocs and embedded
  Python go in a script in the repo, run as `command: bash run.sh`: a YAML
  block scalar mangles their indentation. A submit `WARNING:` from `bash -n`
  shows the script as bash received it; fix it before the job runs.
- **Point `outputs:` at a directory the job creates.** Files that were already
  there in the checkout are never uploaded, and a path holding only those
  counts as `no-outputs`.
- **Write results incrementally and atomically** (temp name, then rename), so
  the periodic sync never uploads a half-written checkpoint.
- **Pass `--device cuda` explicitly and keep `REQUIRE_CUDA=1`.** Before `main`,
  the job's Python asks the CUDA driver for its cards, so any framework (or
  none) works; if the venv has torch, a real torch GPU op runs too, and a
  CPU-only torch fails the job as `gpu-preflight` rather than crawling for
  hours. Other frameworks (ONNX Runtime, JAX) can still fall back to the CPU
  silently: assert the GPU provider at the top of your own script.
- **Match the torch build to the host's driver**, which `gpuc host probe
  <host>` prints. cu128 is the safe default; a rented pod is filtered to
  CUDA >= 12.8 (`--cuda-min` to change it).
- **Start servers the job needs inside `command`.** A phase's background
  processes are stopped when it ends: one `setup` starts is gone before `main`
  runs, and whatever `main` leaves running is stopped before its cards are
  freed. On hosts without lingering user systemd (every RunPod pod) a `setsid`
  or `nohup` daemon escapes this and keeps its GPU, so do not leave one.
- **Say how long the job will take**, with `progress_command` or
  `estimated_runtime_min`. `gpuc set <jobid> --estimate N` sets an estimate on
  a job that is already queued or running.

## Submit and watch

```bash
gpuc submit job.yaml --host <host>   # any name from `gpuc host list`
gpuc status                          # every host: free cards, queue, running jobs, recent results
gpuc status <jobid> [<jobid> ...]    # exactly these jobs, one line each; one question per host
gpuc status --all                    # adds jobs only the S3 index knows (a host that lost its state)
gpuc logs <jobid>                    # the end of the log (-n N lines); from S3 when the host is gone
gpuc logs <jobid> -f                 # follow until the job ends, then exit with its outcome
gpuc wait <jobid> [<jobid> ...]      # block until every job has ended; one line each
gpuc fetch <jobid>                   # copy its outputs from the host to ./<jobid>/
gpuc ssh <host|jobid>                # a shell there (a job id lands in its workdir)
gpuc ssh <host|jobid> -- ls -la      # one command, run by a login bash; exits with its exit code
```

In `gpuc status`, a running job reads `name (job-id) phase=main 1h12m util 99%
gpu=2,3 eta 2h10m (36%)`: its phase (`setup`, `preflight`, `main`, `sync`),
how long it has run, its cards' utilization, which cards it holds, and the
time left, from its measured progress (`36%`) or only the estimate (`est`).
Queued jobs are listed in the order they will run, with `prio=` and a
projected `starts in`.

**Never fire-and-forget.** After submitting, confirm the job reaches phase
`main` and that its first log lines look right, then check back on a timer.
Do not kill a job on a wall-clock guess; `gpuc status` shows the phase,
utilization and estimate to judge from.

**Do not write a polling loop around `gpuc status`.** `gpuc wait` is that
loop, and it is the one to use whenever the next thing you do depends on how a
job turned out:

```bash
id=$(gpuc submit job.yaml --host gpubox --json | jq -r .job_id)
gpuc wait "$id" || gpuc logs "$id" -n 50     # exit 1 means it did not succeed
```

It backs off from 2s to 30s and takes several ids, so a sweep is one command.
`gpuc logs <jobid> -f` is the same wait for a single job with the log on
screen (`--follow-forever` is the stream that never ends). Both exit with the
**job's** outcome: 0 only if every job succeeded, 1 if any did not, 130 on
Ctrl-C. Neither is a background job, and killing one leaves the run alone.

**A graph of jobs** (train, then evaluate, for every seed) is a Snakefile, not
a script around `gpuc wait`: `snakemake --executor gpuc --gpuc-host <host>`
submits each Snakemake job whose rule sets `gpu=1` or more as a gpuc job and
runs rules without a `gpu` on the controller. `uv run --with
"gpu-coordinator @ git+https://github.com/brendanlong/gpu-coordinator"
snakemake ...` loads the plugin without adding it to the project. Run that
controller inside tmux, not as a background shell job, so it survives a
disconnect and keeps its log. One that dies leaves its gpuc jobs running; once
it is dead, restart it with `--unlock`, then with `--rerun-incomplete`, and it
adopts every one whose rule, params, inputs and config are unchanged instead
of submitting it again. Outputs must be in a directory the controller can see,
or in object storage; `docs/snakemake.md` in the repo has both layouts.

## Change or stop a job

`cancel`, `preempt` and `set` take several ids: one call per host, one outcome
per id.

| command | what it does |
| --- | --- |
| `gpuc cancel <jobid> ...` | SIGTERM, then SIGKILL, of each job's process tree. The final upload still runs, if the job had reached `main`. The job is not run again |
| `gpuc preempt <jobid> --priority 60` | running jobs only: stop it and queue it again under the same id. It **re-runs from the start** in the same workdir |
| `gpuc set <jobid> --priority 10 --estimate 150 --max-runtime 600` | change a submitted job **without restarting it**; any subset of the flags, all applied or none |
| `gpuc requeue <jobid> --host <host>` | run a finished or lost job again as a new job, from the spec mirrored to S3. Needs `s3_bucket` set, and re-syncs the workdir from your current directory |

- **Preempt: queue the other job first.** A preempt is refused (exit 1) unless
  a job waiting for cards would be dispatched ahead of the preempted job. At
  the *same* priority the preempted job wins the tie, so `--priority` is how
  you put it behind.
- **Set:** `--priority` is for queued jobs only, and prints the new position
  and start. `--estimate` and `--max-runtime` work on queued or running jobs;
  a running job picks them up within a minute (`--clear-estimate` and
  `--clear-max-runtime` remove them). Never preempt just to change the limit.

## When a job does not succeed

`gpuc status <jobid>` and `gpuc wait` print `failed (<reason>)`, and
`gpuc logs <jobid>` has the detail.

| reason | meaning |
| --- | --- |
| `exit N`, `setup` | the command, or `setup`, exited non-zero |
| `gpu-preflight` | no working CUDA in the job's environment |
| `sync-preflight` | an output destination is not writable: `aws` or `hf` missing, or credentials |
| `timeout` | it ran past `max_runtime_min` |
| `sync` | the final upload failed; results exist only on the host, and `gpuc fetch <jobid>` gets them |
| `no-outputs` | the output path was never written; `gpuc fetch <jobid> --path <dir>` recovers what a mistyped `outputs:` missed |
| `terminated`, `runner-died` | gpuc itself was killed or crashed on the host |
| `host-restarted` | its host kept restarting under it |
| `gpu-assert`, `needs N GPUs, host owns M` | the host lost cards the job had or needed |
| `spawn-failed`, `checkout-lost` | the host could not start the job or put its code back; `docs/usage.md` has the detail |

A job that ended for a reason of its own and *also* lost its upload keeps its
reason and lists `sync` or `no-outputs` under `problems`. A preempted job goes
straight back to `queued`, and so does a running job whose host restarts, once
gpuc is running there again.

`gpuc status` (and `gpuc wait`, once a job ends) also flags jobs:

| flag | meaning |
| --- | --- |
| `UPLOAD FAILING` | a running job's output is not reaching its destination, usually an `outputs:` path that does not exist yet. Check before the job runs for hours |
| `outputs not uploaded` | a finished job's results are still only on that host; its dispatcher retries the upload while it runs, which on a rental is until it shuts down |
| `OUTPUTS LOST` | an ephemeral host gave up on them before terminating, and only re-running the job brings them back |

**A host that cannot be asked** (ssh failed, or the provider says nothing can
run on its pod) is exit 1 with the reason from every command, and may still
hold its jobs; `gpuc wait` keeps asking for five minutes before it reads the
job's final state from the S3 mirror. **A host that is gone** (its rental
ended, or it is no longer registered on this machine) is answered from the
mirror at once, exit 0; a job the mirror has no final state for is exit 1.

## Exit codes and `--json` (read this before scripting anything)

| code | meaning |
| --- | --- |
| 0 | everything the command was asked to do worked. For `gpuc wait` and `gpuc logs -f`, the job succeeded |
| 1 | something failed: transport, provider, a refused submit, **a host that could not be asked**. Whatever did work is still reported, so read the output before retrying. For `gpuc wait` and `gpuc logs -f` it is the **job** that did not succeed |
| 2 | usage: a bad or missing flag |
| 3 | local state (`hosts.json`, `config.toml`) is unreadable, so the answer is **unknown** |
| 4 | the job or host named does not exist, decided only once every host answered. A command given several ids carries out and reports the ones it found and exits 4 for the unknown one |
| 130 | a Ctrl-C |

```bash
gpuc status --json | jq -r '.hosts[] | "\(.name) reachable=\(.reachable) running=\(.running | length)"'
gpuc status --json | jq '[.hosts[].running[] | {job_id, name, phase, elapsed_s, util}]'
```

The document is `{schema_version, hosts: [...], unhosted: [...], errors: [...]}`.
A host's `state` is `answered`, `unaskable` (a failure, with the reason in
`errors`; it may still hold its jobs) or `gone` (the rental ended: not a
failure). `unhosted` is `--all`'s list of jobs only the index knows. **Requeue
one only if `requeue` is true**: an `unaskable` host may still be running that
job, and a second copy is not recovery.

`priority` (0-99, **lower runs first**) is the field that explains queue order,
and `queued` is already in dispatch order. `starts_in_s` is when that job's
turn is expected, projected from the estimates of the jobs ahead of it; null
means "not known", never "not soon".

**Every command that has an answer takes `--json`**: stdout is one object with
`schema_version`, everything else goes to stderr, and the exit code is
unchanged by the flag. Prefer it to scraping any of the text output.

| command | the document |
| --- | --- |
| `submit`, `requeue` | The queue fields are all null when the host could not be asked again; the job is queued regardless, and `starts_unknown` is why there is no start time |
| `logs` | Not with `-f` (exit 2) |
| `wait` | `{jobs[], errors[]}`, once every job has ended. **Check each job's `error`, not its `status`**: when it is not null, `status` is only the last thing its host managed to say. Exit 1 unless every job succeeded |
| `status <jobid> ...` | `wait`'s document as things stand now. Exit 4 if an id is unknown, 1 if any other job has an `error`, else 0 however the jobs went |
| `cancel`, `preempt`, `set` | `{jobs[], errors[]}`, one entry per id. **Check `error`**: when it is set the host did not confirm the change. Read `warnings`: one may say the mirrored spec kept the old value, so a `requeue` would not carry it. Exit 4 if an id is unknown, else 1 if any `error` |
| `host quote` | Each offer's `price_usd_hr` is for the whole pod, and `offers[]` is in the order `host rent` would try them |
| `host terminate` | `checked` false means the host could not be asked, so `running`, `queued` and `outputs_pending` are empty for want of an answer |

Rules, and they are not optional:

- **Key on the JSON `running` list**, never on scraped text and never on the
  exit code alone.
- **Order a queue by `priority`**, never by `eta` or `estimated_runtime_min`,
  which say how long a job takes, not when it is taken.
- **Exit 3 means "unknown", never "nothing is running".** Stop and say so. The
  same goes for a non-empty top-level `errors`, and for `"reachable": false`
  on the host you care about.
- A command that failed still prints a document: `{schema_version, error,
  exit_code}`. `error` (singular) means it did not do what you asked; `errors`
  (plural) is trouble it survived.
- A job's `util` is the host's own nvidia-smi sampler; a pod's `provider_util`
  is the provider's reading for the whole pod. Do not compare them. `util_mean` is
  the average over the whole of `main` (over `util_samples` 30 s samples), and
  survives the job: `gpuc status --recent 20` prints it per finished job,
  which is the evidence for whether a job would use a second card.
- Ignore keys you do not recognise; more will be added.

## Rentals (RunPod and Vast.ai)

```bash
gpuc host quote --provider runpod --gpu A40 --max-price 0.60    # the offers a rent would try, cheapest
                                                                # first, with prices; rents nothing
gpuc host rent --provider runpod --gpu A40 --max-price 0.60     # prints the host name to submit to
gpuc host rent --provider vast --gpu "RTX 4090" --max-price 0.50 --min-inet-down 500 --min-reliability 0.98
gpuc pods                            # every pod we own at every provider: cost, age, util, host name
gpuc host terminate <host>           # end one now; refuses unless the host says it is idle
gpuc host set <host> --idle-min 0    # or: let it finish its queue, then end itself
```

**Renting**

- `--provider runpod` needs `RUNPOD_API_KEY`, `--provider vast` needs
  `VAST_API_KEY`. Only the key a pod was rented with can see or end it (a
  Vast team key and a personal key see different instances), so use the same
  key in every shell that runs `gpuc` against those hosts; under another key
  `status` reports the host with "another account's key" and
  `host terminate` refuses it.
- `--gpu` takes one or more names, comma-separated (`"A40,RTX 4090"`), and
  the cheapest match is rented. `--max-price` caps the pod's hourly price and
  `--max-price-per-gpu` each card's.
- Rent with a `--gpu-count` that fits the spec's `gpus:`; submit checks it
  only once the pod is billing.
- `--cloud secure` is RunPod's secure cloud or a Vast datacenter host, and
  the default on both; `--cloud community` (or `any`) opts into cheaper, less
  reliable machines. `gpuc host quote` shows each offer's tier and location.
- Vast is cheaper and its machines vary: hold its offers to
  `--min-inet-down`/`--min-inet-up` (Mb/s), `--min-reliability` (0-1),
  `--min-gpu-ram` (GB), `--min-disk-bw` (MB/s), `--min-tflops` and
  `--country US,CA`, all of which only Vast can search by (on RunPod they are
  a usage error).
- Provisioning to a registered host is about a minute. A pod that fails
  before it proves healthy is terminated and the next offer tried, cheapest
  first, inside one 15-minute ceiling for the whole attempt.
- `host rent` refuses (exit 1) while a registered rental that matches the
  request is free, and names it with how long until it idles out: submit to
  that one instead. `--force` rents another anyway, which is right when you
  want several at once. Matching rentals that are busy are listed and do not
  stop the rent. Local and ssh hosts are not compared, and nor are pods
  registered only on another machine (`gpuc pods` lists those).
- `gpuc host add <name> --pod <pod-id>` adopts a pod this machine did not
  create, adding this machine's ssh key to a Vast instance first.

**While it runs**

- The pod terminates itself 15 minutes after its queue empties (`--idle-min`),
  draining its uploads first, so submit right after renting. There is **no
  overall pod lifetime**; per-job `max_runtime_min` is the cap.
- **Nothing on this machine watches a pod after it is set up, or ends one on
  its own.** A pod whose dispatcher dies never idles out and bills until a
  person ends it: `gpuc pods` shows every pod with our prefix, its hourly cost
  and its heartbeat. No heartbeat does not prove a dead dispatcher: a pod
  registered only on another machine, or still being set up, shows none too.
- A rental's disk goes with it. It refuses outputs with no `s3` or `hf`
  destination at submit.
- A rental, rented or adopted with `--pod`, never gets your AWS keys
  (`host list` marks it `untrusted`): a job's `AWS_*` secrets arrive as keys
  that last 36 hours from submit and can only read and write its own S3
  outputs and logs. A job that reads other S3 data with them, or may run
  longer, needs `host rent --trusted` (or `host add --pod --trusted`). A job
  with `s3` outputs must list the AWS keys in `secrets:` there; nothing falls
  back to the host's. A submit that fails mentioning `sts:GetFederationToken`
  means the user's IAM user lacks that permission (`docs/setup.md`,
  "Credentials for jobs"); ask them rather than renting `--trusted` on your
  own.

**Ending one**

- Renting by mistake is cheap to undo: `gpuc host terminate <host>` ends a
  fresh rental with nothing queued, no `--force` needed.
- `gpuc host terminate <host|pod-id>` ends a rental now and forgets it here.
  **Without `--force` the host has to say it is idle**: work in flight, a host
  that did not answer, and a pod registered nowhere here are all exit 1,
  naming what it found. `--force` asks nothing, which is how you end a pod
  whose dispatcher is dead. To let the pod finish instead, `gpuc host set
  <host> --idle-min 0`. **Do not `--force` past a refusal on your own**: ask
  the user; those jobs are not yours to discard.
- A rental that ended itself is forgotten when it is found: `status` and `host
  bootstrap --all` drop the registry entry and say so. A pod that is merely
  stopped is `UNASKABLE`, exit 1, and stays until `gpuc host terminate <name>`
  ends it or `gpuc host remove <name>` forgets it and leaves it billing.
- Only act on pods named `gpuc-*`. Others belong to other people.

## Housekeeping

- **Workdirs clean themselves up.** A host sweeps finished jobs' workdirs a
  day after they end (`gpuc host set <host> --workdir-days N` changes it).
  Logs, state and specs are never swept, and `gpuc requeue` runs a job again
  as a new job, from the mirrored spec and the code in your current directory. The sweep refuses a job
  whose spec says `cleanup: never` and one whose `outputs:` have not reached
  S3 or HF; `gpuc status` names them.
- **`gpuc fetch <job-id>`** copies a job's `outputs:` (less what came with the
  checkout) from its workdir to `./<job-id>/`, running or finished. It is the
  way out of `failed: sync`, and `--path <dir>` recovers what a mistyped
  `outputs:` missed. `--list` shows what it would copy.
- **`gpuc clean --host <host> --all-finished`** does that sweep now, at any
  age. `--only <job-id>[,<job-id>]` does it for named jobs only. Add `--purge`
  for whole job dirs, which only removes jobs whose log, state and outputs are
  confirmed mirrored (`--force` deletes a job's only copy).
- **`gpuc host clean <host> --uv-cache --hf-cache`** prunes the host's caches
  without losing anything a job would need again. `--data <name>` deletes
  from its data directory, which nothing else ever does.
- **After a host restarts with its `$HOME` wiped** (`dispatcher DOWN`, or ssh
  failing outright): re-copy the SSH key if needed, then `gpuc host bootstrap
  <host>`, then `gpuc status --host <host> --all` and `gpuc requeue` whatever
  was in flight. A host with a `--persistent-root` keeps its queue, and
  queues the jobs that were running again itself. `--scratch-dir` keeps
  workdirs off a slow persistent root; such a host refuses kept outputs.
- **`STANDING DOWN`** in a dispatcher log or a job's log means another machine
  took that queue over and requeued the job there.

Full reference in the repo: `README.md`, `docs/setup.md` (install, hosts,
credentials), `docs/usage.md` (jobs, rentals, failure reasons),
`docs/snakemake.md` (workflows), `docs/ARCHITECTURE.md` (the contract).
