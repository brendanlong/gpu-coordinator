# <img src="gpuc/control/web/static/logo.svg" alt="" width="36" height="36" align="top"> gpu-coordinator

`gpuc` is a job queue for GPUs, for one person with a few machines. You give
it a command and a number of GPUs. It copies your working directory to a host,
runs the job when cards are free, uploads the results as it goes, and tells
you how it went. It needs no sudo and no server: each host keeps its own queue
under your home directory.

A host is one of three things, and you submit to all of them the same way:

- **local**: this machine,
- **ssh**: a machine you reach over SSH, such as a shared box where only some
  of the GPUs are yours,
- **rental**: a RunPod pod or Vast.ai instance, rented with one command, that
  shuts itself down once its queue is empty.

A project by [Brendan Long](https://www.brendanlong.com/pages/about-me.html).
The announcement post is
[on brendanlong.com](https://www.brendanlong.com/gpuc-a-single-user-gpu-queue-that-doesnt-require-sudo.html)
and [on LessWrong](https://www.lesswrong.com/posts/PPzBbskPM2Baz7CL8/gpuc-a-single-user-gpu-queue-that-doesn-t-require-sudo).

![A terminal session: cat job.yaml shows a short spec; gpuc submit sends it
to the host workstation, which starts it at once; a second submit queues
eval-checkpoints behind it; gpuc status prints the card, the running job with
its estimated finish, the queued job with its priority and projected start, and
the job that finished before them; gpuc logs -f streams the training output as
it is written; and a last gpuc status has the running job at 100% utilization
and 27% done.](docs/media/cli.gif)

The same recording as text, to copy from:
[asciinema.org/a/3bETlDzct33gdewq](https://asciinema.org/a/3bETlDzct33gdewq).

## Quick start

A job is a short YAML file in the project it runs:

```yaml
# job.yaml
name: train-small
setup: uv sync
command: uv run python train.py --out results
gpus: 1
secrets: [AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY]    # read from your shell at submit
outputs:
  - path: results
    s3: s3://my-bucket/runs/{job_id}
```

```sh
uv tool install "git+https://github.com/brendanlong/gpu-coordinator@main"
gpuc host add local                  # register this machine and its GPUs
gpuc submit job.yaml --host local    # queue the current directory as a job
gpuc status                          # hosts, queues, running jobs, recent results
gpuc logs <job-id> -f                # follow the log; exits when the job does
gpuc wait <job-id> [<job-id> ...]    # or block until jobs end, with no log
```

To run it on a rented GPU instead:

```sh
export RUNPOD_API_KEY=...
gpuc host rent --provider runpod --gpu A40 --max-price 0.60    # prints the new host's name
gpuc submit job.yaml --host <that name>
```

A rental is never sent your own AWS keys, so S3 outputs there need one IAM
permission first: see [credentials for jobs](docs/setup.md#credentials-for-jobs).

## How it works

- **Each host owns its queue.** A small dispatcher (Python standard library
  only) runs on the host out of `~/.gpuc` and decides what runs on which card.
  `gpuc` asks it over ssh and prints what it says, so any of your machines can
  drive any host, and they all see the same queue.
- **Nothing runs in the background on your machine**, apart from the optional
  dashboard. Close the laptop and the job carries on.
- **Your working tree is the job's code**, uncommitted and untracked files
  included.
- **Outputs are uploaded while the job runs**, to S3 or Hugging Face, or left
  on the host for `gpuc fetch` to copy back.
- **S3 is an optional mirror, never the queue.** With `s3_bucket` set, job
  specs, logs and state are copied there, so you can read a job's log and
  resubmit it (`gpuc requeue`) after its host is gone.
- **A rental bills until it stops.** It ends itself once its queue has been
  idle for a while. `gpuc pods` shows what is still billing, and
  `gpuc host terminate` ends one now.

## The dashboard

`gpuc web set-password`, then `gpuc web serve`, puts every host on one page at
http://127.0.0.1:8646/ behind that password: the cards and what each is doing,
the queue in dispatch order, and buttons for logs, priority, estimate, limit,
preempt and cancel. It shows what the hosts say, and nothing the CLI could not
tell you.

![The gpuc dashboard listing three hosts. desktop (local) has one RTX 4090
running a fine-tune at 96% utilization. lab (ssh) has two A40s running a grid
search, a third card marked shared and in use by somebody else, two jobs queued
with their priorities and projected starts, and one that failed. a100-burst
(rental) is a RunPod pod billing $1.64 an hour for a job across both of its
A100s. A running job's row carries Logs, Estimate, Limit, Preempt and Cancel; a
queued one carries its priority and Set priority, and no Preempt.](docs/media/web-dashboard.png)

A job's log opens in a panel over the list, and with `follow` ticked the page
re-fetches its tail as the host writes it:

![The log panel open over the host list, showing a running job's log: uv sync
in the setup phase, the GPU and S3 checks that run before the job's main phase,
then training steps and a checkpoint upload to S3.](docs/media/web-logs.png)

## AI agents

`gpuc skill` prints a self-contained guide for an agent running jobs with this
build, and `gpuc skill --install` writes it into the current project as a
Claude Code skill. Every command that reports something takes `--json`, and
the exit codes are listed in `gpuc --help`.

## Documentation

| | |
| --- | --- |
| [`docs/setup.md`](docs/setup.md) | install, adding hosts (local, SSH, RunPod, Vast.ai), config, credentials, upgrading |
| [`docs/usage.md`](docs/usage.md) | writing and submitting jobs, reading `gpuc status`, outputs, the queue, rentals, cleanup, scripting, failures |
| [`job.example.yaml`](job.example.yaml) | a commented job spec with every field |
| [`docs/snakemake.md`](docs/snakemake.md) | `snakemake --executor gpuc`: a workflow of many jobs, each GPU job a gpuc job |
| [`skills/gpuc/SKILL.md`](skills/gpuc/SKILL.md) | the guide `gpuc skill` prints |
| [`docs/SPEC.md`](docs/SPEC.md) | the goals and non-goals every change is checked against |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | the contract: on-host state, dispatcher and runner behaviour, transport, provisioning rules, testing rules |

`gpuc --help` lists the commands, and `--help` on any of them lists its flags
and defaults.
