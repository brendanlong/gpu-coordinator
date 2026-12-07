# Setup

Installing `gpuc` and giving it somewhere to run jobs. Running them is
[usage.md](usage.md). Every command takes `--help` for its full list of flags.

## Install

You need Python 3.11+, [uv](https://docs.astral.sh/uv/), and `ssh` and `rsync`
on the PATH.

```sh
uv tool install "git+https://github.com/brendanlong/gpu-coordinator@main"
gpuc version
```

`gpuc --help` lists the commands. `gpuc skill` prints a guide for AI agents,
and `gpuc skill --install` writes it into the current project as a Claude Code
skill.

## Add a host

There are three kinds of host. Pick whichever you have.

### This machine

```sh
gpuc host add local     # the name is yours to choose
gpuc host list          # what is registered, with each host's cards
```

The host gets every card nvidia-smi reports unless `--gpus` says otherwise.

### A machine you reach over SSH

The machine needs `ssh`, `rsync`, outbound HTTPS and the NVIDIA driver. No
sudo, and nothing to install by hand.

```sh
gpuc host add gpubox --ssh me@gpubox
```

`host add` records the address, writes the host's config, and bootstraps it:
installs uv, Python and gpuc under your home directory there and checks the
driver, disk, and downloads from GitHub, PyPI and Hugging Face. A host already
on this build is not bootstrapped again.

- **gpuc does not read `~/.ssh/config`.** Give the real `user@hostname`,
  `--port` if it is not 22, and `ssh_key` in the
  [config file](#configuration) if your default key is not the one that gets
  in.
- **If the bootstrap fails** the host stays registered. Fix what it names and
  run `gpuc host bootstrap gpubox`. `gpuc host probe gpubox` shows what the
  host has without changing it.
- **A host that cannot reach GitHub, PyPI or Hugging Face on purpose** is
  checked against URLs it can reach:
  `--health-args "--download-url URL1 --download-url URL2"`, on every
  `host add` and `host bootstrap` of it.
- **A host already set up from another of your machines** is adopted with its
  config and queue as they are, and brought to this machine's gpuc build. Give
  the same `--persistent-root` or `--gpuc-home` the first machine used, if any
  (`gpuc host list --json` there), or you will get a second, empty queue.

**On a box you share with other people**, say which cards are yours. By
default a host uses every card it has.

```sh
gpuc host add gpubox --ssh me@gpubox --gpus 2,3               # only cards 2 and 3
gpuc host set gpubox --shared-gpus 4,5                        # may borrow 4 and 5 when idle
gpuc host probe gpubox --all-gpus                             # what the box has, once it is added
```

Cards can be named by nvidia-smi index or UUID. Shared cards are only used by
jobs that ask for them ([usage.md](usage.md#shared-gpus)).

### A rental (RunPod or Vast.ai)

`gpuc host rent` rents a pod, sets it up and registers it as a host, and the
pod shuts itself down once its queue has been empty for 15 minutes.

```sh
export RUNPOD_API_KEY=...         # or VAST_API_KEY for --provider vast
gpuc host rent --provider runpod --gpu A40 --max-price 0.60
gpuc submit job.yaml --host <the name it printed>
```

The pod bills from the moment it is rented, so have the job ready to submit.
`gpuc host quote` with the same flags shows what it would cost and rents
nothing, `gpuc pods` lists what is billing, and `gpuc host terminate <name>`
ends one now. Choosing GPUs, the floors that keep slow Vast machines out, and
renting more than one are in [usage.md](usage.md#rentals). Vast.ai is cheaper
and its machines vary more.

- **SSH keys.** Your `ssh_key`'s public half is added to the RunPod account
  the first time, and to each Vast instance as it is rented.
- **Use the same API key everywhere.** Only the key a pod was rented with can
  see or end it. A Vast team's API key (made in the team's context) rents on
  the team's credit, and every machine and shell driving those instances
  needs that same `VAST_API_KEY`. Under another key, `status` reports such a
  host with an error saying so and `host terminate` refuses it.
- **Driving a pod another of your machines rented.** `gpuc pods` lists them,
  and `gpuc host add <name> --pod <pod-id>` adopts one. Adopting a Vast
  instance adds this machine's key to it first; a RunPod pod takes only the
  keys the account had when it started, so add yours there before renting.

## Configuration

gpuc works with no config file. To write a commented one to
`~/.config/gpu-coordinator/config.toml`:

```sh
gpuc config init
gpuc config show     # the settings in effect
```

| key | default | meaning |
| --- | --- | --- |
| `s3_bucket` | unset | an S3 bucket gpuc mirrors job specs, logs and state to, so you can read a job's log and resubmit it after its host is gone. Strongly recommended with rentals |
| `ssh_key` | unset | the private key used to reach hosts |
| `image` | each provider's own | the image every rental gets; RunPod's default is a PyTorch image, Vast's its base image |
| `disk_gb` | `50` | the default pod disk for rentals |
| `runpod_pod_prefix` | `"gpuc-"` | gpuc only ever touches rentals whose name starts with this, at every provider |

This machine reaches the bucket with your usual AWS credentials (environment,
`~/.aws/credentials`, or an instance role). Rentals get mirrored to it
automatically, and so does any host added after `s3_bucket` is set. For a host
added before, run `gpuc host set <host> --s3-prefix s3://<bucket>/gpuc/<host>`.

## Credentials for jobs

A job gets secrets by naming them in its spec; their values are read from your
shell when you submit:

```yaml
secrets: [AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, HF_TOKEN, WANDB_API_KEY]
```

Uploading outputs to S3, and a host mirroring logs to your bucket, need the two
AWS keys; uploading to Hugging Face needs `HF_TOKEN`. Secrets are stored on the
host in a file only you can read, and deleted when the job is done.

A rental is someone else's machine, so one you rent is never sent your AWS keys. It
gets temporary keys instead, made from yours at submit, which last 36 hours
and can only read and write where the job uploads. For that, your IAM user
needs permission to make them, once:

```json
{
  "Effect": "Allow",
  "Action": "sts:GetFederationToken",
  "Resource": "arn:aws:sts::<account-id>:federated-user/gpuc-*"
}
```

- **Your own keys must be the IAM user's long-term keys**, not temporary ones
  from SSO or a role. The temporary keys can do no more than the user can, so
  an IAM user that can only reach your buckets keeps them that way.
- **A job on a rental that reads other data from S3**, or may still be
  uploading 36 hours after it was submitted (time in the queue counts), or
  uses a bucket encrypted with your own KMS key, needs a rental you
  trust with your own keys: `gpuc host rent --trusted`, or
  `gpuc host add <name> --pod <id> --trusted` for one already rented.
- **Each machine decides trust for itself**, and a rental is untrusted unless
  that machine said otherwise. Re-adding a host keeps what was decided unless
  `--trusted` or `--untrusted` changes it. `gpuc host list` marks untrusted
  hosts.
- **Every machine that drives an untrusted rental needs the same
  `s3_bucket`**: its keys only reach the mirror location that bucket gives it.

## The web dashboard

An optional page showing the same thing as `gpuc status`, with buttons to
cancel, preempt and reprioritize jobs.

```sh
gpuc web set-password
gpuc web serve                      # http://127.0.0.1:8646/
```

It has no TLS: only use `--bind 0.0.0.0` on a VPN or behind a proxy.
`gpuc web serve --install` writes a systemd user service for it (not enabled;
the command prints how).

Browsers offer to install the page as an app only over HTTPS or on localhost,
so from another machine that means a proxy that adds TLS.

## Upgrading

```sh
uv tool upgrade gpu-coordinator
gpuc host bootstrap --all     # optional: gpuc submit does this per host as needed
```

Upgrading never disturbs running jobs.

## Removing a host

```sh
gpuc host remove <name>       # forget it here; nothing on the host changes
gpuc host terminate <name>    # a rental: end the pod now, then forget it
```

To clear gpuc off a host entirely, remove `~/.gpuc` there while nothing is
running.

## Hosts that lose `$HOME` on restart

Container-based hosts (a Kubernetes pod, most cloud notebooks) often wipe
`$HOME` when they restart, taking gpuc and its queue with them. If the host has
a persistent volume, keep gpuc's state there:

```sh
gpuc host add gpubox --ssh me@gpubox --persistent-root /mnt/data/$USER
```

After a restart, `gpuc host bootstrap <host>` reinstalls gpuc. With a
persistent root the queue then carries on, and the jobs that were running are
queued again and restart from the beginning. Without one, `gpuc status --host
<host> --all` lists what was there and, run from the project's directory,
`gpuc requeue <job-id>` resubmits each (this needs `s3_bucket`).

If the persistent volume is slow or small, keep jobs' workdirs (checkouts and
venvs) on local disk instead; the queue stays on the persistent root:

```sh
gpuc host set gpubox --scratch-dir '~/gpuc-scratch' --cache-dir '' && gpuc host bootstrap gpubox
```

Such a host refuses outputs with no `s3` or `hf` destination, since a restart
may wipe them.
