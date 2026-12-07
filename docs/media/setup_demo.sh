#!/usr/bin/env bash
# Builds $GPUC_DEMO for `record_cli.sh`: a scratch registry, a local host with its
# own gpuc home, a project with the two specs `demo.sh` submits, and one
# finished job so `gpuc status` has a `done` line. Needs a GPU: this machine's,
# or with GPUC_DEMO_SSH=user@host (and GPUC_DEMO_PORT) that machine's, where the
# host's gpuc home is ~/gpuc-demo.
#
# The gpuc it puts on PATH is this checkout's, so the recording shows the code
# in the tree and bootstrap ships it. Rerunning cancels the last run's jobs
# and starts over.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
DEMO=${GPUC_DEMO:-$HOME/gpuc-demo}

if [ -e "$DEMO" ]; then
  if [ ! -f "$DEMO/env.sh" ]; then
    echo "$DEMO exists and is not a demo this script built; set GPUC_DEMO elsewhere" >&2
    exit 1
  fi
  # shellcheck disable=SC1091
  source "$DEMO/env.sh"
  gpuc status --host workstation --json 2>/dev/null | python3 -c '
import json, sys
for h in json.load(sys.stdin)["hosts"]:
    for j in h["running"] + h["queued"]:
        print(j["job_id"])
' | xargs -r gpuc cancel || true
  if [ -n "${GPUC_DEMO_SSH:-}" ]; then
    gpuc ssh workstation -- 'rm -rf "$HOME/gpuc-demo"' || true
  fi
  rm -rf "$DEMO"
fi
mkdir -p "$DEMO/project"
(cd "$REPO" && uv sync --frozen -q)

cat >"$DEMO/env.sh" <<EOF
export GPUC_CONFIG_DIR="$DEMO/config"
export XDG_DATA_HOME="$DEMO/data"
export PATH="$REPO/.venv/bin:\$PATH"
EOF
# shellcheck disable=SC1091
source "$DEMO/env.sh"

cd "$DEMO/project"
cat >pyproject.toml <<'EOF'
[project]
name = "demo"
version = "0"
requires-python = ">=3.11"
dependencies = ["torch"]
EOF

# The job has to keep the card busy, with no sleep in its loop, or `gpuc
# status` reports low utilization and the recording looks like an idle GPU.
cat >train.py <<'EOF'
import math
import sys
from pathlib import Path

import torch

STEPS, TAG = int(sys.argv[1]), sys.argv[2]
Path("results").mkdir(exist_ok=True)
w = torch.randn(2048, 2048, device="cuda")
x = torch.randn(2048, 2048, device="cuda")
for step in range(1, STEPS + 1):
    for _ in range(250):
        x = torch.tanh(x @ w) * 0.5
    torch.cuda.synchronize()
    loss = 0.2 + 2.3 * math.exp(-step / 70)
    print(f"[{TAG}] step {step}/{STEPS} loss {loss:.4f}", flush=True)
    Path("results/progress.txt").write_text(f"{step / STEPS:.3f}\n")
EOF

spec() {
  cat <<EOF
name: $1
command: uv run --no-sync python train.py $2 $3
setup: uv sync --frozen
gpus: 1
priority: $4
estimated_runtime_min: $5
progress_command: "tail -1 results/progress.txt"
progress_interval_s: 5
EOF
}
spec sft-qwen3-4b 300 sft 50 2 >job.yaml
spec eval-checkpoints 60 eval 30 1 >eval.yaml
spec sft-qwen3-4b-lr1e5 20 sft 50 1 >seed.yaml
printf 'results/\n.venv/\n' >.gitignore
uv lock -q
git init -q
git add -A
git commit -qm demo

gpuc config init >/dev/null
# One card, so the second job queues behind the first instead of starting
# beside it. Its dispatcher knows nothing of any other on this machine, so pick
# a card nobody else is using: GPUC_DEMO_GPU, default 0.
if [ -n "${GPUC_DEMO_SSH:-}" ]; then
  where=(--ssh "$GPUC_DEMO_SSH" --port "${GPUC_DEMO_PORT:-22}" --gpuc-home '$HOME/gpuc-demo')
else
  where=(--gpuc-home "$DEMO/gpuc-home")
fi
gpuc host add workstation "${where[@]}" --gpus "${GPUC_DEMO_GPU:-0}"
gpuc host bootstrap workstation
seed=$(gpuc submit seed.yaml --host workstation --json | python3 -c 'import json, sys; print(json.load(sys.stdin)["job_id"])')
gpuc wait "$seed"
