#!/usr/bin/env bash
# Run on the DAS6 login node in a permitted GPU window. sbatch owns GPU work.
set -eo pipefail
source "$HOME/nbhagat-workspace-env.sh"
conda activate zerowam
cd "${ZERO_WAM_ROOT:?}"
set -u
campaign="${1:-experiments/stages/17_unseen_multiseed/200m}"
python -u experiments/diagnostics/diagnose_object_scale.py --campaign "$campaign" --retry-one
# Collect periodically even if the SSH session is detached. Never resubmit automatically.
for tick in {1..16}; do
    sleep 1800
    python -u experiments/diagnostics/diagnose_object_scale.py --campaign "$campaign"
done
python experiments/scripts/noiseicl.py report --directory "$campaign"
