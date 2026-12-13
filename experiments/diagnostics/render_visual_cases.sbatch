#!/usr/bin/env bash
#SBATCH --job-name=visual_review
#SBATCH --partition=defq
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=visual_review_%j.log
set -eo pipefail
source "$HOME/nbhagat-workspace-env.sh"
cd "${ZERO_WAM_ROOT:?}"
source experiments/scripts/clusters/das6.sh
activate_experiment_environment zerowam
export PYTHONPATH="$ZERO_WAM_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
exec python -u experiments/diagnostics/render_visual_cases.py "$@"
