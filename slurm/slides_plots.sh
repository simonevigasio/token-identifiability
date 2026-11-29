#!/usr/bin/env bash
# Presentation figures for the time-independent (share-time) probe. From the repository root:
#
#   srun --mem=8G --cpus-per-task=2 --time=00:15:00 bash slurm/slides_plots.sh [options]
#
# Needs results/elf-b-xsum_share-time_multidoc_vocab/selection.json and the per-point runs
# results/elf-b-xsum_{t0,t0.1,...,t0.9,decoder}_multidoc_vocab/selection.json.
# Output: figures/slides_share-time/ (PDF + PNG + numbers.csv + README.txt).
# Options are passed to scripts/slides_share_time.py, e.g. --metric all, --font-dir fonts.
set -euo pipefail
source "$(dirname "$0")/common.sh"
in_container python scripts/slides_share_time.py "$@"
