#!/usr/bin/env bash
# Weight-geometry analysis groups. Usage: bash run_analysis.sh <group> <gpu>   (from repo root)
#   g10 / g25: all arms at the same step (principal overlaps, no spectra)
#   g50:       main arms at step 50, plus SFT at step 10 (displacement-matched to RL at step 50)
#   big50:     4x-batch arms at step 50, with the small-batch arms at step 50 for reference
#   g100:      main arms at step 100, with spectra on layers 0, 20, 41
#   match:     displacement-matched trio (RL@50 true / shuffled, SFT@10) with spectra
#   lr10 / lr50: learning-rate sweep at one step, so the null is checked at displacements
#              an order of magnitude apart
[ -n "${RL_ENV_SCRIPT:-}" ] && source "$RL_ENV_SCRIPT"
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results logs/analysis

main_arms() {
    local step=$1
    echo "true_seed0@$step,true_seed1@$step,shuffled_seed0@$step,shuffled_seed1@$step,sft_seed0@$step,sft_seed1@$step"
}
big_arms() {
    local step=$1
    echo "bigbatch_true_seed0@$step,bigbatch_true_seed1@$step,bigbatch_shuffled_seed0@$step"
}

case "$1" in
    g10)   SNAPS="$(main_arms 10),$(big_arms 10)"; EXTRA=(--principal) ;;
    g25)   SNAPS="$(main_arms 25),$(big_arms 25)"; EXTRA=(--principal) ;;
    g50)   SNAPS="$(main_arms 50),sft_seed0@10,sft_seed1@10"; EXTRA=(--principal) ;;
    big50) SNAPS="$(big_arms 50),true_seed0@50,shuffled_seed0@50"; EXTRA=(--principal) ;;
    g100)  SNAPS="$(main_arms 100)"; EXTRA=(--principal --spectral-layers 0,20,41) ;;
    match) SNAPS="true_seed0@50,shuffled_seed0@50,sft_seed0@10"; EXTRA=(--spectral-layers 0,13,20,30,41) ;;
    lr10)  SNAPS="true_seed0@10,true_seed1@10,shuffled_seed0@10,shuffled_seed1@10,lr3e6_true_seed0@10,lr3e6_true_seed1@10,lr3e6_shuffled_seed0@10,lr1e5_true_seed0@10,lr1e5_shuffled_seed0@10"; EXTRA=(--principal) ;;
    lr50)  SNAPS="true_seed0@50,true_seed1@50,shuffled_seed0@50,shuffled_seed1@50,lr3e6_true_seed0@50,lr3e6_true_seed1@50,lr3e6_shuffled_seed0@50"; EXTRA=(--principal) ;;
    *) echo "unknown group $1"; exit 1 ;;
esac

CUDA_VISIBLE_DEVICES=$2 python analyze_geometry.py --snapshots "$SNAPS" --tag "$1" --device cuda "${EXTRA[@]}" \
    > "logs/analysis/$1.log" 2>&1
