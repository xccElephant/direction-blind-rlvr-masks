#!/usr/bin/env bash
# Second wave controls:
#   * SFT positive control (signal-dominated update), same snapshot schedule as the main arms;
#   * 4x-batch GRPO, to test whether noise dominance is a small-batch effect.
#     25 big-batch steps see as many sequences as 100 small-batch steps.
# Fourth wave (review round 1):
#   * lr 1e-5, true and shuffled rewards, two seeds each: 10x the displacement, which puts
#     the runs in the displacement range of the public RL checkpoints;
#   * extra seeds of the lr 1e-6 arms (50 steps) for seed-level confidence intervals.
# Usage: bash launch_controls.sh <run-name> <gpu>   (run from repo root)
[ -n "${RL_ENV_SCRIPT:-}" ] && source "$RL_ENV_SCRIPT"
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

DELTA_ROOT="${RL_DELTA_ROOT:-deltas/minicpm5_2b}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

launch() {
    local gpu=$1 name=$2
    shift 2
    CUDA_VISIBLE_DEVICES=$gpu setsid nohup python "$@" \
        --out "logs/${name}.json" --delta-dir "$DELTA_ROOT/$name" \
        > "logs/${name}.log" 2>&1 < /dev/null &
    disown
    echo "launched $name on GPU $gpu (pid $!)"
}

SFT_ARGS=(--beta2 0.999 --lr 1e-6 --steps 100 --prompts-per-step 6 --group-size 8
          --micro-batch 4 --eval-every 10 --save-delta-steps 10,25,50,100)
BIG_BATCH=(--beta2 0.999 --lr 1e-6 --steps 50 --prompts-per-step 24 --group-size 8
           --max-new-tokens 576 --micro-batch 4 --eval-every 5 --save-delta-steps 10,25,50)
HUGE_BATCH=(--beta2 0.999 --lr 1e-6 --steps 25 --prompts-per-step 48 --group-size 8
            --max-new-tokens 576 --micro-batch 4 --eval-every 5 --save-delta-steps 5,13,25)
# Batch points for the scaling check. 48 prompts per step is HUGE_BATCH above; 96 uses
# --gen-chunk so one generate call for 96 x 8 sequences fits comfortably in GPU memory.
# Chunking only splits the rollout loop; the optimizer step still sees all 96 prompts.
MEGA_BATCH=(--beta2 0.999 --lr 1e-6 --steps 13 --prompts-per-step 96 --group-size 8
            --max-new-tokens 576 --micro-batch 4 --gen-chunk 24 --eval-every 5
            --save-delta-steps 3,7,13)
HIGH_LR=(--beta2 0.999 --lr 1e-5 --steps 50 --prompts-per-step 6 --group-size 8
         --max-new-tokens 576 --micro-batch 4 --eval-every 10 --save-delta-steps 10,25,50)
MID_LR=(--beta2 0.999 --lr 3e-6 --steps 50 --prompts-per-step 6 --group-size 8
        --max-new-tokens 576 --micro-batch 4 --eval-every 10 --save-delta-steps 10,25,50)
EXTRA_SEED=(--beta2 0.999 --lr 1e-6 --steps 50 --prompts-per-step 6 --group-size 8
            --max-new-tokens 576 --micro-batch 4 --eval-every 10 --save-delta-steps 10,25,50)

case "$1" in
    sft_seed0)              launch "$2" sft_seed0 sft_control.py "${SFT_ARGS[@]}" --seed 0 ;;
    sft_seed1)              launch "$2" sft_seed1 sft_control.py "${SFT_ARGS[@]}" --seed 1 ;;
    bigbatch_true_seed0)    launch "$2" bigbatch_true_seed0 grpo_shuffled.py "${BIG_BATCH[@]}" --seed 0 ;;
    bigbatch_true_seed1)    launch "$2" bigbatch_true_seed1 grpo_shuffled.py "${BIG_BATCH[@]}" --seed 1 ;;
    bigbatch_shuffled_seed0) launch "$2" bigbatch_shuffled_seed0 grpo_shuffled.py "${BIG_BATCH[@]}" --seed 0 --shuffle-rewards ;;
    hugebatch_true_seed0)   launch "$2" hugebatch_true_seed0 grpo_shuffled.py "${HUGE_BATCH[@]}" --seed 0 ;;
    hugebatch_true_seed1)   launch "$2" hugebatch_true_seed1 grpo_shuffled.py "${HUGE_BATCH[@]}" --seed 1 ;;
    hugebatch_shuffled_seed0) launch "$2" hugebatch_shuffled_seed0 grpo_shuffled.py "${HUGE_BATCH[@]}" --seed 0 --shuffle-rewards ;;
    megabatch_true_seed0)   launch "$2" megabatch_true_seed0 grpo_shuffled.py "${MEGA_BATCH[@]}" --seed 0 ;;
    megabatch_true_seed1)   launch "$2" megabatch_true_seed1 grpo_shuffled.py "${MEGA_BATCH[@]}" --seed 1 ;;
    megabatch_shuffled_seed0) launch "$2" megabatch_shuffled_seed0 grpo_shuffled.py "${MEGA_BATCH[@]}" --seed 0 --shuffle-rewards ;;
    bigbatch_shuffled_seed1) launch "$2" bigbatch_shuffled_seed1 grpo_shuffled.py "${BIG_BATCH[@]}" --seed 1 --shuffle-rewards ;;
    lr1e5_true_seed0)       launch "$2" lr1e5_true_seed0 grpo_shuffled.py "${HIGH_LR[@]}" --seed 0 ;;
    lr1e5_true_seed1)       launch "$2" lr1e5_true_seed1 grpo_shuffled.py "${HIGH_LR[@]}" --seed 1 ;;
    lr1e5_shuffled_seed0)   launch "$2" lr1e5_shuffled_seed0 grpo_shuffled.py "${HIGH_LR[@]}" --seed 0 --shuffle-rewards ;;
    lr1e5_shuffled_seed1)   launch "$2" lr1e5_shuffled_seed1 grpo_shuffled.py "${HIGH_LR[@]}" --seed 1 --shuffle-rewards ;;
    lr3e6_true_seed0)       launch "$2" lr3e6_true_seed0 grpo_shuffled.py "${MID_LR[@]}" --seed 0 ;;
    lr3e6_true_seed1)       launch "$2" lr3e6_true_seed1 grpo_shuffled.py "${MID_LR[@]}" --seed 1 ;;
    lr3e6_shuffled_seed0)   launch "$2" lr3e6_shuffled_seed0 grpo_shuffled.py "${MID_LR[@]}" --seed 0 --shuffle-rewards ;;
    lr3e6_shuffled_seed1)   launch "$2" lr3e6_shuffled_seed1 grpo_shuffled.py "${MID_LR[@]}" --seed 1 --shuffle-rewards ;;
    true_seed2)             launch "$2" true_seed2 grpo_shuffled.py "${EXTRA_SEED[@]}" --seed 2 ;;
    shuffled_seed2)         launch "$2" shuffled_seed2 grpo_shuffled.py "${EXTRA_SEED[@]}" --seed 2 --shuffle-rewards ;;
    true_seed3)             launch "$2" true_seed3 grpo_shuffled.py "${EXTRA_SEED[@]}" --seed 3 ;;
    shuffled_seed3)         launch "$2" shuffled_seed3 grpo_shuffled.py "${EXTRA_SEED[@]}" --seed 3 --shuffle-rewards ;;
    *) echo "unknown run $1"; exit 1 ;;
esac
