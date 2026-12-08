#!/usr/bin/env bash
# GSM8K test accuracy, one vLLM process per checkpoint. Usage: bash run_eval.sh <gpu> <label> [<label> ...]
[ -n "${RL_ENV_SCRIPT:-}" ] && source "$RL_ENV_SCRIPT"
cd "$(dirname "$0")"
mkdir -p results logs/eval
GPU=$1
shift
for label in "$@"; do
    CUDA_VISIBLE_DEVICES=$GPU python eval_gsm8k.py --labels "$label" --out "results/gsm8k_test_gpu$GPU.json" \
        > "logs/eval/${label/@/_step}.log" 2>&1
done
