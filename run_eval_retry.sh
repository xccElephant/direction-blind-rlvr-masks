#!/usr/bin/env bash
# Retry wrapper for vLLM start-up under transient GPU memory contention.
# Usage: bash run_eval_retry.sh <gpu> <out-json> <extra-args...> -- <label> [<label> ...]
[ -n "${RL_ENV_SCRIPT:-}" ] && source "$RL_ENV_SCRIPT"
cd "$(dirname "$0")"
GPU=$1
OUT=$2
shift 2
EXTRA=()
while [ "$1" != "--" ]; do EXTRA+=("$1"); shift; done
shift
for label in "$@"; do
    for attempt in 1 2 3 4 5; do
        if CUDA_VISIBLE_DEVICES=$GPU python eval_gsm8k.py --labels "$label" --out "$OUT" "${EXTRA[@]}" \
            > "logs/eval/${label/@/_step}${EXTRA[*]// /}.log" 2>&1; then
            break
        fi
        sleep 20
    done
done
