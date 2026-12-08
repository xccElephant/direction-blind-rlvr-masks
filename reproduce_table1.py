#!/usr/bin/env python
"""Reproduce the sparsity column of 2511.08567 Table 1 for the DS-R1-Distill-Qwen-1.5B runs.

Two readouts per checkpoint:
* Def. 2.1 of the paper, applied to the stored values: unchanged iff
  |w_rl - w_0| <= 1e-3 * max(|w_0|, |w_rl|).
* Bitwise bf16 equality after round-to-nearest of the RL weights (what a bf16 checkpoint
  would store).
The paper states that the two are equivalent (eta = 1e-3 < 2^-9). That holds when both
checkpoints are stored in bf16. For checkpoints stored in fp32 the tolerance flags any
relative change above 1e-3, while bf16 rounding needs roughly 2^-9 to 2^-8.
"""

import argparse
import glob
import json
import os

import torch
from safetensors import safe_open

CKPT_ROOT = os.environ.get("RL_PUBLIC_CKPT_ROOT", "public_ckpts")
BASE = "DeepSeek-R1-Distill-Qwen-1.5B"
RUNS = {
    "DeepScaleR-1.5B-Preview": 53.8,
    "DeepCoder-1.5B-Preview": 45.5,
    "Archer-Code-1.5B": 52.5,
    "Nemotron-Research-Reasoning-Qwen-1.5B-v1": 38.4,
    "Nemotron-Research-Reasoning-Qwen-1.5B-v2": 36.3,
}


def tensor_locations(checkpoint_dir: str) -> dict:
    locations = {}
    for path in sorted(glob.glob(os.path.join(checkpoint_dir, "*.safetensors"))):
        with safe_open(path, "pt") as handle:
            for name in handle.keys():
                locations[name] = path
    return locations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-root", default=CKPT_ROOT)
    parser.add_argument("--out", default="results/table1_reproduction.json")
    args = parser.parse_args()
    base_locations = tensor_locations(os.path.join(args.ckpt_root, BASE))
    results = {}
    for run, reported in RUNS.items():
        run_locations = tensor_locations(os.path.join(args.ckpt_root, run))
        total = 0
        unchanged_tolerance = 0
        unchanged_bf16 = 0
        for name, base_path in base_locations.items():
            with safe_open(base_path, "pt") as handle:
                w0 = handle.get_tensor(name)
            with safe_open(run_locations[name], "pt") as handle:
                w_rl = handle.get_tensor(name)
            w0f, w_rlf = w0.float(), w_rl.float()
            tolerance = 1e-3 * torch.maximum(w0f.abs(), w_rlf.abs())
            unchanged_tolerance += int(((w_rlf - w0f).abs() <= tolerance).sum().item())
            unchanged_bf16 += int((w_rl.to(torch.bfloat16) == w0).sum().item())
            total += w0.numel()
        results[run] = {
            "reported_sparsity_pct": reported,
            "def21_sparsity_pct": 100 * unchanged_tolerance / total,
            "bf16_sparsity_pct": 100 * unchanged_bf16 / total,
        }
        print(run, json.dumps(results[run]), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(results, handle, indent=2)


if __name__ == "__main__":
    main()
