#!/usr/bin/env python
"""Are the five public DS-R1-Distill-Qwen-1.5B RL checkpoints independent runs?

2511.08567 Sec. 2.2 treats them as five independent RLVR runs "trained on different
datasets and RLVR algorithms" and reads their mask overlap as a model-conditioned bias.
If one checkpoint was initialized from another, the overlap partly measures shared history.

Test: embedding rows of tokens that a run never sees receive zero gradient, so with Adam
and no weight decay they stay bit-identical to that run's initialization. For a candidate
parent P and child C, count embedding rows where P differs from the base model and C
equals P exactly (C rounded to P's storage dtype). If C was trained from the base model,
such rows can only arise by coincidence; if C was trained from P, every row that C never
saw but P did will match.

Also reports the decomposition of displacement norms expected under nesting:
if C = P + independent extra, cos(dP, dC) ~= |dP| / |dC|.
"""

import argparse
import glob
import itertools
import json
import math
import os

import torch
from safetensors import safe_open

CKPT_ROOT = os.environ.get("RL_PUBLIC_CKPT_ROOT", "public_ckpts")
BASE = "DeepSeek-R1-Distill-Qwen-1.5B"
RUNS = [
    "DeepScaleR-1.5B-Preview",
    "DeepCoder-1.5B-Preview",
    "Archer-Code-1.5B",
    "Nemotron-Research-Reasoning-Qwen-1.5B-v1",
    "Nemotron-Research-Reasoning-Qwen-1.5B-v2",
]


def load(ckpt_root: str, checkpoint: str, name: str) -> torch.Tensor:
    for path in sorted(glob.glob(os.path.join(ckpt_root, checkpoint, "*.safetensors"))):
        with safe_open(path, "pt") as handle:
            if name in handle.keys():
                return handle.get_tensor(name)
    raise KeyError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-root", default=CKPT_ROOT)
    parser.add_argument("--out", default="results/lineage_check.json")
    args = parser.parse_args()
    results = {}
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        base = load(args.ckpt_root, BASE, name)
        weights = {run: load(args.ckpt_root, run, name) for run in RUNS}
        rows_changed = {run: (weights[run].float() != base.float()).any(dim=1) for run in RUNS}
        for parent, child in itertools.permutations(RUNS, 2):
            parent_w, child_w = weights[parent], weights[child]
            child_in_parent_dtype = child_w.to(parent_w.dtype)
            parent_in_child_dtype = parent_w.to(child_w.dtype)
            # Rows where the parent moved away from base and the child sits exactly on the parent.
            exact = (child_in_parent_dtype == parent_w).all(dim=1) & rows_changed[parent]
            # Same test in the child's precision (needed when the child is stored in bf16).
            exact_child_dtype = (child_w == parent_in_child_dtype).all(dim=1) & (
                parent_in_child_dtype != base.to(child_w.dtype)).any(dim=1)
            results[f"{name}|{parent}->{child}"] = {
                "parent_rows_changed": int(rows_changed[parent].sum().item()),
                "child_rows_changed": int(rows_changed[child].sum().item()),
                "rows_child_equals_parent_parent_dtype": int(exact.sum().item()),
                "rows_child_equals_parent_child_dtype": int(exact_child_dtype.sum().item()),
            }
    # Global displacement norms and cosines over all tensors.
    names = []
    for path in sorted(glob.glob(os.path.join(args.ckpt_root, BASE, "*.safetensors"))):
        with safe_open(path, "pt") as handle:
            names.extend(handle.keys())
    squares = {run: 0.0 for run in RUNS}
    dots = {pair: 0.0 for pair in itertools.combinations(RUNS, 2)}
    for name in names:
        base = load(args.ckpt_root, BASE, name).double()
        deltas = {run: load(args.ckpt_root, run, name).double() - base for run in RUNS}
        for run in RUNS:
            squares[run] += deltas[run].pow(2).sum().item()
        for pair in dots:
            dots[pair] += (deltas[pair[0]] * deltas[pair[1]]).sum().item()
    for (a, b), dot in dots.items():
        norm_a, norm_b = math.sqrt(squares[a]), math.sqrt(squares[b])
        results[f"global|{a}|{b}"] = {
            "cosine": dot / (norm_a * norm_b),
            "norm_a": norm_a,
            "norm_b": norm_b,
            "nested_prediction_a_in_b": norm_a / norm_b,
        }
    for key, value in results.items():
        print(key, json.dumps(value), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(results, handle, indent=2)


if __name__ == "__main__":
    main()
