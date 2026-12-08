#!/usr/bin/env python
"""Update-mask overlap between runs that start from different (function-equivalent) checkpoints.

2511.08567 Sec. 4.3 trains RLVR from a copy of the base model whose attention layers were
rotated / head-permuted (function preserving), and reports that the overlap of its update
mask with an unedited run collapses to random in the edited layers. This script measures
the same overlap for every pair of runs, each mask taken against that run's own W_0, and
compares it with a null that uses only each run's W_0 bf16 exponent map and its
per-tensor |delta| histogram (see analyze_geometry.py). The shuffled-reward runs from the
edited model test whether the effect needs a reward at all.
"""

import argparse
import itertools
import json
import os
import re
from contextlib import ExitStack

import torch
from safetensors import safe_open

ORIGINAL = os.environ.get("RL_W0_PATH", "models/MiniCPM5-2B/model-00000-of-00001.safetensors")
ROTATED = os.environ.get("RL_ROTATED_W0", "merged/rotated_l20rp_l25r/model-00000-of-00001.safetensors")
DELTA_ROOT = os.environ.get("RL_DELTA_ROOT", "deltas/minicpm5_2b")
MATRICES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.down_proj")


def float_exponent(values: torch.Tensor) -> torch.Tensor:
    if values.dtype == torch.bfloat16:
        return ((values.view(torch.int16).to(torch.int32) >> 7) & 0xFF).long()
    return ((values.view(torch.int32) >> 23) & 0xFF).long()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, default=50)
    parser.add_argument("--runs", default="true_seed0,true_seed1,shuffled_seed0,shuffled_seed1,"
                        "rot_true_seed0,rot_true_seed1,rot_shuffled_seed0,rot_shuffled_seed1")
    parser.add_argument("--layers", default="18,19,20,21,24,25,26")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--w0-path", default=ORIGINAL)
    parser.add_argument("--rotated-w0", default=ROTATED)
    parser.add_argument("--delta-root", default=DELTA_ROOT)
    parser.add_argument("--out", default="results/rotation_overlap.json")
    args = parser.parse_args()
    device = torch.device(args.device)
    runs = [run for run in args.runs.split(",") if os.path.exists(
        os.path.join(args.delta_root, run, f"delta_step{args.step:04d}.safetensors"))]
    layers = [int(x) for x in args.layers.split(",")]
    rule = (torch.arange(256, device=device) - 8).clamp(min=0)
    results = {"step": args.step, "runs": runs, "tensors": {}}

    with ExitStack() as stack:
        bases = {"orig": stack.enter_context(safe_open(args.w0_path, "pt")),
                 "rot": stack.enter_context(safe_open(args.rotated_w0, "pt"))}
        deltas = {run: stack.enter_context(safe_open(
            os.path.join(args.delta_root, run, f"delta_step{args.step:04d}.safetensors"), "pt")) for run in runs}
        for layer in layers:
            for matrix in MATRICES:
                name = f"model.layers.{layer}.{matrix}.weight"
                w0 = {key: handle.get_tensor(name).to(device) for key, handle in bases.items()}
                edited = bool((w0["orig"] != w0["rot"]).any().item())
                masks, probabilities = {}, {}
                for run in runs:
                    base = w0["rot" if run.startswith("rot_") else "orig"]
                    delta = deltas[run].get_tensor(name).to(device)
                    masks[run] = ((base.float() + delta).to(torch.bfloat16) != base).flatten()
                    flat = delta.flatten()
                    nonzero = flat != 0
                    histogram = torch.bincount(float_exponent(flat)[nonzero], minlength=256).double()
                    survival = histogram.flip(0).cumsum(0).flip(0) / flat.numel()
                    probabilities[run] = survival[rule][float_exponent(base).flatten()]
                record = {"edited": edited, "density": {run: masks[run].double().mean().item() for run in runs}, "pairs": {}}
                for run_a, run_b in itertools.combinations(runs, 2):
                    a, b = masks[run_a], masks[run_b]
                    p, q = probabilities[run_a], probabilities[run_b]
                    intersection = (a & b).sum().item()
                    record["pairs"][f"{run_a}|{run_b}"] = {
                        "jaccard": intersection / max((a | b).sum().item(), 1),
                        "null_jaccard": (p * q).sum().item() / max((p + q - p * q).sum().item(), 1e-30),
                        "overlap": intersection / max(b.sum().item(), 1),  # |A n B| / |B|, as in Fig. 6
                        "overlap_random": a.double().mean().item(),
                    }
                results["tensors"][name] = record
                print(name, "edited" if edited else "", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(results, handle, indent=2)


if __name__ == "__main__":
    main()
