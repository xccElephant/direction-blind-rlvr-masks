#!/usr/bin/env python
"""Re-derive Table 2 of 2511.08567 (cross-run Jaccard, 13th block) under its own protocol.

Masks follow Def. 2.1 applied to the stored values, |w_rl - w_0| > 1e-3 * max(|w_0|, |w_rl|),
which is how the Table 1 sparsity values for these checkpoints are reproduced exactly
(see reproduce_table1.py). The bf16-rounded variant is reported alongside.

For each matrix of the block, averaged over the 10 run pairs:
* Jaccard and the independent-Bernoulli baseline pq / (p + q - pq) used in the paper;
* a magnitude-conditioned baseline: the two masks are independent inside each bin of
  log2|W_0| (8 bins per octave), each with its own observed density in that bin.
  It uses the W_0 magnitude map plus each run's density-vs-magnitude curve, and no
  information about which coordinates a run updated.
"""

import argparse
import glob
import itertools
import json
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
MATRICES = {"Q": "self_attn.q_proj", "K": "self_attn.k_proj", "V": "self_attn.v_proj", "O": "self_attn.o_proj",
            "MLP-down": "mlp.down_proj", "MLP-up": "mlp.up_proj", "MLP-gate": "mlp.gate_proj"}
PAPER = {"Q": (0.580, 0.430), "K": (0.580, 0.413), "V": (0.597, 0.467), "O": (0.552, 0.373),
         "MLP-down": (0.585, 0.453), "MLP-up": (0.578, 0.443), "MLP-gate": (0.575, 0.437)}


def load(ckpt_root: str, checkpoint: str, name: str) -> torch.Tensor:
    for path in sorted(glob.glob(os.path.join(ckpt_root, checkpoint, "*.safetensors"))):
        with safe_open(path, "pt") as handle:
            if name in handle.keys():
                return handle.get_tensor(name)
    raise KeyError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", default="12,13")
    parser.add_argument("--ckpt-root", default=CKPT_ROOT)
    parser.add_argument("--out", default="results/table2_protocol.json")
    args = parser.parse_args()
    results = {}
    for layer in [int(x) for x in args.layers.split(",")]:
        for label, matrix in MATRICES.items():
            name = f"model.layers.{layer}.{matrix}.weight"
            w0 = load(args.ckpt_root, BASE, name)
            w0f = w0.float()
            magnitude_bin = torch.floor(8 * torch.log2(w0f.abs().clamp(min=1e-30))).long().flatten()
            magnitude_bin = magnitude_bin - magnitude_bin.min()
            bin_sizes = torch.bincount(magnitude_bin).double()
            masks = {"def21": {}, "bf16": {}}
            for run in RUNS:
                w_rl = load(args.ckpt_root, run, name)
                w_rlf = w_rl.float()
                tolerance = 1e-3 * torch.maximum(w0f.abs(), w_rlf.abs())
                masks["def21"][run] = ((w_rlf - w0f).abs() > tolerance).flatten()
                masks["bf16"][run] = (w_rl.to(torch.bfloat16) != w0).flatten()
            for protocol, run_masks in masks.items():
                rows = []
                for run_a, run_b in itertools.combinations(RUNS, 2):
                    a, b = run_masks[run_a], run_masks[run_b]
                    p, q = a.double().mean().item(), b.double().mean().item()
                    cell_a = torch.bincount(magnitude_bin[a], minlength=len(bin_sizes)).double() / bin_sizes.clamp(min=1)
                    cell_b = torch.bincount(magnitude_bin[b], minlength=len(bin_sizes)).double() / bin_sizes.clamp(min=1)
                    rows.append({
                        "pair": f"{run_a}|{run_b}",
                        "jaccard": ((a & b).sum() / (a | b).sum()).item(),
                        "bernoulli": p * q / (p + q - p * q),
                        "magnitude": ((bin_sizes * cell_a * cell_b).sum()
                                      / (bin_sizes * (cell_a + cell_b - cell_a * cell_b)).sum()).item(),
                    })
                mean = {key: sum(row[key] for row in rows) / len(rows) for key in ("jaccard", "bernoulli", "magnitude")}
                mean["share_of_gap_explained"] = (mean["magnitude"] - mean["bernoulli"]) / (mean["jaccard"] - mean["bernoulli"])
                results[f"layer{layer}|{label}|{protocol}"] = {"mean": mean, "pairs": rows, "paper": PAPER[label]}
                print(f"layer {layer:2d} {label:8s} {protocol:5s} J={mean['jaccard']:.3f} bern={mean['bernoulli']:.3f} "
                      f"mag={mean['magnitude']:.3f} explained={mean['share_of_gap_explained']:.3f} | paper J={PAPER[label][0]:.3f} "
                      f"bern={PAPER[label][1]:.3f}", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(results, handle, indent=2)


if __name__ == "__main__":
    main()
