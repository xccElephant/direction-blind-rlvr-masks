#!/usr/bin/env python
"""Do the published geometric signatures survive a displacement that carries no information?

Review round 3 asked for the strongest form of the magnitude argument: not a zero-signal
training arm, but a displacement with no gradient behind it at all.

    dW = sigma_tensor * N(0, 1),  i.i.d., independent of W_0

with one scale per tensor, fitted only to match a real checkpoint's Frobenius norm for that
tensor. It carries no location information, no |dW| histogram, and no correlation with W_0.
Every readout below is computed exactly as 2511.08567 defines it, so the comparison is
against the paper's own numbers.

Run with --runs to cover several public checkpoints and --draws to repeat the sampling, so
the synthetic numbers come with a spread rather than a single draw.
"""

import argparse
import glob
import json
import math
import os

import torch
from safetensors import safe_open

BASE = os.path.join(os.environ.get("RL_PUBLIC_CKPT_ROOT", "public_ckpts"), "DeepSeek-R1-Distill-Qwen-1.5B")
DELTA_ROOT = os.environ.get("RL_PUBLIC_DELTA_ROOT", "deltas/public_ds15b")
LINEAR_TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def tensor_locations(directory):
    locations = {}
    for path in sorted(glob.glob(os.path.join(directory, "*.safetensors"))):
        with safe_open(path, "pt") as handle:
            for name in handle.keys():
                locations[name] = path
    return locations


def is_linear(name):
    return name.endswith(".weight") and any(kind in name for kind in LINEAR_TYPES)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="DeepScaleR-1.5B-Preview,Archer-Code-1.5B,"
                                          "Nemotron-Research-Reasoning-Qwen-1.5B-v1")
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--block", type=int, default=13, help="layer used for the Jaccard table")
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--base-dir", default=BASE)
    parser.add_argument("--delta-root", default=DELTA_ROOT)
    parser.add_argument("--out", default="results/zero_information_null.json")
    args = parser.parse_args()
    device = torch.device(args.device)

    base_locations = tensor_locations(args.base_dir)
    runs = args.runs.split(",")
    results = {"runs": runs, "draws": args.draws, "sparsity": {}, "jaccard": {}, "overlap": {}}

    for run in runs:
        delta_file = os.path.join(args.delta_root, run, "delta_step0000.safetensors")
        generator = torch.Generator(device=device).manual_seed(1234)
        counts = {"numel": 0, "synthetic_fp32": 0, "synthetic_bf16": 0, "real": 0}
        with safe_open(delta_file, "pt") as deltas:
            for name in sorted(base_locations):
                if not is_linear(name):
                    continue
                with safe_open(base_locations[name], "pt") as handle:
                    w0 = handle.get_tensor(name).to(device)
                w0_float = w0.float()
                real = deltas.get_tensor(name).to(device).float()
                sigma = real.norm() / math.sqrt(w0.numel())
                synthetic = torch.randn(w0.shape, generator=generator, device=device) * sigma
                # Definition 2.1: a coordinate counts as unchanged when it moves by less
                # than a 1e-3 relative tolerance.
                moved = w0_float + synthetic
                tolerance = 1e-3 * torch.maximum(w0_float.abs(), moved.abs())
                counts["synthetic_fp32"] += int((synthetic.abs() <= tolerance).sum())
                counts["synthetic_bf16"] += int((moved.to(torch.bfloat16) == w0).sum())
                real_tolerance = 1e-3 * torch.maximum(w0_float.abs(), (w0_float + real).abs())
                counts["real"] += int((real.abs() <= real_tolerance).sum())
                counts["numel"] += w0.numel()
        results["sparsity"][run] = {
            "synthetic_fp32": counts["synthetic_fp32"] / counts["numel"],
            "synthetic_bf16": counts["synthetic_bf16"] / counts["numel"],
            "real": counts["real"] / counts["numel"],
        }
        print(f"{run:44s} Def2.1 sparsity  synthetic fp32 "
              f"{100 * results['sparsity'][run]['synthetic_fp32']:5.2f}%  "
              f"bf16 {100 * results['sparsity'][run]['synthetic_bf16']:5.2f}%  "
              f"real {100 * results['sparsity'][run]['real']:5.2f}%", flush=True)

    # Cross-run Jaccard between two independent zero-information draws, on one block.
    reference = runs[0]
    generator = torch.Generator(device=device).manual_seed(99)
    with safe_open(os.path.join(args.delta_root, reference, "delta_step0000.safetensors"), "pt") as deltas:
        pooled = {"inter": 0, "union": 0}
        for kind in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                     "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            name = f"model.layers.{args.block}.{kind}.weight"
            with safe_open(base_locations[name], "pt") as handle:
                w0 = handle.get_tensor(name).to(device)
            w0_float = w0.float()
            real = deltas.get_tensor(name).to(device).float()
            sigma = real.norm() / math.sqrt(w0.numel())
            draws = [((w0_float + torch.randn(w0.shape, generator=generator, device=device) * sigma)
                      .to(torch.bfloat16) != w0).flatten() for _ in range(2)]
            density = [mask.double().mean().item() for mask in draws]
            intersection = (draws[0] & draws[1]).sum().item()
            union = max((draws[0] | draws[1]).sum().item(), 1)
            pooled["inter"] += intersection
            pooled["union"] += union
            results["jaccard"][name] = {
                "synthetic": intersection / union,
                "bernoulli": density[0] * density[1] / (density[0] + density[1]
                                                        - density[0] * density[1]),
            }
        results["jaccard"]["pooled"] = {"synthetic": pooled["inter"] / pooled["union"]}
    print(f"\nblock {args.block} Jaccard between two zero-information draws: "
          f"{results['jaccard']['pooled']['synthetic']:.4f}", flush=True)

    # Principal and low-magnitude overlap, averaged over independent draws.
    for name in (f"model.layers.0.self_attn.q_proj.weight",
                 f"model.layers.{args.block}.self_attn.o_proj.weight",
                 f"model.layers.20.mlp.down_proj.weight"):
        with safe_open(base_locations[name], "pt") as handle:
            w0 = handle.get_tensor(name).to(device)
        w0_float = w0.float()
        with safe_open(os.path.join(args.delta_root, reference, "delta_step0000.safetensors"), "pt") as deltas:
            real = deltas.get_tensor(name).to(device).float()
        sigma = real.norm() / math.sqrt(w0.numel())
        left, values, right = torch.linalg.svd(w0_float.double(), full_matrices=False)
        reconstruction = (left[:, :args.rank] * values[:args.rank]) @ right[:args.rank]
        keep = int(args.alpha * w0.numel())
        principal = torch.zeros(w0.numel(), dtype=torch.bool, device=device)
        principal[reconstruction.abs().flatten().topk(keep).indices] = True
        low = torch.zeros(w0.numel(), dtype=torch.bool, device=device)
        low[(-w0_float.abs().flatten()).topk(keep).indices] = True
        principal_rates, low_rates = [], []
        for draw in range(args.draws):
            generator = torch.Generator(device=device).manual_seed(7000 + draw)
            mask = ((w0_float + torch.randn(w0.shape, generator=generator, device=device) * sigma)
                    .to(torch.bfloat16) != w0).flatten()
            visible = max(mask.sum().item(), 1)
            principal_rates.append((mask & principal).sum().item() / visible)
            low_rates.append((mask & low).sum().item() / visible)
        results["overlap"][name] = {
            "principal": principal_rates, "low_magnitude": low_rates, "random_level": args.alpha}
        short = name.replace("model.layers.", "L").replace(".weight", "")
        print(f"{short:34s} principal {min(principal_rates):.4f}-{max(principal_rates):.4f}  "
              f"low-mag {min(low_rates):.4f}-{max(low_rates):.4f}  (random {args.alpha})",
              flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(results, handle, indent=2)


if __name__ == "__main__":
    main()
