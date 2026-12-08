#!/usr/bin/env python
"""Build the parameter masks for the subnetwork training test.

The published claim is that RLVR updates concentrate on a shared subnetwork, which
invites the recipe "train only that subnetwork". Our measurement says the identified
set is 91-93% determined by the W0 binade map, so the recipe should work just as well
with a different set of coordinates drawn from the same binade profile.

Three masks of identical size are written, so a training run can be restricted to any
of them:

  subnet   the coordinates a real RL run made visible in bf16 (the published object)
  binade   random coordinates, matched per (tensor, W0 binade) to the subnet counts
  uniform  random coordinates, matched only on the per-tensor total

subnet versus binade is the test. uniform says whether the binade profile carries
anything at all, which guards against the trivial reading that any mask of that size
behaves the same.
"""

import argparse
import os

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from analyze_geometry import DELTA_ROOT, W0_PATH, float_exponent


def binade_matched(exponent, visible, generator):
    """Random coordinates with the same count inside every W0 binade."""
    out = torch.zeros_like(visible)
    for binade in torch.unique(exponent):
        cell = (exponent == binade).nonzero(as_tuple=True)[0]
        wanted = int(visible[cell].sum().item())
        if wanted == 0:
            continue
        pick = torch.randperm(cell.numel(), generator=generator, device=cell.device)[:wanted]
        out[cell[pick]] = True
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delta", default=os.path.join(DELTA_ROOT,
                                                        "true_seed0/delta_step0050.safetensors"))
    parser.add_argument("--w0-path", default=W0_PATH)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", default=os.path.join(DELTA_ROOT, "masks"))
    args = parser.parse_args()
    device = torch.device(args.device)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    delta_handle = safe_open(args.delta, "pt")
    w0_handle = safe_open(args.w0_path, "pt")
    masks = {"subnet": {}, "binade": {}, "uniform": {}}
    total = visible_total = 0

    for index, name in enumerate(sorted(delta_handle.keys())):
        if index % 80 == 0:
            print(f"{index + 1}/{len(delta_handle.keys())} {name}", flush=True)
        w0 = w0_handle.get_tensor(name).to(device)
        delta = delta_handle.get_tensor(name).to(device).float()
        flat_w0 = w0.flatten()
        visible = ((flat_w0.float() + delta.flatten()).to(torch.bfloat16) != flat_w0)
        exponent = float_exponent(flat_w0)

        count = int(visible.sum().item())
        uniform = torch.zeros_like(visible)
        if count:
            pick = torch.randperm(visible.numel(), generator=generator, device=device)[:count]
            uniform[pick] = True

        masks["subnet"][name] = visible.reshape(w0.shape).cpu()
        masks["binade"][name] = binade_matched(exponent, visible, generator).reshape(w0.shape).cpu()
        masks["uniform"][name] = uniform.reshape(w0.shape).cpu()
        total += visible.numel()
        visible_total += count

    print(f"\nvisible {visible_total}/{total} = {visible_total / total:.4f} of covered parameters")
    os.makedirs(args.out_dir, exist_ok=True)
    for kind, tensors in masks.items():
        path = os.path.join(args.out_dir, f"mask_{kind}.safetensors")
        save_file({k: v.contiguous() for k, v in tensors.items()}, path)
        print(f"wrote {path}")

    # Overlap between the published set and each control, as a sanity check that the
    # controls really are different coordinate sets.
    for kind in ("binade", "uniform"):
        inter = union = 0
        for name in masks["subnet"]:
            a, b = masks["subnet"][name], masks[kind][name]
            inter += int((a & b).sum())
            union += int((a | b).sum())
        print(f"subnet vs {kind}: Jaccard {inter / union:.4f}")


if __name__ == "__main__":
    main()
