#!/usr/bin/env python
"""Is the rotation-induced overlap collapse a change in what RL learns, or a change of basis?

2511.08567 Sec. 4.3 applies a function-preserving rotation to selected layers, retrains, and
reports that the bf16 update overlap with an unedited run collapses to random in exactly those
layers. The paper reads this as causal evidence that pretrained geometry steers RL updates.

But the two masks live in different bases, so the collapse is also what a pure relabelling
predicts. This script removes the ambiguity by mapping the rotated run's fp32 update back into
the original basis before rounding:

    o_rot = o_0 @ B      =>      dO mapped back = dO_rot @ B^T
    v_rot = B_kv^T @ v_0 =>      dV mapped back = B_kv @ dV_rot

with B the block-diagonal Haar rotation built by make_rotated_model.py from the same seed.
Both runs' updates are then rounded onto the SAME W_0, so one binade map applies to both and
the magnitude baseline is well defined.

If the rotated run learned something different, the overlap stays collapsed after the map-back.
If the collapse was bookkeeping, the overlap returns to the level of two same-basis seeds.

Permuted layers are reported separately: a permutation is also undone exactly, but it leaves
the magnitude map bit-identical, so it separates "relabelled coordinates" from "rotated basis".
"""

import argparse
import itertools
import json
import os

import torch
from safetensors import safe_open

from analyze_geometry import DELTA_ROOT, W0_PATH, float_exponent
from make_rotated_model import HEAD_DIM, N_KV_HEADS, N_Q_HEADS, block_diagonal, head_permutation

ROTATED_W0 = os.environ.get("RL_ROTATED_W0", "merged/rotated_l20rp_l25r/model-00000-of-00001.safetensors")


def rotations(rotate_layers, seed, device):
    """Rebuild the same Haar rotations make_rotated_model.py drew, in the same order."""
    generator = torch.Generator().manual_seed(seed)
    drawn = {}
    for layer in sorted(rotate_layers):
        gaussian = torch.randn(HEAD_DIM, HEAD_DIM, generator=generator, dtype=torch.float64)
        orthogonal, upper = torch.linalg.qr(gaussian)
        drawn[layer] = (orthogonal * torch.sign(torch.diagonal(upper))).to(device)
    return drawn


def map_back(delta, name, rotation, permuted):
    """Rewrite a rotated-frame update in the original basis."""
    kind = name.rsplit(".", 2)[-2]
    device = delta.device
    if permuted:
        kv_order = list(reversed(range(N_KV_HEADS)))
        group = N_Q_HEADS // N_KV_HEADS
        q_order = [kv * group + index for kv in kv_order for index in range(group)]
        # The edit applied these index vectors; applying them again restores the order,
        # because swapping two heads is an involution.
        if kind in ("k_proj", "v_proj"):
            delta = delta[head_permutation(kv_order, HEAD_DIM).to(device)]
        elif kind == "q_proj":
            delta = delta[head_permutation(q_order, HEAD_DIM).to(device)]
        elif kind == "o_proj":
            delta = delta[:, head_permutation(q_order, HEAD_DIM).to(device)]
    if rotation is not None:
        if kind == "v_proj":
            delta = block_diagonal(rotation, N_KV_HEADS) @ delta
        elif kind == "o_proj":
            delta = delta @ block_diagonal(rotation, N_Q_HEADS).T
    return delta


def pair_stats(mask_a, mask_b, exponent, binade_sizes, delta_a, delta_b):
    density_a = mask_a.double().mean().item()
    density_b = mask_b.double().mean().item()
    cell_a = torch.bincount(exponent[mask_a], minlength=256).double() / binade_sizes.clamp(min=1)
    cell_b = torch.bincount(exponent[mask_b], minlength=256).double() / binade_sizes.clamp(min=1)
    magnitude = ((binade_sizes * cell_a * cell_b).sum()
                 / (binade_sizes * (cell_a + cell_b - cell_a * cell_b)).sum()).item()
    flat_a, flat_b = delta_a.flatten().double(), delta_b.flatten().double()
    return {
        "jaccard": (mask_a & mask_b).sum().item() / max((mask_a | mask_b).sum().item(), 1),
        "magnitude": magnitude,
        "bernoulli": density_a * density_b / (density_a + density_b - density_a * density_b),
        "cosine": (flat_a @ flat_b / (flat_a.norm() * flat_b.norm())).item(),
        "abs_r": torch.corrcoef(torch.stack([flat_a.abs(), flat_b.abs()]))[0, 1].item(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, default=50)
    parser.add_argument("--rotate-layers", default="20,25")
    parser.add_argument("--permute-layers", default="20")
    parser.add_argument("--seed", type=int, default=0, help="seed make_rotated_model.py used")
    parser.add_argument("--runs", default="true_seed0,true_seed1,shuffled_seed0,shuffled_seed1,"
                        "rot_true_seed0,rot_true_seed1,rot_shuffled_seed0,rot_shuffled_seed1")
    parser.add_argument("--control-layer", type=int, default=18, help="untouched layer, sanity check")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--w0-path", default=W0_PATH)
    parser.add_argument("--rotated-w0", default=ROTATED_W0)
    parser.add_argument("--delta-root", default=DELTA_ROOT)
    parser.add_argument("--out", default="results/rotation_mapback.json")
    args = parser.parse_args()
    device = torch.device(args.device)
    runs = args.runs.split(",")
    rotate_layers = {int(x) for x in args.rotate_layers.split(",") if x}
    permute_layers = {int(x) for x in args.permute_layers.split(",") if x}
    drawn = rotations(rotate_layers, args.seed, device)

    handles = {run: safe_open(os.path.join(args.delta_root, run,
                                           f"delta_step{args.step:04d}.safetensors"), "pt")
               for run in runs}
    base = safe_open(args.w0_path, "pt")
    rotated_base = safe_open(args.rotated_w0, "pt")

    results = {"step": args.step, "runs": runs, "tensors": {}}
    layers = sorted(rotate_layers | permute_layers | {args.control_layer})
    for layer in layers:
        for kind in ("q_proj", "k_proj", "v_proj", "o_proj"):
            name = f"model.layers.{layer}.self_attn.{kind}.weight"
            w0 = base.get_tensor(name).to(device)
            w0_rotated = rotated_base.get_tensor(name).to(device)
            w0_float = w0.float()
            exponent = float_exponent(w0).flatten().long()
            binade_sizes = torch.bincount(exponent, minlength=256).double()
            # Two rot_* runs live on the rotated checkpoint, so their magnitude-conditioned
            # null has to use the rotated binade map. Using the original one understates the
            # null on every edited tensor.
            exponent_rotated = float_exponent(w0_rotated).flatten().long()
            binade_sizes_rotated = torch.bincount(exponent_rotated, minlength=256).double()
            rotation = drawn.get(layer)
            permuted = layer in permute_layers

            native_masks, mapped_masks, mapped_deltas = {}, {}, {}
            for run in runs:
                delta = handles[run].get_tensor(name).to(device).double()
                own_base = w0_rotated if run.startswith("rot_") else w0
                native_masks[run] = ((own_base.float() + delta.float()).to(torch.bfloat16)
                                     != own_base).flatten()
                mapped = map_back(delta, name, rotation, permuted) \
                    if run.startswith("rot_") else delta
                mapped_deltas[run] = mapped
                mapped_masks[run] = ((w0_float + mapped.float()).to(torch.bfloat16) != w0).flatten()

            record = {"edited": layer in (rotate_layers | permute_layers),
                      "rotated": layer in rotate_layers,
                      "permuted": permuted,
                      "pairs": {}}
            for run_a, run_b in itertools.combinations(runs, 2):
                cross = run_a.startswith("rot_") != run_b.startswith("rot_")
                entry = {"cross_frame": cross}
                if not cross:
                    both_rotated = run_a.startswith("rot_")
                    own_exponent = exponent_rotated if both_rotated else exponent
                    own_binades = binade_sizes_rotated if both_rotated else binade_sizes
                    entry["native"] = pair_stats(native_masks[run_a], native_masks[run_b],
                                                 own_exponent, own_binades,
                                                 mapped_deltas[run_a], mapped_deltas[run_b])
                else:
                    # No shared basis: only the raw overlap and the Bernoulli value mean anything.
                    mask_a, mask_b = native_masks[run_a], native_masks[run_b]
                    density_a = mask_a.double().mean().item()
                    density_b = mask_b.double().mean().item()
                    entry["native"] = {
                        "jaccard": (mask_a & mask_b).sum().item() / max((mask_a | mask_b).sum().item(), 1),
                        "bernoulli": density_a * density_b / (density_a + density_b - density_a * density_b),
                    }
                entry["mapped"] = pair_stats(mapped_masks[run_a], mapped_masks[run_b], exponent,
                                             binade_sizes, mapped_deltas[run_a], mapped_deltas[run_b])
                record["pairs"][f"{run_a}|{run_b}"] = entry
            results["tensors"][name] = record
            print(f"done {name}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(results, handle, indent=2)

    print(f"\n{'tensor':44s} {'pair':38s} {'natJ':>7s} {'mapJ':>7s} {'mapMag':>7s} {'mapCos':>8s}")
    for name, record in results["tensors"].items():
        for key, entry in record["pairs"].items():
            if not entry["cross_frame"]:
                continue
            print(f"{name:44s} {key:38s} {entry['native']['jaccard']:7.4f} "
                  f"{entry['mapped']['jaccard']:7.4f} {entry['mapped']['magnitude']:7.4f} "
                  f"{entry['mapped']['cosine']:+8.4f}")


if __name__ == "__main__":
    main()
