#!/usr/bin/env python
"""Does the magnitude null hold across the visible-fraction range of published RL checkpoints?

Review round 2 pointed out that the controlled variable is not the learning rate but the
displacement, best expressed as the fraction of bf16 coordinates a run makes visible. The
public RLVR checkpoints sit at p = 0.28-0.64; a sweep that only covers p = 0.10 says nothing
about them.

For every snapshot this reports the visible fraction and, for every same-arm pair, the excess
of the observed Jaccard over the magnitude-conditioned null together with the binade-centred
corr(|dW_A|, |dW_B|) that review round 2 established as the axis the mask actually responds to.
Arms are grouped so true-true and shuffled-shuffled can be read at matched p.
"""

import argparse
import itertools
import json
import math
import os

import torch
from safetensors import safe_open

from analyze_geometry import DELTA_ROOT, LINEAR_TYPES, W0_PATH, float_exponent, tensor_type
from detection_power import centre_in_cells


def arm_of(label):
    run = label.split("@")[0]
    return "shuffled" if "shuffled" in run else "true"


def family_of(label):
    run = label.split("@")[0]
    for prefix in ("hugebatch", "bigbatch", "lr3e6", "lr1e5"):
        if run.startswith(prefix):
            return prefix
    return "base"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshots", required=True, help="comma-separated run@step labels")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--w0-path", default=W0_PATH)
    parser.add_argument("--delta-root", default=DELTA_ROOT)
    parser.add_argument("--cross-arm", action="store_true",
                        help="also pair true with shuffled snapshots, needed for the "
                             "arm-label permutation test")
    parser.add_argument("--out", default="results/visibility_sweep.json")
    args = parser.parse_args()
    device = torch.device(args.device)

    labels = []
    for label in args.snapshots.split(","):
        run, step = label.split("@")
        if os.path.exists(os.path.join(args.delta_root, run, f"delta_step{int(step):04d}.safetensors")):
            labels.append(label)
        else:
            print(f"skip {label}: no snapshot")
    handles = {label: safe_open(os.path.join(args.delta_root, label.split("@")[0],
                                             f"delta_step{int(label.split('@')[1]):04d}.safetensors"), "pt")
               for label in labels}
    # Only pairs within the same family and arm are comparable at matched displacement.
    pairs = [(a, b) for a, b in itertools.combinations(labels, 2)
             if family_of(a) == family_of(b)
             and (args.cross_arm or arm_of(a) == arm_of(b))
             and a.split("@")[1] == b.split("@")[1]]

    single = {label: {"visible": 0.0, "null_visible": 0.0, "numel": 0.0, "delta_sq": 0.0,
                      "w0_sq": 0.0} for label in labels}
    joint = {f"{a}|{b}": dict.fromkeys(
        ("inter", "union", "bern_inter", "bern_union", "mag_inter", "mag_union",
         "dot", "sq_a", "sq_b", "abs_dot", "abs_sq_a", "abs_sq_b"), 0.0) for a, b in pairs}

    with safe_open(args.w0_path, "pt") as base:
        names = [name for name in sorted(base.keys()) if tensor_type(name) in LINEAR_TYPES]
        for number, name in enumerate(names):
            w0 = base.get_tensor(name).to(device)
            w0f = w0.float()
            exponent = float_exponent(w0).flatten().long()
            binade_sizes = torch.bincount(exponent, minlength=256).double()
            masks, deltas, cells, centred = {}, {}, {}, {}
            for label in labels:
                delta = handles[label].get_tensor(name).to(device)
                mask = ((w0f + delta).to(torch.bfloat16) != w0).flatten()
                masks[label] = mask
                deltas[label] = delta
                cells[label] = torch.bincount(exponent[mask], minlength=256).double() \
                    / binade_sizes.clamp(min=1)
                centred[label] = centre_in_cells(delta.abs().flatten(), exponent, binade_sizes)
                record = single[label]
                record["visible"] += mask.sum().item()
                record["numel"] += w0.numel()
                record["delta_sq"] += delta.pow(2).sum(dtype=torch.float64).item()
                record["w0_sq"] += w0f.pow(2).sum(dtype=torch.float64).item()
            for label_a, label_b in pairs:
                totals = joint[f"{label_a}|{label_b}"]
                mask_a, mask_b = masks[label_a], masks[label_b]
                cell_a, cell_b = cells[label_a], cells[label_b]
                density_a = mask_a.double().mean().item()
                density_b = mask_b.double().mean().item()
                numel = w0.numel()
                totals["inter"] += (mask_a & mask_b).sum().item()
                totals["union"] += (mask_a | mask_b).sum().item()
                totals["bern_inter"] += numel * density_a * density_b
                totals["bern_union"] += numel * (density_a + density_b - density_a * density_b)
                totals["mag_inter"] += (binade_sizes * cell_a * cell_b).sum().item()
                totals["mag_union"] += (binade_sizes * (cell_a + cell_b - cell_a * cell_b)).sum().item()
                flat_a, flat_b = deltas[label_a], deltas[label_b]
                totals["dot"] += (flat_a * flat_b).sum(dtype=torch.float64).item()
                totals["sq_a"] += flat_a.pow(2).sum(dtype=torch.float64).item()
                totals["sq_b"] += flat_b.pow(2).sum(dtype=torch.float64).item()
                totals["abs_dot"] += (centred[label_a] * centred[label_b]).sum().item()
                totals["abs_sq_a"] += centred[label_a].pow(2).sum().item()
                totals["abs_sq_b"] += centred[label_b].pow(2).sum().item()
            if number % 60 == 0:
                print(f"{number + 1}/{len(names)} {name}", flush=True)

    results = {"single": {}, "pairs": {}}
    for label, record in single.items():
        results["single"][label] = {
            "visible_frac": record["visible"] / record["numel"],
            "rel_displacement": math.sqrt(record["delta_sq"] / record["w0_sq"]),
        }
    for key, totals in joint.items():
        jaccard = totals["inter"] / totals["union"]
        bernoulli = totals["bern_inter"] / totals["bern_union"]
        magnitude = totals["mag_inter"] / totals["mag_union"]
        label_a = key.split("|")[0]
        label_b = key.split("|")[1]
        results["pairs"][key] = {
            "arm": arm_of(label_a) if arm_of(label_a) == arm_of(label_b) else "cross",
            "family": family_of(label_a),
            "visible_frac": results["single"][label_a]["visible_frac"],
            "cosine": totals["dot"] / math.sqrt(totals["sq_a"] * totals["sq_b"]),
            "abs_r": totals["abs_dot"] / math.sqrt(totals["abs_sq_a"] * totals["abs_sq_b"]),
            "jaccard": jaccard,
            "magnitude": magnitude,
            "excess_over_magnitude": jaccard - magnitude,
            "share_of_gap_explained": (magnitude - bernoulli) / (jaccard - bernoulli),
        }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"\n{'pair':52s} {'arm':9s} {'p':>6s} {'cos':>7s} {'absr':>7s} {'J-Mag':>8s} {'expl%':>7s}")
    for key, row in sorted(results["pairs"].items(), key=lambda item: item[1]["visible_frac"]):
        print(f"{key:52s} {row['arm']:9s} {row['visible_frac']:6.3f} {row['cosine']:+7.3f} "
              f"{row['abs_r']:7.4f} {row['excess_over_magnitude']:+8.4f} "
              f"{100 * row['share_of_gap_explained']:7.2f}")


if __name__ == "__main__":
    main()
