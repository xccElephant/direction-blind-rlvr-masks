#!/usr/bin/env python
"""Is the bf16 update mask a function of |dW| alone?

Rounding w_0 + dW to bf16 changes the stored value when |dW| crosses roughly half a ULP of
w_0. The threshold is almost symmetric in the sign of dW, the one exception being the
coordinates that sit next to a binade boundary, where the ULP below the boundary is half the
ULP above it. So the mask, and therefore every cross-run mask-overlap statistic, should be
nearly invariant to flipping the sign of an update.

This measures that invariance directly on the real runs. For every pair (A, B) it reports the
Jaccard of the update masks when B is used as trained, when B's update is negated, and when
B's signs are replaced by independent coin flips at unchanged |dW|. The second and third arms
destroy the direction agreement between the two runs (cosine goes to about -cos and 0) while
leaving every magnitude untouched.
"""

import argparse
import json
import math
import os

import torch
from safetensors import safe_open

from analyze_geometry import DELTA_ROOT, LINEAR_TYPES, W0_PATH, float_exponent, tensor_type
from detection_power import centre_in_cells, pair_counts


def delta_path(label, delta_root):
    run, step = label.split("@")
    return os.path.join(delta_root, run, f"delta_step{int(step):04d}.safetensors")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="true_seed0@50|true_seed1@50,"
                                           "bigbatch_true_seed0@25|bigbatch_true_seed1@25,"
                                           "shuffled_seed0@50|shuffled_seed1@50")
    parser.add_argument("--w0-path", default=W0_PATH)
    parser.add_argument("--delta-root", default=DELTA_ROOT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="results/sign_invariance.json")
    args = parser.parse_args()
    device = torch.device(args.device)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    pairs = []
    for item in args.pairs.split(","):
        left, right = item.split("|")
        if (os.path.exists(delta_path(left, args.delta_root))
                and os.path.exists(delta_path(right, args.delta_root))):
            pairs.append((left, right))
        else:
            print(f"skip {item}: no snapshot")
    labels = sorted({label for pair in pairs for label in pair})
    handles = {label: safe_open(delta_path(label, args.delta_root), "pt") for label in labels}

    arms = ("native", "negated", "randsign")
    keys = ("inter", "union", "bern_inter", "bern_union", "mag_inter", "mag_union",
            "dot", "sq_a", "sq_b", "abs_dot", "abs_sq_a", "abs_sq_b")
    totals = {f"{a}|{b}": {arm: dict.fromkeys(keys, 0.0) for arm in arms} for a, b in pairs}
    flip = {label: {"changed": 0.0, "visible": 0.0, "numel": 0.0,
                    "changed_at_power_of_two": 0.0} for label in labels}
    power_of_two_total = 0.0
    all_total = 0.0

    with safe_open(args.w0_path, "pt") as base:
        names = [name for name in sorted(base.keys()) if tensor_type(name) in LINEAR_TYPES
                 and all(name in handles[label].keys() for label in labels)]
        for number, name in enumerate(names):
            w0 = base.get_tensor(name).to(device)
            w0f = w0.float()
            exponent = float_exponent(w0).flatten().long()
            binade_sizes = torch.bincount(exponent, minlength=256).double()
            deltas = {label: handles[label].get_tensor(name).to(device) for label in labels}
            # bf16 spacing is asymmetric only where |W_0| is an exact power of two: the step
            # down from such a value is half the step up. If that is the whole story, every
            # coordinate whose mask flips with the sign of the update sits there.
            power_of_two = (w0.view(torch.int16).flatten() & 0x007F) == 0
            power_of_two_total += power_of_two.sum().item()
            all_total += power_of_two.numel()
            variants = {}
            for label, delta in deltas.items():
                signs = torch.where(torch.rand(delta.shape, generator=generator, device=device) < 0.5,
                                    -1.0, 1.0)
                variants[label] = {
                    "native": delta,
                    "negated": -delta,
                    "randsign": delta.abs() * signs,
                }
                masks = {arm: ((w0f + value).to(torch.bfloat16) != w0).flatten()
                         for arm, value in variants[label].items()}
                record = flip[label]
                record["changed"] += (masks["native"] ^ masks["negated"]).sum().item()
                record["visible"] += masks["native"].sum().item()
                record["numel"] += masks["native"].numel()
                record["changed_at_power_of_two"] += (
                    (masks["native"] ^ masks["negated"]) & power_of_two).sum().item()
            mask_cache = {(label, arm): ((w0f + value).to(torch.bfloat16) != w0).flatten()
                          for label, group in variants.items() for arm, value in group.items()}
            centred = {(label, arm): centre_in_cells(value.abs().flatten(), exponent, binade_sizes)
                       for label, group in variants.items() for arm, value in group.items()}
            for label_a, label_b in pairs:
                for arm in arms:
                    bucket = totals[f"{label_a}|{label_b}"][arm]
                    mask_a = mask_cache[(label_a, "native")]
                    mask_b = mask_cache[(label_b, arm)]
                    counts = pair_counts(w0, mask_a, mask_b, exponent, binade_sizes)
                    for key, value in counts.items():
                        bucket[key] += value
                    flat_a = variants[label_a]["native"]
                    flat_b = variants[label_b][arm]
                    bucket["dot"] += (flat_a * flat_b).sum(dtype=torch.float64).item()
                    bucket["sq_a"] += flat_a.pow(2).sum(dtype=torch.float64).item()
                    bucket["sq_b"] += flat_b.pow(2).sum(dtype=torch.float64).item()
                    bucket["abs_dot"] += (centred[(label_a, "native")] * centred[(label_b, arm)]).sum().item()
                    bucket["abs_sq_a"] += centred[(label_a, "native")].pow(2).sum().item()
                    bucket["abs_sq_b"] += centred[(label_b, arm)].pow(2).sum().item()
            if number % 60 == 0:
                print(f"{number + 1}/{len(names)} {name}", flush=True)

    results = {"pairs": {}, "sign_flip_mask_change": {}}
    for label, record in flip.items():
        results["sign_flip_mask_change"][label] = {
            "changed_frac_of_all": record["changed"] / record["numel"],
            "changed_frac_of_visible": record["changed"] / max(record["visible"], 1.0),
            "visible_frac": record["visible"] / record["numel"],
            "share_of_flips_at_power_of_two":
                record["changed_at_power_of_two"] / max(record["changed"], 1.0),
        }
    results["power_of_two_frac"] = power_of_two_total / max(all_total, 1.0)
    for key, group in totals.items():
        results["pairs"][key] = {}
        for arm, bucket in group.items():
            jaccard = bucket["inter"] / bucket["union"]
            bernoulli = bucket["bern_inter"] / bucket["bern_union"]
            magnitude = bucket["mag_inter"] / bucket["mag_union"]
            results["pairs"][key][arm] = {
                "cosine": bucket["dot"] / math.sqrt(bucket["sq_a"] * bucket["sq_b"]),
                "abs_r": bucket["abs_dot"] / math.sqrt(bucket["abs_sq_a"] * bucket["abs_sq_b"]),
                "jaccard": jaccard,
                "magnitude": magnitude,
                "excess_over_magnitude": jaccard - magnitude,
                "share_of_gap_explained": (magnitude - bernoulli) / (jaccard - bernoulli),
            }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(results, handle, indent=2)

    print(f"\n{'pair':46s} {'arm':9s} {'cos':>7s} {'absr':>7s} {'J':>7s} {'J-Mag':>8s} {'expl%':>7s}")
    for key, group in results["pairs"].items():
        for arm in arms:
            row = group[arm]
            print(f"{key:46s} {arm:9s} {row['cosine']:+7.3f} {row['abs_r']:7.4f} "
                  f"{row['jaccard']:7.4f} {row['excess_over_magnitude']:+8.4f} "
                  f"{100 * row['share_of_gap_explained']:7.2f}")
    print("\nmask coordinates that change when the update is negated:")
    for label, row in results["sign_flip_mask_change"].items():
        print(f"  {label:28s} {100 * row['changed_frac_of_visible']:6.3f}% of visible, "
              f"{100 * row['changed_frac_of_all']:7.4f}% of all, "
              f"{100 * row['share_of_flips_at_power_of_two']:7.3f}% of them at |W0|=2^k")
    print(f"  coordinates with |W0| an exact power of two: "
          f"{100 * results['power_of_two_frac']:.3f}% of all")


if __name__ == "__main__":
    main()
