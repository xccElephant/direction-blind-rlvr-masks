#!/usr/bin/env python
"""The direction information is still in the bf16 checkpoints; the mask statistic discards it.

Cross-run "update consistency" is usually read off the unsigned update mask, which marks the
coordinates whose stored bf16 value moved. That mask responds to |dW| and not to the sign of
dW. But the same two checkpoints also record which way every visible coordinate moved, so a
direction-sensitive statistic is available at no extra cost.

Two readouts, both computable from bf16 checkpoints alone:

  * bf16 displacement cosine: cos(q_A, q_B) with q = bf16(W_0 + dW) - W_0, compared against
    the fp32 cosine of the same pair. Rounding attenuates but does not erase the angle.
  * signed-mask agreement: over the coordinates visible in both runs, the fraction with equal
    sign, minus a null that fixes each run's per-(tensor, binade) sign rate and couples the
    two runs only by chance. Positive excess means the two runs push the same coordinates the
    same way, which the unsigned Jaccard cannot express.
"""

import argparse
import json
import math
import os

import torch
from safetensors import safe_open

from analyze_geometry import DELTA_ROOT, LINEAR_TYPES, W0_PATH, float_exponent, tensor_type


def delta_path(label, delta_root):
    run, step = label.split("@")
    return os.path.join(delta_root, run, f"delta_step{int(step):04d}.safetensors")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True, help="comma-separated A@step|B@step")
    parser.add_argument("--w0-path", default=W0_PATH)
    parser.add_argument("--delta-root", default=DELTA_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="results/signed_mask.json")
    args = parser.parse_args()
    device = torch.device(args.device)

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

    keys = ("fp32_dot", "fp32_sq_a", "fp32_sq_b", "bf16_dot", "bf16_sq_a", "bf16_sq_b",
            "covisible", "agree", "agree_null")
    totals = {f"{a}|{b}": dict.fromkeys(keys, 0.0) for a, b in pairs}

    with safe_open(args.w0_path, "pt") as base:
        names = [name for name in sorted(base.keys()) if tensor_type(name) in LINEAR_TYPES
                 and all(name in handles[label].keys() for label in labels)]
        for number, name in enumerate(names):
            w0 = base.get_tensor(name).to(device)
            w0f = w0.float()
            exponent = float_exponent(w0).flatten().long()
            deltas, visible = {}, {}
            for label in labels:
                delta = handles[label].get_tensor(name).to(device)
                deltas[label] = delta
                visible[label] = ((w0f + delta).to(torch.bfloat16).float() - w0f).flatten()
            for label_a, label_b in pairs:
                bucket = totals[f"{label_a}|{label_b}"]
                fp_a, fp_b = deltas[label_a], deltas[label_b]
                bucket["fp32_dot"] += (fp_a * fp_b).sum(dtype=torch.float64).item()
                bucket["fp32_sq_a"] += fp_a.pow(2).sum(dtype=torch.float64).item()
                bucket["fp32_sq_b"] += fp_b.pow(2).sum(dtype=torch.float64).item()
                bf_a, bf_b = visible[label_a], visible[label_b]
                bucket["bf16_dot"] += (bf_a * bf_b).sum(dtype=torch.float64).item()
                bucket["bf16_sq_a"] += bf_a.pow(2).sum(dtype=torch.float64).item()
                bucket["bf16_sq_b"] += bf_b.pow(2).sum(dtype=torch.float64).item()

                both = (bf_a != 0) & (bf_b != 0)
                cell = exponent[both]
                counts = torch.bincount(cell, minlength=256).double()
                positive_a = torch.bincount(cell, weights=(bf_a[both] > 0).double(), minlength=256)
                positive_b = torch.bincount(cell, weights=(bf_b[both] > 0).double(), minlength=256)
                agree = torch.bincount(
                    cell, weights=((bf_a[both] > 0) == (bf_b[both] > 0)).double(), minlength=256)
                safe = counts.clamp(min=1)
                rate_a, rate_b = positive_a / safe, positive_b / safe
                bucket["covisible"] += counts.sum().item()
                bucket["agree"] += agree.sum().item()
                bucket["agree_null"] += (counts * (rate_a * rate_b
                                                   + (1 - rate_a) * (1 - rate_b))).sum().item()
            if number % 60 == 0:
                print(f"{number + 1}/{len(names)} {name}", flush=True)

    results = {}
    for key, bucket in totals.items():
        agree_rate = bucket["agree"] / bucket["covisible"]
        null_rate = bucket["agree_null"] / bucket["covisible"]
        results[key] = {
            "fp32_cosine": bucket["fp32_dot"] / math.sqrt(bucket["fp32_sq_a"] * bucket["fp32_sq_b"]),
            "bf16_cosine": bucket["bf16_dot"] / math.sqrt(bucket["bf16_sq_a"] * bucket["bf16_sq_b"]),
            "covisible": bucket["covisible"],
            "sign_agree": agree_rate,
            "sign_agree_null": null_rate,
            "sign_excess": agree_rate - null_rate,
        }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(results, handle, indent=2)

    print(f"\n{'pair':54s} {'cos_fp32':>9s} {'cos_bf16':>9s} {'signagr':>8s} "
          f"{'null':>8s} {'excess':>8s}")
    for key, row in results.items():
        print(f"{key:54s} {row['fp32_cosine']:+9.4f} {row['bf16_cosine']:+9.4f} "
              f"{row['sign_agree']:8.4f} {row['sign_agree_null']:8.4f} {row['sign_excess']:+8.4f}")


if __name__ == "__main__":
    main()
