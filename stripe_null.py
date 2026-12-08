#!/usr/bin/env python
"""Are the row/column stripes in the bf16 update mask explained by |W_0| alone?

2511.08567 reports that RLVR update masks are not uniformly scattered: whole rows and
columns of a weight matrix are far denser than others. analyze_geometry.py compared the
observed per-row density against a permutation null and got a negative R^2 on the bf16-stored
runs, which review round 1 flagged as the one readout that contradicts the artefact story.

That negative R^2 is a scale mismatch, not a sign of extra structure: the permutation null
fixes each run's overall visible fraction, but a run whose |dW| histogram is wider than the
null's puts systematically more mass above threshold in every binade. This script separates
the two questions:

  shape  -- Pearson r and Spearman rho between the observed and predicted per-row density,
            which is insensitive to any global rescaling;
  level  -- R^2 before and after a single global affine fit (one slope and intercept shared
            by all rows of all tensors of that run), which absorbs exactly that mismatch.

If the stripes are a |W_0| artefact, the shape correlations stay high and the post-fit R^2
becomes strongly positive. If the stripes carry reward-driven structure, a global rescaling
cannot repair the fit.
"""

import argparse
import json
import os

import torch
from safetensors import safe_open

from analyze_geometry import LINEAR_TYPES, float_exponent, tensor_type


def spearman(x, y):
    return torch.corrcoef(torch.stack([x.argsort().argsort().double(),
                                       y.argsort().argsort().double()]))[0, 1].item()


def pearson(x, y):
    return torch.corrcoef(torch.stack([x.double(), y.double()]))[0, 1].item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--w0", required=True, help="comma-separated base safetensors shards")
    parser.add_argument("--delta-root", required=True)
    parser.add_argument("--runs", required=True, help="comma-separated run names")
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="results/stripe_null.json")
    args = parser.parse_args()
    device = torch.device(args.device)
    runs = args.runs.split(",")

    handles = {run: safe_open(os.path.join(args.delta_root, run,
                                           f"delta_step{args.step:04d}.safetensors"), "pt")
               for run in runs}
    base_handles = [safe_open(path, "pt") for path in args.w0.split(",")]
    locations = {name: handle for handle in base_handles for name in handle.keys()}
    names = [name for name in sorted(locations) if tensor_type(name) in LINEAR_TYPES]

    # Per run and per axis, collect the observed and predicted densities of every row of
    # every linear tensor, so the affine fit is global rather than per tensor.
    collected = {(run, axis): {"observed": [], "predicted": []} for run in runs for axis in ("row", "col")}
    for number, name in enumerate(names):
        w0 = locations[name].get_tensor(name).to(device)
        w0f = w0.float()
        exponent = float_exponent(w0)
        binade_sizes = torch.bincount(exponent.flatten().long(), minlength=256).double()
        for run in runs:
            delta = handles[run].get_tensor(name).to(device)
            mask = (w0f + delta).to(torch.bfloat16) != w0
            # Null density per binade: the share of coordinates of that binade that the run's
            # own |dW| histogram would push above the visibility threshold, with |dW| and
            # binade treated as independent.
            visible_per_binade = torch.bincount(exponent[mask].flatten().long(),
                                                minlength=256).double()
            null_density = (visible_per_binade / binade_sizes.clamp(min=1))[exponent.long()]
            for axis, dim in (("row", 1), ("col", 0)):
                collected[(run, axis)]["observed"].append(mask.double().mean(dim))
                collected[(run, axis)]["predicted"].append(null_density.mean(dim))
        if number % 50 == 0:
            print(f"{number + 1}/{len(names)} {name}", flush=True)

    results = {}
    for (run, axis), buffers in collected.items():
        observed = torch.cat(buffers["observed"]).double()
        predicted = torch.cat(buffers["predicted"]).double()
        residual_raw = ((observed - predicted) ** 2).sum()
        total = ((observed - observed.mean()) ** 2).sum()
        # One global slope and intercept, shared across every row of every tensor.
        design = torch.stack([predicted, torch.ones_like(predicted)], dim=1)
        coefficients = torch.linalg.lstsq(design, observed.unsqueeze(1)).solution.squeeze(1)
        fitted = design @ coefficients
        residual_fit = ((observed - fitted) ** 2).sum()
        results[f"{run}|{axis}"] = {
            "n": observed.numel(),
            "observed_cv": (observed.std() / observed.mean()).item(),
            "predicted_cv": (predicted.std() / predicted.mean()).item(),
            "pearson_r": pearson(observed, predicted),
            "spearman_rho": spearman(observed, predicted),
            "r2_raw": (1 - residual_raw / total).item(),
            "r2_after_global_affine": (1 - residual_fit / total).item(),
            "slope": coefficients[0].item(),
            "intercept": coefficients[1].item(),
        }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(results, handle, indent=2)
    header = (f"{'run|axis':52s} {'obsCV':>7s} {'predCV':>7s} {'r':>7s} {'rho':>7s} "
              f"{'R2raw':>8s} {'R2fit':>7s} {'slope':>7s}")
    print(header)
    for key, row in results.items():
        print(f"{key:52s} {row['observed_cv']:7.3f} {row['predicted_cv']:7.3f} "
              f"{row['pearson_r']:7.3f} {row['spearman_rho']:7.3f} {row['r2_raw']:8.3f} "
              f"{row['r2_after_global_affine']:7.3f} {row['slope']:7.3f}")


if __name__ == "__main__":
    main()
