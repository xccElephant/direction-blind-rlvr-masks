#!/usr/bin/env python
"""How far does the magnitude null hold as the batch, and with it the gradient SNR, grows?

Review round 2 asked for at least three batch points and a kill condition: if the excess of
the Jaccard over the magnitude-conditioned null grows as a power law in batch size, and the
extrapolation to a production RLVR batch puts the explained share under 90%, the claim fails
in the regime that matters.

Two fits are reported.

  1. Excess versus batch, on same-config seed pairs at matched displacement. This is the
     extrapolation the kill condition asks for.
  2. Excess versus corr(|dW|), pooling every pair measured in this project, including the
     five public checkpoints. Section B2b established corr(|dW|) as the axis the mask
     responds to, so this says whether batch acts on the excess through anything other than
     that axis.

The explained share follows from the excess because the magnitude null and the Bernoulli
baseline barely move: explained = (Mag - Bern) / (Mag - Bern + excess).
"""

import json
import math

# (batch prompts/step, corr(|dW|), excess, explained share). Same config, seed pairs only,
# each at the step closest to a common displacement. The 96-prompt point is read at step 7,
# which is where its visible fraction becomes comparable to the others.
BATCH_POINTS = [
    (6, 0.0359, 0.0072, 0.9810),
    (24, 0.0654, 0.0135, 0.9644),
    (48, 0.1683, 0.0343, 0.9200),
    (96, 0.1150, 0.0234, 0.9527),
]

# Pairs measured anywhere in the project, grouped by model family.
CORR_POINTS = {
    "MiniCPM5-2B (controlled)": [
        (0.0000, 0.0004), (0.0028, 0.0009), (0.0172, 0.0037), (0.0281, 0.0056),
        (0.0323, 0.0078), (0.0338, 0.0069), (0.0359, 0.0072), (0.0654, 0.0135),
        (0.0851, 0.0166), (0.1282, 0.0299), (0.1683, 0.0343), (0.8294, 0.2635),
    ],
    "DS-R1-Distill-Qwen-1.5B (public)": [
        (0.0076, 0.0009), (0.0156, 0.0022), (0.0917, 0.0153), (0.1622, 0.0202),
        (0.5142, 0.1069),
    ],
}

# The two points above corr = 0.5 are the SFT pair and the lineage-nested checkpoint pair.
# Both are far outside the range any RL seed pair reaches, so the fits are reported with and
# without them.
RL_ONLY_CUTOFF = 0.5

# Magnitude null and Bernoulli baseline, averaged over the measured pairs. Used to turn an
# extrapolated excess back into an explained share.
MAGNITUDE = 0.43
BERNOULLI = 0.05


def power_fit(xs, ys):
    log_x = [math.log(x) for x in xs]
    log_y = [math.log(y) for y in ys]
    n = len(xs)
    mean_x = sum(log_x) / n
    mean_y = sum(log_y) / n
    slope = (sum((a - mean_x) * (b - mean_y) for a, b in zip(log_x, log_y))
             / sum((a - mean_x) ** 2 for a in log_x))
    intercept = mean_y - slope * mean_x
    residual = sum((b - (intercept + slope * a)) ** 2 for a, b in zip(log_x, log_y))
    total = sum((b - mean_y) ** 2 for b in log_y)
    return slope, math.exp(intercept), 1 - residual / total


def proportional_fit(points):
    """Least squares through the origin, y = c x, plus its R^2 about the mean."""
    numerator = sum(x * y for x, y in points)
    denominator = sum(x * x for x, _ in points)
    slope = numerator / denominator
    mean_y = sum(y for _, y in points) / len(points)
    residual = sum((y - slope * x) ** 2 for x, y in points)
    total = sum((y - mean_y) ** 2 for _, y in points)
    return slope, 1 - residual / total


def affine_fit(points):
    """Ordinary least squares y = a + b x. The intercept is the zero-signal floor."""
    count = len(points)
    mean_x = sum(x for x, _ in points) / count
    mean_y = sum(y for _, y in points) / count
    slope = (sum((x - mean_x) * (y - mean_y) for x, y in points)
             / sum((x - mean_x) ** 2 for x, _ in points))
    intercept = mean_y - slope * mean_x
    residual = sum((y - (intercept + slope * x)) ** 2 for x, y in points)
    total = sum((y - mean_y) ** 2 for _, y in points)
    return intercept, slope, 1 - residual / total


def explained_from_excess(excess):
    gap = MAGNITUDE - BERNOULLI
    return gap / (gap + excess)


def main():
    results = {}

    batches = [point[0] for point in BATCH_POINTS]
    corr_exp, corr_pre, corr_r2 = power_fit(batches, [point[1] for point in BATCH_POINTS])
    exc_exp, exc_pre, exc_r2 = power_fit(batches, [point[2] for point in BATCH_POINTS])
    ratios = [point[2] / point[1] for point in BATCH_POINTS]
    mean_ratio = sum(ratios) / len(ratios)
    spread = (sum((ratio - mean_ratio) ** 2 for ratio in ratios) / (len(ratios) - 1)) ** 0.5
    results["excess_over_corr"] = {"per_batch": dict(zip(batches, ratios)),
                                   "mean": mean_ratio, "sd": spread}
    print(f"excess/corr across {len(BATCH_POINTS)} batch points spanning "
          f"{max(batches) // min(batches)}x: {mean_ratio:.4f} +/- {spread:.4f}")
    for batch, ratio in zip(batches, ratios):
        print(f"  B={batch:3d}  {ratio:.3f}")
    print()
    results["batch_power_law"] = {
        "points": BATCH_POINTS,
        "corr": {"exponent": corr_exp, "prefactor": corr_pre, "r2": corr_r2},
        "excess": {"exponent": exc_exp, "prefactor": exc_pre, "r2": exc_r2},
    }
    print(f"corr(|dW|) ~ {corr_pre:.5f} * B^{corr_exp:.3f}   R2={corr_r2:.4f}")
    print(f"excess     ~ {exc_pre:.5f} * B^{exc_exp:.3f}   R2={exc_r2:.4f}")

    target = (MAGNITUDE - BERNOULLI) * (1 / 0.9 - 1)
    crossing = (target / exc_pre) ** (1 / exc_exp)
    results["batch_power_law"]["excess_at_90pct"] = target
    results["batch_power_law"]["batch_at_90pct"] = crossing
    print(f"\nexplained share falls to 90% at excess {target:.4f}, i.e. B ~ {crossing:.0f} "
          f"prompts/step")
    for batch in (128, 512, 1024):
        excess = exc_pre * batch ** exc_exp
        share = explained_from_excess(excess)
        results["batch_power_law"].setdefault("extrapolation", {})[batch] = {
            "excess": excess, "explained": share}
        corr = corr_pre * batch ** corr_exp
        results["batch_power_law"]["extrapolation"][batch]["corr"] = corr
        flag = "  <- corr > 1, the power law cannot hold here" if corr > 1 else ""
        print(f"  B={batch:5d}  corr {corr:.3f}  excess {excess:.4f}  "
              f"explained {100 * share:.1f}%{flag}")

    # corr(|dW|) is a correlation, so the power law has to bend before it reaches 1.
    corr_limit = (1.0 / corr_pre) ** (1 / corr_exp)
    results["batch_power_law"]["batch_where_corr_hits_one"] = corr_limit
    print(f"\ncorr(|dW|) would reach 1 at B ~ {corr_limit:.0f}, so the extrapolation above "
          f"is an upper bound,\nnot a prediction. The public checkpoints are the direct "
          f"read at production batch.")

    print("\nexcess versus corr(|dW|), fitted through the origin:")
    for family, points in CORR_POINTS.items():
        slope, r2 = proportional_fit(points)
        results.setdefault("excess_vs_corr", {})[family] = {
            "n": len(points), "slope": slope, "r2": r2}
        print(f"  {family:34s} n={len(points):2d}  excess = {slope:.4f} * corr   R2={r2:.4f}")

    print("\nsame data with an intercept, and with the two points above "
          f"corr = {RL_ONLY_CUTOFF} removed\n(those are the SFT pair and the lineage-nested "
          "checkpoint pair, both far outside any RL seed pair):")
    for family, points in CORR_POINTS.items():
        restricted = [point for point in points if point[0] < RL_ONLY_CUTOFF]
        full = affine_fit(points)
        trimmed = affine_fit(restricted)
        results.setdefault("excess_vs_corr_affine", {})[family] = {
            "all": {"n": len(points), "intercept": full[0], "slope": full[1], "r2": full[2]},
            "rl_only": {"n": len(restricted), "intercept": trimmed[0], "slope": trimmed[1],
                        "r2": trimmed[2]},
        }
        print(f"  {family:34s} all     n={len(points):2d}  "
              f"excess = {full[0]:+.5f} + {full[1]:.4f}*corr  R2={full[2]:.4f}")
        print(f"  {'':34s} trimmed n={len(restricted):2d}  "
              f"excess = {trimmed[0]:+.5f} + {trimmed[1]:.4f}*corr  R2={trimmed[2]:.4f}")

    with open("results/batch_scaling.json", "w") as handle:
        json.dump(results, handle, indent=2)


if __name__ == "__main__":
    main()
