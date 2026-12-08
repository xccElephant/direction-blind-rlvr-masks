#!/usr/bin/env python
"""What does the bf16 update-mask Jaccard actually respond to?

Builds synthetic pairs of runs with a known share of common signal and measures the
cross-run Jaccard of their bf16 update masks against the magnitude-conditioned baseline
(masks independent inside every (tensor, W_0 binade) cell).

Per tensor, with N_A, N_B the displacements of the two shuffled-reward seeds (pure Adam
noise, cosine ~0) and S_A, S_B those of the two SFT seeds (signal dominated, cosine ~0.95),
each rescaled to the norm of N_A:

    dW_A = sqrt(1 - s) * N_A + sqrt(s) * S_A,    dW_B = sqrt(1 - s) * N_B + sqrt(s) * S_B

so the fp32 cosine of the pair grows from ~0 (s = 0) to ~0.95 (s = 1) at a fixed
displacement norm. The same readouts are computed for the real pairs passed with --pairs.

Review round 2 showed that fp32 cosine is the wrong x-axis: real RL pairs sit 4.5-6.2x above
the synthetic curve when read at equal cosine. Two extra arms isolate why, by splitting the
shared signal into the part that shares a direction and the part that shares a magnitude
profile:

    direction-only  dW_A = mix_A,                 dW_B = |N_B| * sign-and-shape of mix_B
    magnitude-only  dW_A = |mix_A| * sign(N_A),   dW_B = |mix_B| * sign(N_B)

The magnitude-only arm shares no direction (its signs come from independent noise) and the
direction-only arm shares no magnitude profile. Reading J - Mag on both says which of the two
the mask is sensitive to, and corr(|dW_A|, |dW_B|) is reported as the alternative x-axis.
"""

import argparse
import json
import math
import os

import torch
from safetensors import safe_open

from analyze_geometry import DELTA_ROOT, LINEAR_TYPES, W0_PATH, float_exponent, tensor_type


def centre_in_cells(values, exponent, binade_sizes):
    """Subtract the per-binade mean, so correlations ignore the shared W_0 magnitude map."""
    totals = torch.zeros(256, dtype=torch.float64, device=values.device)
    totals.index_add_(0, exponent, values.double())
    return values.double() - (totals / binade_sizes.clamp(min=1))[exponent]


def pair_counts(w0, mask_a, mask_b, exponent, binade_sizes):
    """Jaccard counts plus the Bernoulli and magnitude-conditioned expectations."""
    numel = w0.numel()
    density_a = mask_a.double().mean().item()
    density_b = mask_b.double().mean().item()
    cell_a = torch.bincount(exponent[mask_a], minlength=256).double() / binade_sizes.clamp(min=1)
    cell_b = torch.bincount(exponent[mask_b], minlength=256).double() / binade_sizes.clamp(min=1)
    return {
        "inter": (mask_a & mask_b).sum().item(),
        "union": (mask_a | mask_b).sum().item(),
        "bern_inter": numel * density_a * density_b,
        "bern_union": numel * (density_a + density_b - density_a * density_b),
        "mag_inter": (binade_sizes * cell_a * cell_b).sum().item(),
        "mag_union": (binade_sizes * (cell_a + cell_b - cell_a * cell_b)).sum().item(),
    }


def summarize(totals):
    jaccard = totals["inter"] / totals["union"]
    bernoulli = totals["bern_inter"] / totals["bern_union"]
    magnitude = totals["mag_inter"] / totals["mag_union"]
    return {
        "cosine": totals["dot"] / math.sqrt(totals["sq_a"] * totals["sq_b"]),
        "abs_r": totals["abs_dot"] / math.sqrt(totals["abs_sq_a"] * totals["abs_sq_b"])
        if totals["abs_sq_a"] > 0 and totals["abs_sq_b"] > 0 else float("nan"),
        "jaccard": jaccard,
        "bernoulli": bernoulli,
        "magnitude": magnitude,
        "excess_over_magnitude": jaccard - magnitude,
        "share_of_gap_explained": (magnitude - bernoulli) / (jaccard - bernoulli),
        "visible_frac_a": totals["visible_a"] / totals["numel"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise", default="shuffled_seed0@50,shuffled_seed1@50")
    parser.add_argument("--signal", default="sft_seed0@10,sft_seed1@10")
    parser.add_argument("--shares", default="0,0.02,0.05,0.1,0.2,0.3,0.5,0.7,1.0")
    parser.add_argument("--pairs", default="true_seed0@50|true_seed1@50,true_seed0@50|shuffled_seed0@50,"
                        "shuffled_seed0@50|shuffled_seed1@50,sft_seed0@50|sft_seed1@50,"
                        "sft_seed0@10|sft_seed1@10,bigbatch_true_seed0@50|bigbatch_true_seed1@50,"
                        "bigbatch_true_seed0@25|bigbatch_true_seed1@25,true_seed0@100|true_seed1@100")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--w0-path", default=W0_PATH)
    parser.add_argument("--delta-root", default=DELTA_ROOT)
    parser.add_argument("--decompose-share", type=float, default=0.5,
                        help="share at which to run the direction-only / magnitude-only arms")
    parser.add_argument("--out", default="results/detection_power.json")
    args = parser.parse_args()
    device = torch.device(args.device)
    shares = [float(s) for s in args.shares.split(",")]
    noise = args.noise.split(",")
    signal = args.signal.split(",")
    real_pairs = [pair.split("|") for pair in args.pairs.split(",")]
    labels = sorted(set(noise + signal + [label for pair in real_pairs for label in pair]))
    labels = [label for label in labels if os.path.exists(
        os.path.join(args.delta_root, label.split("@")[0], f"delta_step{int(label.split('@')[1]):04d}.safetensors"))]
    real_pairs = [pair for pair in real_pairs if pair[0] in labels and pair[1] in labels]

    keys = ("inter", "union", "bern_inter", "bern_union", "mag_inter", "mag_union",
            "dot", "sq_a", "sq_b", "abs_dot", "abs_sq_a", "abs_sq_b", "visible_a", "numel")
    synthetic = {share: dict.fromkeys(keys, 0.0) for share in shares}
    real = {f"{a}|{b}": dict.fromkeys(keys, 0.0) for a, b in real_pairs}
    # Decomposition arms, at one share, to attribute the mask's response.
    decomposed = {name: dict.fromkeys(keys, 0.0)
                  for name in ("direction_only", "magnitude_only")}

    handles = {}
    for label in labels:
        run, step = label.split("@")
        handles[label] = safe_open(os.path.join(args.delta_root, run, f"delta_step{int(step):04d}.safetensors"), "pt")
    with safe_open(args.w0_path, "pt") as base:
        names = [name for name in sorted(base.keys()) if tensor_type(name) in LINEAR_TYPES]
        for number, name in enumerate(names):
            w0 = base.get_tensor(name).to(device)
            w0f = w0.float()
            exponent = float_exponent(w0).flatten().long()
            binade_sizes = torch.bincount(exponent, minlength=256).double()
            deltas = {label: handles[label].get_tensor(name).to(device) for label in labels}

            def accumulate(totals, delta_a, delta_b):
                mask_a = ((w0f + delta_a).to(torch.bfloat16) != w0).flatten()
                mask_b = ((w0f + delta_b).to(torch.bfloat16) != w0).flatten()
                for key, value in pair_counts(w0, mask_a, mask_b, exponent, binade_sizes).items():
                    totals[key] += value
                totals["dot"] += (delta_a * delta_b).sum(dtype=torch.float64).item()
                totals["sq_a"] += delta_a.pow(2).sum(dtype=torch.float64).item()
                totals["sq_b"] += delta_b.pow(2).sum(dtype=torch.float64).item()
                # Centred within each binade, so corr(|dW_A|, |dW_B|) measures agreement
                # beyond what the shared W_0 binade map already forces.
                centred_a = centre_in_cells(delta_a.abs().flatten(), exponent, binade_sizes)
                centred_b = centre_in_cells(delta_b.abs().flatten(), exponent, binade_sizes)
                totals["abs_dot"] += (centred_a * centred_b).sum().item()
                totals["abs_sq_a"] += centred_a.pow(2).sum().item()
                totals["abs_sq_b"] += centred_b.pow(2).sum().item()
                totals["visible_a"] += mask_a.sum().item()
                totals["numel"] += w0.numel()

            noise_a, noise_b = deltas[noise[0]], deltas[noise[1]]
            scale = noise_a.norm()
            signal_a = deltas[signal[0]] * (scale / deltas[signal[0]].norm())
            signal_b = deltas[signal[1]] * (scale / deltas[signal[1]].norm())
            noise_b = noise_b * (scale / noise_b.norm())
            for share in shares:
                mix_a = math.sqrt(1 - share) * noise_a + math.sqrt(share) * signal_a
                mix_b = math.sqrt(1 - share) * noise_b + math.sqrt(share) * signal_b
                accumulate(synthetic[share], mix_a, mix_b)
                if share == args.decompose_share:
                    # Direction kept, magnitude profile replaced by the noise run's own.
                    accumulate(decomposed["direction_only"],
                               mix_a, torch.sign(mix_b) * noise_b.abs())
                    # Magnitude profile kept, direction destroyed by independent noise signs.
                    accumulate(decomposed["magnitude_only"],
                               mix_a.abs() * torch.sign(noise_a),
                               mix_b.abs() * torch.sign(noise_b))
            for label_a, label_b in real_pairs:
                accumulate(real[f"{label_a}|{label_b}"], deltas[label_a], deltas[label_b])
            if number % 40 == 0:
                print(f"{number + 1}/{len(names)} {name}", flush=True)

    results = {
        "noise": noise,
        "signal": signal,
        "decompose_share": args.decompose_share,
        "synthetic": {str(share): summarize(totals) for share, totals in synthetic.items()},
        "decomposed": {name: summarize(totals) for name, totals in decomposed.items()},
        "real": {pair: summarize(totals) for pair, totals in real.items()},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(results, handle, indent=2)
    for share, row in results["synthetic"].items():
        print("synthetic", share, {k: round(v, 4) for k, v in row.items()})
    for name, row in results["decomposed"].items():
        print("decomposed", name, {k: round(v, 4) for k, v in row.items()})
    for pair, row in results["real"].items():
        print("real", pair, {k: round(v, 4) for k, v in row.items()})


if __name__ == "__main__":
    main()
