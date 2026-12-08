#!/usr/bin/env python
"""Weight-geometry readouts for the zero-signal control runs.

Published RLVR weight-space claims (2505.11711, 2511.08567) rest on a handful of
readouts computed from (W_0, W_t):

* bf16 update sparsity: the share of coordinates whose stored bf16 value did not
  change (Def. 2.1 of 2511.08567);
* cross-run consistency of the update mask, compared against an
  independent-Bernoulli baseline p q / (p + q - p q);
* row / column "stripes" in the update mask;
* overlap of the update mask with principal weights (top-alpha entries of the
  rank-k SVD reconstruction of W_0) and with low-magnitude weights
  (bottom-alpha entries of |W_0|), compared against alpha;
* spectral drift (normalized spectral shift) and rotation of the top-k
  singular subspaces.

This script computes the same readouts for every snapshot given on the command
line, plus nulls that keep the bf16 rounding geometry of W_0 fixed:

* Within-tensor permutation null. A bf16 value in the binade
  [2^(E-127), 2^(E-126)) changes iff |delta| > 2^(E-135), i.e. iff the fp32
  exponent of delta is >= E - 8. If the displacement values of a tensor were
  reassigned to coordinates at random, coordinate (i, j) would be visible with
  probability q(E_ij) = P(exponent(delta) >= E_ij - 8). The null uses only the
  binade map of W_0 and the histogram of |delta| in the tensor, never the
  location of any update. It gives an expected visible fraction, expected
  row / column densities, and a cross-run Jaccard baseline.
* Magnitude-conditioned Jaccard baseline: the two masks are independent inside
  every (tensor, binade) cell, with each run's observed density in that cell.

It also reports fp32 quantities that a bf16 mask cannot see: cosine similarity
and sign agreement between the displacements of two runs, the overlap of the
largest fp32 displacements with the principal and low-magnitude masks, and the
share of the fp32 displacement energy inside the top-k singular subspaces of W_0.

Spectral metrics run on the CPU in float64: fp32 singular values are not precise
enough for spectral shifts of order 1e-6, and float64 SVD on the H20 is ~4x slower
than on the host.
"""

import argparse
import itertools
import json
import math
import os
import re
import time
from collections import defaultdict
from contextlib import ExitStack

import torch
from safetensors import safe_open

W0_PATH = (
    os.environ.get("RL_W0_PATH", "models/MiniCPM5-2B/model-00000-of-00001.safetensors")
)
DELTA_ROOT = os.environ.get("RL_DELTA_ROOT", "deltas/minicpm5_2b")
LINEAR_TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def tensor_type(name: str) -> str:
    if name.endswith(".bias"):
        return "bias"
    if "embed_tokens" in name:
        return "embed"
    if name.startswith("lm_head"):
        return "lm_head"
    if "norm" in name:
        return "norm"
    for linear_type in LINEAR_TYPES:
        if linear_type in name:
            return linear_type
    return "other"


def layer_index(name: str) -> int:
    match = re.search(r"layers\.(\d+)\.", name)
    return int(match.group(1)) if match else -1


def float_exponent(values: torch.Tensor) -> torch.Tensor:
    """Biased binary exponent (0..255). fp32 and bf16 share the same 8-bit exponent field."""
    if values.dtype == torch.bfloat16:
        return (values.view(torch.int16).to(torch.int32) >> 7) & 0xFF
    return (values.view(torch.int32) >> 23) & 0xFF


def top_count_mask(scores: torch.Tensor, sorted_scores: torch.Tensor, count: int) -> torch.Tensor:
    """Mask of the `count` largest entries; `sorted_scores` is `scores` sorted ascending.

    Ties at the threshold are included. (torch.kthvalue on one large CUDA slice is
    roughly 100x slower than a full sort, hence the pre-sorted input.)
    """
    if count <= 0:
        return torch.zeros_like(scores, dtype=torch.bool)
    return scores >= sorted_scores[scores.numel() - count]


def bottom_count_mask(scores: torch.Tensor, sorted_scores: torch.Tensor, count: int) -> torch.Tensor:
    """Mask of the `count` smallest entries; `sorted_scores` is `scores` sorted ascending."""
    if count <= 0:
        return torch.zeros_like(scores, dtype=torch.bool)
    return scores <= sorted_scores[count - 1]


def pearson(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.double() - x.double().mean()
    y = y.double() - y.double().mean()
    denominator = math.sqrt(x.pow(2).sum().item() * y.pow(2).sum().item())
    if denominator == 0:
        return float("nan")
    return (x * y).sum().item() / denominator


def explained_variance(observed: torch.Tensor, predicted: torch.Tensor) -> float:
    """R^2 of `predicted` as a parameter-free prediction of `observed`."""
    observed = observed.double()
    total = (observed - observed.mean()).pow(2).sum().item()
    if total == 0:
        return float("nan")
    return 1.0 - (observed - predicted.double()).pow(2).sum().item() / total


def subspace_angles_deg(basis_a: torch.Tensor, basis_b: torch.Tensor) -> torch.Tensor:
    """Principal angles between two column-orthonormal bases, via sines (stable for small angles)."""
    residual = basis_b - basis_a @ (basis_a.T @ basis_b)
    sines = torch.linalg.svdvals(residual).clamp(max=1.0)
    return torch.rad2deg(torch.arcsin(sines))


def accumulate(target: dict, sums: dict, means: dict) -> None:
    """Add summable statistics, and finite per-tensor values that are averaged later."""
    for key, value in sums.items():
        target[key] += value
    for key, value in means.items():
        if math.isfinite(value):
            target[f"{key}__sum"] += value
            target[f"{key}__n"] += 1


def averaged(stats: dict) -> dict:
    return {
        key[: -len("__sum")]: stats[key] / stats[key[: -len("__sum")] + "__n"]
        for key in stats
        if key.endswith("__sum")
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshots", required=True, help="comma-separated run@step labels")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--principal", action="store_true", help="principal / low-magnitude overlaps")
    parser.add_argument("--principal-rank", type=int, default=64)
    parser.add_argument("--alphas", default="0.1,0.5")
    parser.add_argument("--spectral-layers", default="", help="comma-separated layer indices")
    parser.add_argument("--spectral-k", type=int, default=64)
    parser.add_argument("--name-filter", default=None, help="regex; only matching tensors")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--cpu-threads", type=int, default=32)
    parser.add_argument("--w0-path", default=W0_PATH, help="base checkpoint (one or more safetensors files, comma-separated)")
    parser.add_argument("--delta-root", default=DELTA_ROOT)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(0)
    snapshots = args.snapshots.split(",")
    paths = {}
    for label in snapshots:
        run, step = label.split("@")
        paths[label] = os.path.join(args.delta_root, run, f"delta_step{int(step):04d}.safetensors")
    pairs = list(itertools.combinations(snapshots, 2))
    alphas = [float(a) for a in args.alphas.split(",")]
    spectral_layers = {int(x) for x in args.spectral_layers.split(",") if x}

    single = defaultdict(lambda: defaultdict(float))  # (label, group) -> statistic -> sum
    paired = defaultdict(lambda: defaultdict(float))  # (pair label, group) -> statistic -> sum
    principal = defaultdict(lambda: defaultdict(float))  # (label, group) -> statistic -> sum
    binades = {}  # (label, group) -> per-binade [size, visible, null-expected visible]
    per_tensor = []
    spectral = []
    # Exponent threshold for visibility of a change to a bf16 value in binade E.
    binade_rule = (torch.arange(256, device=device) - 8).clamp(min=0)

    start_time = time.time()
    with ExitStack() as stack:
        base_files = [stack.enter_context(safe_open(path, "pt", device="cpu")) for path in args.w0_path.split(",")]
        base_of = {name: handle for handle in base_files for name in handle.keys()}
        handles = {
            label: stack.enter_context(safe_open(path, "pt", device="cpu"))
            for label, path in paths.items()
        }
        names = sorted(base_of)
        if args.name_filter:
            names = [name for name in names if re.search(args.name_filter, name)]

        for tensor_number, name in enumerate(names):
            kind = tensor_type(name)
            layer = layer_index(name)
            is_linear = kind in LINEAR_TYPES
            groups = ["all", kind] + (["linear"] if is_linear else [])
            w0 = base_of[name].get_tensor(name).to(device)
            w0f = w0.float()
            numel = w0.numel()
            w0_abs = w0f.abs().flatten()
            w0_abs_sorted = torch.sort(w0_abs).values
            w0_exponent = float_exponent(w0).flatten().long()
            binade_sizes = torch.bincount(w0_exponent, minlength=256).double()
            w0_sq = w0f.pow(2).sum(dtype=torch.float64).item()
            record = {"name": name, "type": kind, "layer": layer, "numel": numel, "snap": {}, "pair": {}}

            deltas, masks, cell_density, null_density = {}, {}, {}, {}
            top1_masks, fp32_masks, row_abs, col_abs = {}, {}, {}, {}
            for label in snapshots:
                delta = handles[label].get_tensor(name).to(device)
                deltas[label] = delta
                flat = delta.flatten()
                mask = ((w0f + delta).to(torch.bfloat16) != w0).flatten()
                masks[label] = mask
                visible = int(mask.sum().item())
                nonzero = flat != 0
                delta_exponent = float_exponent(flat).long()

                # Permutation null. survival[k] = number of nonzero deltas with exponent >= k,
                # so q(E) = survival[E - 8] / numel is the visibility probability in binade E.
                exponent_hist = torch.bincount(delta_exponent[nonzero], minlength=256).double()
                survival = exponent_hist.flip(0).cumsum(0).flip(0)
                null_density[label] = survival[binade_rule] / numel
                null_visible = (binade_sizes * null_density[label]).sum().item()
                rule_mask = nonzero & (delta_exponent >= (w0_exponent - 8))
                rule_mismatch = int((rule_mask != mask).sum().item())

                visible_per_binade = torch.bincount(w0_exponent[mask], minlength=256).double()
                cell_density[label] = visible_per_binade / binade_sizes.clamp(min=1)
                for group in groups:
                    if (label, group) not in binades:
                        binades[(label, group)] = torch.zeros(3, 256, dtype=torch.float64, device=device)
                    binades[(label, group)] += torch.stack(
                        [binade_sizes, visible_per_binade, binade_sizes * null_density[label]]
                    )

                # AUC of "smaller binade => more likely visible", with ties inside a binade.
                negatives = binade_sizes - visible_per_binade
                negatives_above = negatives.flip(0).cumsum(0).flip(0) - negatives
                auc = float("nan")
                if 0 < visible < numel:
                    auc_numerator = (visible_per_binade * (negatives_above + 0.5 * negatives)).sum().item()
                    auc = auc_numerator / (visible * (numel - visible))

                # Magnitude-only predictor: the `visible` smallest |W_0| entries.
                predicted = bottom_count_mask(w0_abs, w0_abs_sorted, visible)
                predicted_inter = int((predicted & mask).sum().item())
                predicted_union = int((predicted | mask).sum().item())

                abs_delta = flat.abs()
                abs_delta_sorted = torch.sort(abs_delta).values
                fp32_masks[label] = top_count_mask(abs_delta, abs_delta_sorted, visible)
                top1_masks[label] = top_count_mask(abs_delta, abs_delta_sorted, max(1, round(0.01 * numel)))
                del abs_delta_sorted

                sums = {
                    "numel": numel,
                    "visible": visible,
                    "changed_fp32": int(nonzero.sum().item()),
                    "delta_sq": flat.pow(2).sum(dtype=torch.float64).item(),
                    "w0_sq": w0_sq,
                    "null_visible": null_visible,
                    "rule_mismatch": rule_mismatch,
                    "predicted_inter": predicted_inter,
                    "predicted_union": predicted_union,
                }
                means = {"auc": auc}
                snap_record = {
                    "visible_frac": visible / numel,
                    "null_visible_frac": null_visible / numel,
                    "rel": math.sqrt(sums["delta_sq"] / max(w0_sq, 1e-30)),
                    "changed_frac": sums["changed_fp32"] / numel,
                    "auc": auc,
                    "predicted_jaccard": predicted_inter / max(predicted_union, 1),
                }
                if is_linear:
                    # Row / column stripes: observed mask densities against the densities the
                    # permutation null predicts from the binade map of W_0 alone.
                    rows, cols = w0.shape
                    observed = mask.view(rows, cols).double()
                    expected = null_density[label][w0_exponent].view(rows, cols)
                    for axis, dim in (("row", 1), ("col", 0)):
                        observed_density = observed.mean(dim)
                        expected_density = expected.mean(dim)
                        means[f"{axis}_r"] = pearson(observed_density, expected_density)
                        means[f"{axis}_r2"] = explained_variance(observed_density, expected_density)
                        means[f"{axis}_cv"] = (
                            observed_density.std() / observed_density.mean().clamp(min=1e-30)
                        ).item()
                        snap_record[f"{axis}_r"] = means[f"{axis}_r"]
                        snap_record[f"{axis}_r2"] = means[f"{axis}_r2"]
                    row_abs[label] = delta.abs().mean(dim=1)
                    col_abs[label] = delta.abs().mean(dim=0)
                if kind in ("embed", "lm_head"):
                    snap_record["rows_changed_frac"] = (delta != 0).any(dim=1).float().mean().item()
                for group in groups:
                    accumulate(single[(label, group)], sums, means)
                record["snap"][label] = snap_record

            for label_a, label_b in pairs:
                mask_a, mask_b = masks[label_a], masks[label_b]
                flat_a, flat_b = deltas[label_a].flatten(), deltas[label_b].flatten()
                density_a = mask_a.sum().item() / numel
                density_b = mask_b.sum().item() / numel
                cell_a, cell_b = cell_density[label_a], cell_density[label_b]
                null_a, null_b = null_density[label_a], null_density[label_b]
                both_moved = (flat_a != 0) & (flat_b != 0)
                same_sign = both_moved & ((flat_a > 0) == (flat_b > 0))
                sums = {
                    "inter": int((mask_a & mask_b).sum().item()),
                    "union": int((mask_a | mask_b).sum().item()),
                    "bern_inter": numel * density_a * density_b,
                    "bern_union": numel * (density_a + density_b - density_a * density_b),
                    "mag_inter": (binade_sizes * cell_a * cell_b).sum().item(),
                    "mag_union": (binade_sizes * (cell_a + cell_b - cell_a * cell_b)).sum().item(),
                    "null_inter": (binade_sizes * null_a * null_b).sum().item(),
                    "null_union": (binade_sizes * (null_a + null_b - null_a * null_b)).sum().item(),
                    "dot": (flat_a * flat_b).sum(dtype=torch.float64).item(),
                    "sq_a": flat_a.pow(2).sum(dtype=torch.float64).item(),
                    "sq_b": flat_b.pow(2).sum(dtype=torch.float64).item(),
                    "both_moved": int(both_moved.sum().item()),
                    "same_sign": int(same_sign.sum().item()),
                    "top1_inter": int((top1_masks[label_a] & top1_masks[label_b]).sum().item()),
                    "top1_union": int((top1_masks[label_a] | top1_masks[label_b]).sum().item()),
                }
                means = {"abs_r": pearson(flat_a.abs(), flat_b.abs())}
                if is_linear:
                    means["row_abs_r"] = pearson(row_abs[label_a], row_abs[label_b])
                    means["col_abs_r"] = pearson(col_abs[label_a], col_abs[label_b])
                pair_label = f"{label_a}|{label_b}"
                for group in groups:
                    accumulate(paired[(pair_label, group)], sums, means)
                record["pair"][pair_label] = {
                    "jaccard": sums["inter"] / max(sums["union"], 1),
                    "bern": sums["bern_inter"] / max(sums["bern_union"], 1e-30),
                    "mag": sums["mag_inter"] / max(sums["mag_union"], 1e-30),
                    "null": sums["null_inter"] / max(sums["null_union"], 1e-30),
                    "cosine": sums["dot"] / math.sqrt(max(sums["sq_a"] * sums["sq_b"], 1e-300)),
                    **means,
                }

            if args.principal and is_linear:
                left, singular, right = torch.linalg.svd(w0f, full_matrices=False)
                rank = args.principal_rank
                score = ((left[:, :rank] * singular[:rank]) @ right[:rank]).abs().flatten()
                score_sorted = torch.sort(score).values
                record["principal"] = {}
                null_maps = {label: null_density[label][w0_exponent] for label in snapshots}
                for alpha in alphas:
                    count = int(round(alpha * numel))
                    references = {
                        "princ": top_count_mask(score, score_sorted, count),
                        "low": bottom_count_mask(w0_abs, w0_abs_sorted, count),
                    }
                    references["princ_not_low"] = references["princ"] & ~references["low"]
                    for ref_name, reference in references.items():
                        key = f"a{alpha}_{ref_name}"
                        reference_size = int(reference.sum().item())
                        for group in groups:
                            principal[("_reference", group)][f"{key}_size"] += reference_size
                            principal[("_reference", group)][f"{key}_numel"] += numel
                        for label in snapshots:
                            bf16_inter = int((masks[label] & reference).sum().item())
                            fp32_inter = int((fp32_masks[label] & reference).sum().item())
                            # Expected |M ∩ R| under the permutation null; normalized by the
                            # expected |M| when the totals are summarized.
                            null_inter = null_maps[label][reference].sum().item()
                            for group in groups:
                                principal[(label, group)][f"{key}_bf16_inter"] += bf16_inter
                                principal[(label, group)][f"{key}_fp32_inter"] += fp32_inter
                                principal[(label, group)][f"{key}_null_inter"] += null_inter
                            record["principal"].setdefault(label, {})[key] = {
                                "bf16": bf16_inter / max(int(masks[label].sum().item()), 1),
                                "fp32": fp32_inter / max(int(fp32_masks[label].sum().item()), 1),
                                "null": null_inter / max(null_maps[label].sum().item(), 1e-30),
                                "baseline": reference_size / numel,
                            }
                for label in snapshots:
                    for group in groups:
                        principal[(label, group)]["bf16_size"] += int(masks[label].sum().item())
                        principal[(label, group)]["fp32_size"] += int(fp32_masks[label].sum().item())
                        principal[(label, group)]["null_size"] += null_maps[label].sum().item()

            if layer in spectral_layers and is_linear:
                k = args.spectral_k
                base64 = w0f.double().cpu()
                rows, cols = base64.shape
                left0, sing0, right0 = torch.linalg.svd(base64, full_matrices=False)
                for label in snapshots:
                    delta64 = deltas[label].double().cpu()
                    stored = (w0f + deltas[label]).to(torch.bfloat16).double().cpu()
                    visible_delta = stored - base64
                    random_delta = torch.randn_like(base64) * (visible_delta.norm() / math.sqrt(numel))
                    entry = {"name": name, "type": kind, "layer": layer, "snapshot": label}
                    for variant, perturbed in (("observed", stored), ("isotropic_null", base64 + random_delta)):
                        left_t, sing_t, right_t = torch.linalg.svd(perturbed, full_matrices=False)
                        angles_left = subspace_angles_deg(left0[:, :k], left_t[:, :k])
                        angles_right = subspace_angles_deg(right0[:k].T, right_t[:k].T)
                        entry[variant] = {
                            "nss": ((sing_t - sing0).norm() / sing0.norm()).item(),
                            "angle_left_mean": angles_left.mean().item(),
                            "angle_left_max": angles_left.max().item(),
                            "angle_right_mean": angles_right.mean().item(),
                            "angle_right_max": angles_right.max().item(),
                        }
                    for variant, displacement in (("observed", visible_delta), ("isotropic_null", random_delta)):
                        spectral_norm = torch.linalg.svdvals(displacement)[0].item()
                        entry[variant]["stable_rank"] = displacement.pow(2).sum().item() / max(spectral_norm**2, 1e-300)
                    delta_energy = delta64.pow(2).sum().item()
                    entry["fp32_stable_rank"] = delta_energy / max(torch.linalg.svdvals(delta64)[0].item() ** 2, 1e-300)
                    entry["fp32_left_energy"] = (left0[:, :k].T @ delta64).pow(2).sum().item() / delta_energy
                    entry["fp32_right_energy"] = (delta64 @ right0[:k].T).pow(2).sum().item() / delta_energy
                    entry["left_energy_baseline"] = k / rows
                    entry["right_energy_baseline"] = k / cols
                    entry["rel_visible"] = (visible_delta.norm() / base64.norm()).item()
                    entry["rel_fp32"] = (delta64.norm() / base64.norm()).item()
                    spectral.append(entry)

            per_tensor.append(record)
            if tensor_number % 20 == 0:
                print(f"[{time.time() - start_time:7.1f}s] {tensor_number + 1}/{len(names)} {name}", flush=True)

    results = {"tag": args.tag, "snapshots": snapshots, "principal_rank": args.principal_rank,
               "single": {}, "pairs": {}, "principal": {}, "binades": {}}
    for (label, group), stats in single.items():
        results["single"].setdefault(label, {})[group] = {
            "numel": stats["numel"],
            "visible_frac": stats["visible"] / stats["numel"],
            "null_visible_frac": stats["null_visible"] / stats["numel"],
            "rule_mismatch_frac": stats["rule_mismatch"] / stats["numel"],
            "changed_frac_fp32": stats["changed_fp32"] / stats["numel"],
            "rel": math.sqrt(stats["delta_sq"] / max(stats["w0_sq"], 1e-30)),
            "predicted_jaccard": stats["predicted_inter"] / max(stats["predicted_union"], 1),
            **averaged(stats),
        }
    for (pair_label, group), stats in paired.items():
        results["pairs"].setdefault(pair_label, {})[group] = {
            "jaccard": stats["inter"] / max(stats["union"], 1),
            "bern_baseline": stats["bern_inter"] / max(stats["bern_union"], 1e-30),
            "magnitude_baseline": stats["mag_inter"] / max(stats["mag_union"], 1e-30),
            "null_baseline": stats["null_inter"] / max(stats["null_union"], 1e-30),
            "cosine": stats["dot"] / math.sqrt(max(stats["sq_a"] * stats["sq_b"], 1e-300)),
            "sign_agreement": stats["same_sign"] / max(stats["both_moved"], 1),
            "top1_jaccard": stats["top1_inter"] / max(stats["top1_union"], 1),
            **averaged(stats),
        }
    for (label, group), stats in principal.items():
        if label == "_reference":
            continue
        summary = {}
        for alpha in alphas:
            for ref_name in ("princ", "low", "princ_not_low"):
                key = f"a{alpha}_{ref_name}"
                reference = principal[("_reference", group)]
                summary[key] = {
                    "bf16_overlap": stats[f"{key}_bf16_inter"] / max(stats["bf16_size"], 1),
                    "fp32_overlap": stats[f"{key}_fp32_inter"] / max(stats["fp32_size"], 1),
                    "null_overlap": stats[f"{key}_null_inter"] / max(stats["null_size"], 1e-30),
                    "random_baseline": reference[f"{key}_size"] / max(reference[f"{key}_numel"], 1),
                }
        results["principal"].setdefault(label, {})[group] = summary
    for (label, group), table in binades.items():
        occupied = table[0] > 0
        results["binades"].setdefault(label, {})[group] = {
            "exponent": torch.nonzero(occupied).flatten().tolist(),
            "size": table[0][occupied].tolist(),
            "visible": table[1][occupied].tolist(),
            "null_visible": table[2][occupied].tolist(),
        }
    results["spectral"] = spectral
    results["per_tensor"] = per_tensor

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{args.tag}.json")
    with open(out_path, "w") as handle:
        json.dump(results, handle)
    print(f"wrote {out_path} in {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    main()
