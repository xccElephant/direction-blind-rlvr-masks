#!/usr/bin/env python
"""Does cross-run bf16 footprint agreement survive a magnitude-conditioned null?

Review round 1 asked for the decisive plot on the public RLVR checkpoints: for every pair of
released runs, how much of the gap between the observed update-mask Jaccard and the Bernoulli
(independent-coordinate) baseline is already predicted by a null that only knows each run's
|dW| histogram and the base model's |W_0| binade map.

    share_of_gap_explained = (magnitude_baseline - bernoulli) / (jaccard - bernoulli)

The pre-registered bar: if near-orthogonal pairs (fp32 cosine of the two displacements below
0.1, i.e. no shared training signal) leave more than 10% of that gap unexplained, the claim
"published cross-run footprint consistency is a magnitude artefact" is dead.

Reads the pair statistics already computed by analyze_geometry.py.
"""

import argparse
import json
import os

SHORT = {
    "DeepScaleR-1.5B-Preview": "DeepScaleR",
    "DeepCoder-1.5B-Preview": "DeepCoder",
    "Nemotron-Research-Reasoning-Qwen-1.5B-v1": "ProRL-v1",
    "Nemotron-Research-Reasoning-Qwen-1.5B-v2": "ProRL-v2",
    "Archer-Code-1.5B": "Archer-Code",
}


def short(label):
    return SHORT.get(label.split("@")[0], label.split("@")[0])


def explained(stats):
    jaccard = stats["jaccard"]
    bernoulli = stats.get("bern_baseline", stats.get("bern"))
    magnitude = stats.get("magnitude_baseline", stats.get("mag"))
    gap = jaccard - bernoulli
    return {
        "cosine": stats["cosine"],
        "jaccard": jaccard,
        "bernoulli": bernoulli,
        "magnitude": magnitude,
        "excess_over_magnitude": jaccard - magnitude,
        "share_of_gap_explained": (magnitude - bernoulli) / gap if abs(gap) > 1e-9 else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="results/public_ds15b.json")
    parser.add_argument("--out", default="results/public_pairs_scatter.json")
    parser.add_argument("--scope", default="linear", help="tensor group for the global table")
    parser.add_argument("--orthogonal-cosine", type=float, default=0.1)
    args = parser.parse_args()

    data = json.load(open(args.source))
    global_rows = []
    for key, scopes in data["pairs"].items():
        left, right = key.split("|")
        row = {"pair": f"{short(left)} | {short(right)}"}
        for scope in ("all", args.scope):
            row[scope] = explained(scopes[scope])
        global_rows.append(row)
    global_rows.sort(key=lambda row: row[args.scope]["cosine"])

    # Same readout per tensor, so the relation can be checked inside single matrices rather
    # than only after summing intersections and unions over the whole model.
    per_tensor = []
    for tensor in data["per_tensor"]:
        if tensor["type"] not in ("q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"):
            continue
        for key, stats in tensor["pair"].items():
            left, right = key.split("|")
            row = explained(stats)
            row.update({"pair": f"{short(left)} | {short(right)}", "tensor": tensor["name"],
                        "layer": tensor["layer"], "numel": tensor["numel"]})
            per_tensor.append(row)

    orthogonal = [row for row in per_tensor if abs(row["cosine"]) < args.orthogonal_cosine]
    worst = sorted(orthogonal, key=lambda row: row["share_of_gap_explained"])[:10]

    results = {
        "orthogonal_cosine_threshold": args.orthogonal_cosine,
        "scope": args.scope,
        "global": global_rows,
        "per_tensor_orthogonal": {
            "n": len(orthogonal),
            "min_share_explained": min(row["share_of_gap_explained"] for row in orthogonal),
            "median_share_explained": sorted(
                row["share_of_gap_explained"] for row in orthogonal)[len(orthogonal) // 2],
            "max_excess_over_magnitude": max(row["excess_over_magnitude"] for row in orthogonal),
            "worst_ten": worst,
        },
        "per_tensor": per_tensor,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(results, handle, indent=2)

    header = f"{'pair':26s} {'cos':>7s} {'J':>7s} {'Bern':>7s} {'Mag':>7s} {'J-Mag':>8s} {'expl%':>7s}"
    print(f"-- {args.scope} tensors, whole model")
    print(header)
    for row in global_rows:
        cell = row[args.scope]
        print(f"{row['pair']:26s} {cell['cosine']:7.3f} {cell['jaccard']:7.3f} "
              f"{cell['bernoulli']:7.3f} {cell['magnitude']:7.3f} "
              f"{cell['excess_over_magnitude']:8.4f} {100 * cell['share_of_gap_explained']:7.1f}")
    summary = results["per_tensor_orthogonal"]
    print(f"-- per tensor, |cos| < {args.orthogonal_cosine}: n={summary['n']} "
          f"median explained {100 * summary['median_share_explained']:.1f}% "
          f"min {100 * summary['min_share_explained']:.1f}% "
          f"max excess {summary['max_excess_over_magnitude']:.4f}")


if __name__ == "__main__":
    main()
