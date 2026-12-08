#!/usr/bin/env python
"""Seed-level statistics for the magnitude null on the four-seed sweep.

The pairs inside one arm are not independent observations: with four seeds there are only
four independent training runs behind the six pairs. This reports

  * per-pair-type means for the excess of Jaccard over the magnitude-conditioned null,
  * an exact permutation test over arm labels (all C(8,4) ways of splitting the eight runs
    into two groups of four), which is the only distribution-free test the design supports,
  * a cluster bootstrap that resamples seeds rather than pairs.

Review round 3 pointed out that the permutation test bottoms out at 2/70 by construction, so
two stronger readouts are reported alongside it:

  * a within-run contrast, holding one true run fixed and only changing its partner, which
    keeps the visible fraction and the displacement identical,
  * the separation between the two groups, since a gap with no overlap says more than any
    p-value this design can reach.
"""

import argparse
import itertools
import json
import random
import statistics


def seed_of(label):
    return label.split("@")[0]


def load_pairs(path, metric):
    with open(path) as handle:
        data = json.load(handle)
    values = {}
    for key, row in data["pairs"].items():
        left, right = key.split("|")
        values[frozenset((seed_of(left), seed_of(right)))] = row[metric]
    return values, data


def within_group_mean(values, group):
    picks = [values[frozenset(pair)] for pair in itertools.combinations(sorted(group), 2)
             if frozenset(pair) in values]
    return statistics.fmean(picks) if picks else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="results/seed4_allpairs.json")
    parser.add_argument("--metric", default="excess_over_magnitude")
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--out", default="results/seed4_stats.json")
    args = parser.parse_args()

    values, data = load_pairs(args.pairs, args.metric)
    runs = sorted({seed_of(label) for key in data["pairs"] for label in key.split("|")})
    true_runs = [run for run in runs if "shuffled" not in run]
    shuffled_runs = [run for run in runs if "shuffled" in run]

    groups = {"true-true": "true", "shuffled-shuffled": "shuffled", "true-shuffled": "cross"}
    summary = {}
    for name, arm in groups.items():
        rows = [row for row in data["pairs"].values() if row["arm"] == arm]
        metric = [row[args.metric] for row in rows]
        summary[name] = {
            "n_pairs": len(rows),
            "mean": statistics.fmean(metric),
            "sd": statistics.stdev(metric) if len(metric) > 1 else 0.0,
            "min": min(metric),
            "max": max(metric),
            "cosine_mean": statistics.fmean(row["cosine"] for row in rows),
            "explained_min": min(row["share_of_gap_explained"] for row in rows),
            "explained_max": max(row["share_of_gap_explained"] for row in rows),
        }

    observed = summary["true-true"]["mean"] - summary["shuffled-shuffled"]["mean"]
    extreme = 0
    total = 0
    for group in itertools.combinations(runs, len(true_runs)):
        rest = [run for run in runs if run not in group]
        left = within_group_mean(values, group)
        right = within_group_mean(values, rest)
        if left is None or right is None:
            continue
        total += 1
        if abs(left - right) >= abs(observed) - 1e-12:
            extreme += 1
    permutation = {"statistic": observed, "n_assignments": total, "n_extreme": extreme,
                   "p_two_sided": extreme / total if total else None}

    random.seed(0)
    bootstrap = {}
    for name, pool in (("true-true", true_runs), ("shuffled-shuffled", shuffled_runs)):
        draws = []
        for _ in range(args.bootstrap):
            sample = [random.choice(pool) for _ in pool]
            picks = [values[frozenset((a, b))] for a, b in itertools.combinations(sample, 2)
                     if a != b and frozenset((a, b)) in values]
            if picks:
                draws.append(statistics.fmean(picks))
        draws.sort()
        bootstrap[name] = {
            "n_draws": len(draws),
            "mean": statistics.fmean(draws),
            "ci_lo": draws[int(0.025 * len(draws))],
            "ci_hi": draws[int(0.975 * len(draws)) - 1],
        }

    result = {"metric": args.metric, "summary": summary, "permutation": permutation,
              "cluster_bootstrap": bootstrap}

    # Within-run contrast: same run, same visible fraction, only the partner changes.
    within = {}
    for run in true_runs:
        same_arm = [values[frozenset((run, other))] for other in true_runs
                    if other != run and frozenset((run, other)) in values]
        cross_arm = [values[frozenset((run, other))] for other in shuffled_runs
                     if frozenset((run, other)) in values]
        if same_arm and cross_arm:
            within[run] = {
                "with_true_partner": statistics.fmean(same_arm),
                "with_shuffled_partner": statistics.fmean(cross_arm),
                "ratio": statistics.fmean(same_arm) / statistics.fmean(cross_arm),
            }
    result["within_run_contrast"] = within

    true_values = [row[args.metric] for row in data["pairs"].values() if row["arm"] == "true"]
    other_values = [row[args.metric] for row in data["pairs"].values() if row["arm"] != "true"]
    result["separation"] = {
        "min_true_true": min(true_values),
        "max_other": max(other_values),
        "disjoint": min(true_values) > max(other_values),
        "n_other": len(other_values),
    }

    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=2)

    for name, row in summary.items():
        print(f"{name:20s} n={row['n_pairs']:2d} mean={row['mean']:+.5f} sd={row['sd']:.5f} "
              f"range=[{row['min']:+.5f},{row['max']:+.5f}] cos={row['cosine_mean']:+.3f} "
              f"expl={100 * row['explained_min']:.2f}-{100 * row['explained_max']:.2f}%")
    print(f"permutation: diff={observed:+.5f} p={permutation['p_two_sided']:.4f} "
          f"({extreme}/{total} assignments at least as extreme)")
    for name, row in bootstrap.items():
        print(f"bootstrap {name:18s} mean={row['mean']:+.5f} 95% CI [{row['ci_lo']:+.5f},{row['ci_hi']:+.5f}]")
    print("\nwithin-run contrast (same run, same visible fraction, only the partner changes):")
    for run, row in within.items():
        print(f"  {run:16s} true partner {row['with_true_partner']:+.5f}  "
              f"shuffled partner {row['with_shuffled_partner']:+.5f}  ratio {row['ratio']:5.1f}x")
    separation = result["separation"]
    print(f"separation: min true-true {separation['min_true_true']:+.5f} vs "
          f"max of the other {separation['n_other']} pairs {separation['max_other']:+.5f} "
          f"-> {'disjoint' if separation['disjoint'] else 'overlapping'}")


if __name__ == "__main__":
    main()
