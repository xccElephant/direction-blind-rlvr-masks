#!/usr/bin/env python
"""Is the residual the magnitude null fails to explain reward-driven shared structure?

The round-3 sign-off argues the headline cannot be "the excess is a direction-blind
function of corr(|dW|)", because corr(|dW|) is itself reward-driven: two true-reward
seeds put their large updates on the same columns, two zero-signal seeds do not. If that
holds, the excess is a damped reading of real shared structure, not an artefact.

This checks it independently of the reviewer's own script. For every linear tensor it
centres |dW| inside each (tensor, W0 binade) cell, averages the centred values down each
column, and correlates the resulting column profiles across two runs. Binade centring is
what removes the shared W0 magnitude map, so anything left is co-location the two runs
agree on beyond what W0 forces.

Row profiles are reported alongside the column profiles because an attention or MLP
projection treats the two axes differently, and a reward-driven effect has no reason to
pick only one of them.
"""

import argparse
import json
import math
import os
from collections import defaultdict

import torch
from safetensors import safe_open

from analyze_geometry import DELTA_ROOT, LINEAR_TYPES, W0_PATH, float_exponent, tensor_type
from detection_power import centre_in_cells


def correlate(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt((a * a).sum().item() * (b * b).sum().item())
    return (a * b).sum().item() / denom if denom > 0 else float("nan")


def profiles(delta, exponent, binade_sizes):
    """Binade-centred |dW|, averaged down columns and across rows."""
    centred = centre_in_cells(delta.abs().flatten(), exponent, binade_sizes).reshape(delta.shape)
    return centred.mean(dim=0), centred.mean(dim=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="true_seed0@50|true_seed1@50,"
                                           "shuffled_seed0@50|shuffled_seed1@50,"
                                           "true_seed0@50|shuffled_seed0@50")
    parser.add_argument("--w0-path", default=W0_PATH)
    parser.add_argument("--delta-root", default=DELTA_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="results/residual_structure.json")
    args = parser.parse_args()
    device = torch.device(args.device)

    pairs = [p.split("|") for p in args.pairs.split(",")]
    labels = sorted({label for pair in pairs for label in pair})
    handles = {}
    for label in labels:
        run, step = label.split("@")
        path = os.path.join(args.delta_root, run, f"delta_step{int(step):04d}.safetensors")
        if not os.path.exists(path):
            raise SystemExit(f"missing snapshot: {path}")
        handles[label] = safe_open(path, "pt")
    w0_handle = safe_open(args.w0_path, "pt")

    per_pair = {f"{a}|{b}": defaultdict(list) for a, b in pairs}
    names = [n for n in w0_handle.keys() if tensor_type(n) in LINEAR_TYPES]
    for index, name in enumerate(sorted(names)):
        if index % 60 == 0:
            print(f"{index + 1}/{len(names)} {name}", flush=True)
        w0 = w0_handle.get_tensor(name).to(device)
        exponent = float_exponent(w0.flatten())
        binade_sizes = torch.bincount(exponent, minlength=256).double()
        cached = {}
        for label in labels:
            if name not in handles[label].keys():
                cached = {}
                break
            cached[label] = profiles(handles[label].get_tensor(name).to(device).float(),
                                     exponent, binade_sizes)
        if not cached:
            continue
        kind = tensor_type(name)
        for a, b in pairs:
            col = correlate(cached[a][0], cached[b][0])
            row = correlate(cached[a][1], cached[b][1])
            if not math.isnan(col):
                per_pair[f"{a}|{b}"][kind].append((col, row))

    summary = {}
    print()
    print(f"{'pair':44s} {'tensor':12s} {'n':>4s} {'col r':>8s} {'row r':>8s}")
    for key, by_kind in per_pair.items():
        summary[key] = {}
        for kind in sorted(by_kind):
            values = sorted(by_kind[kind])
            mid = len(values) // 2
            col_median = values[mid][0]
            rows = sorted(v[1] for v in values)
            row_median = rows[len(rows) // 2]
            summary[key][kind] = {"n": len(values), "col_median": col_median,
                                  "row_median": row_median}
            print(f"{key[:44]:44s} {kind:12s} {len(values):4d} {col_median:+8.3f} {row_median:+8.3f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(summary, handle, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
