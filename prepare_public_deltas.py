#!/usr/bin/env python
"""Turn public RL checkpoints into displacement files that analyze_geometry.py can read.

2511.08567 (Table 2) measures cross-run update consistency on five public RL runs that
all start from DeepSeek-R1-Distill-Qwen-1.5B. Four of them are stored in float32, so
W_rl - W_0 is the exact optimizer displacement, not a bf16-rounded one. This script
writes that displacement (fp32) for every tensor of the base model, and reports
whether each fp32 checkpoint really carries sub-bf16 information (a bf16 checkpoint
that was merely upcast would have all 16 low mantissa bits equal to zero).

The Nemotron "main" branch was overwritten by the ProRL-v2 upload (2025-07-23), so
ProRL v1 is downloaded from commit b89048893f95 into the "-v1" folder.
"""

import argparse
import glob
import json
import os

import torch
from safetensors import safe_open
from safetensors.torch import save_file

CKPT_ROOT = os.environ.get("RL_PUBLIC_CKPT_ROOT", "public_ckpts")
BASE = "DeepSeek-R1-Distill-Qwen-1.5B"
RUNS = [
    "DeepScaleR-1.5B-Preview",
    "DeepCoder-1.5B-Preview",
    "Archer-Code-1.5B",
    "Nemotron-Research-Reasoning-Qwen-1.5B-v1",
    "Nemotron-Research-Reasoning-Qwen-1.5B-v2",
]
OUT_ROOT = os.environ.get("RL_PUBLIC_DELTA_ROOT", "deltas/public_ds15b")


def tensor_locations(checkpoint_dir: str) -> dict:
    """Map tensor name -> shard path."""
    locations = {}
    for path in sorted(glob.glob(os.path.join(checkpoint_dir, "*.safetensors"))):
        with safe_open(path, "pt") as handle:
            for name in handle.keys():
                locations[name] = path
    return locations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default=",".join(RUNS))
    parser.add_argument("--ckpt-root", default=CKPT_ROOT)
    parser.add_argument("--out-root", default=OUT_ROOT)
    args = parser.parse_args()
    os.makedirs(args.out_root, exist_ok=True)
    base_locations = tensor_locations(os.path.join(args.ckpt_root, BASE))
    report_path = os.path.join(args.out_root, "prepare_report.json")
    report = json.load(open(report_path)) if os.path.exists(report_path) else {}
    for run in args.runs.split(","):
        run_locations = tensor_locations(os.path.join(args.ckpt_root, run))
        missing = sorted(set(base_locations) - set(run_locations))
        deltas = {}
        stored_dtypes = set()
        fp32_values = 0
        upcast_values = 0
        for name, base_path in sorted(base_locations.items()):
            if name not in run_locations:
                continue
            with safe_open(base_path, "pt") as handle:
                w0 = handle.get_tensor(name)
            with safe_open(run_locations[name], "pt") as handle:
                w_rl = handle.get_tensor(name)
            stored_dtypes.add(str(w_rl.dtype))
            if w_rl.dtype == torch.float32:
                low_bits = w_rl.view(torch.int32) & 0xFFFF
                fp32_values += w_rl.numel()
                upcast_values += int((low_bits == 0).sum().item())
            deltas[name] = (w_rl.float() - w0.float()).contiguous()
        out_dir = os.path.join(args.out_root, run)
        os.makedirs(out_dir, exist_ok=True)
        save_file(deltas, os.path.join(out_dir, "delta_step0000.safetensors"))
        report[run] = {
            "stored_dtypes": sorted(stored_dtypes),
            "tensors": len(deltas),
            "missing_from_run": missing,
            "fp32_values": fp32_values,
            "share_bf16_representable": upcast_values / fp32_values if fp32_values else None,
        }
        print(run, json.dumps(report[run]), flush=True)
    with open(report_path, "w") as handle:
        json.dump(report, handle, indent=2)


if __name__ == "__main__":
    main()
