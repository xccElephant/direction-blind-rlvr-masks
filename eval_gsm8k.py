#!/usr/bin/env python
"""Held-out GSM8K test accuracy of the final checkpoints of each arm.

The training reward is measured on fresh training prompts, but at temperature 1.0
and on the policy that is still being updated. This script merges W_0 + delta into a
bf16 checkpoint (the same round-to-nearest view that the bf16 autocast forward pass
used during training) and scores greedy decoding on the 1319 GSM8K test problems with
the training prompt and the training answer checker.

The SFT arm trains on raw GSM8K solutions, which end in "#### <answer>" and never use
\\boxed{}. For that arm the checker also accepts the "####" answer (--accept-hash).

Usage: python eval_gsm8k.py --labels base,true_seed0@100,... --out results/gsm8k_test.json
"""

import argparse
import json
import os
import shutil

import torch
from datasets import load_dataset
from safetensors import safe_open
from safetensors.torch import save_file

from grpo_shuffled import build_prompt, extract_final_number, gold_answer

SNAPSHOT = os.environ.get("RL_BASE_MODEL_DIR", "models/MiniCPM5-2B")
W0_FILE = "model-00000-of-00001.safetensors"
DELTA_ROOT = os.environ.get("RL_DELTA_ROOT", "deltas/minicpm5_2b")
MERGED_ROOT = os.environ.get("RL_MERGED_ROOT", "merged")


def merged_checkpoint(label: str, base_model: str, delta_root: str, merged_root: str) -> str:
    """Directory of a bf16 checkpoint holding W_0 + delta for `label` (the base snapshot for 'base')."""
    if label == "base":
        return base_model
    out_dir = os.path.join(merged_root, label.replace("@", "_step"))
    if os.path.exists(os.path.join(out_dir, W0_FILE)):
        return out_dir
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(base_model):
        if name != W0_FILE:
            shutil.copy(os.path.join(base_model, name), out_dir)
    run, step = label.split("@")
    delta_path = os.path.join(delta_root, run, f"delta_step{int(step):04d}.safetensors")
    merged = {}
    with safe_open(os.path.join(base_model, W0_FILE), "pt") as base, safe_open(delta_path, "pt") as delta:
        for name in base.keys():
            merged[name] = (base.get_tensor(name).float() + delta.get_tensor(name)).to(torch.bfloat16)
    save_file(merged, os.path.join(out_dir, W0_FILE), metadata={"format": "pt"})
    return out_dir


def predicted_answer(text: str, accept_hash: bool):
    """\\boxed{} answer as in training; optionally fall back to the GSM8K '#### answer' format."""
    predicted = extract_final_number(text)
    if predicted is None and accept_hash and "####" in text:
        predicted = extract_final_number(text.split("####")[-1], require_boxed=False)
    return predicted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--base-model", default=SNAPSHOT, help="local directory of the base checkpoint")
    parser.add_argument("--delta-root", default=DELTA_ROOT)
    parser.add_argument("--merged-root", default=MERGED_ROOT)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--accept-hash", action="store_true")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    test = load_dataset("openai/gsm8k", "main", split="test")
    prompts = [build_prompt(tokenizer, example["question"]) for example in test]
    golds = [gold_answer(example) for example in test]
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    suffix = "#hash" if args.accept_hash else ""
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for label in args.labels.split(","):
        key = label + suffix
        if key in results:
            continue
        llm = LLM(model=merged_checkpoint(label, args.base_model, args.delta_root, args.merged_root),
                  dtype="bfloat16", gpu_memory_utilization=args.gpu_memory_utilization,
                  max_model_len=2048, seed=0)
        outputs = llm.generate(prompts, sampling)
        correct = 0
        truncated = 0
        for output, gold in zip(outputs, golds):
            completion = output.outputs[0]
            predicted = predicted_answer(completion.text, args.accept_hash)
            correct += int(gold is not None and predicted is not None and abs(predicted - gold) < 1e-4)
            truncated += int(completion.finish_reason == "length")
        results[key] = {"accuracy": correct / len(golds), "n": len(golds), "truncated": truncated / len(golds)}
        print(key, results[key], flush=True)
        with open(args.out, "w") as handle:
            json.dump(results, handle, indent=2)
        del llm
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
