"""Positive control for the zero-signal test: SFT on human-written GSM8K solutions.

The shuffled-reward arm can only show that a weight-geometry metric fails to tell
real-reward GRPO apart from Adam noise. That reading is meaningful only if the same
metric does separate a run whose update is known to be signal-dominated. Off-policy
SFT is that run: in pilot measurements its Adam update sat up to twice above
the zero-signal floor while GRPO sat on it.

Same optimizer, learning rate, token normalisation, prompt pool, fp32 master
weights and weight-snapshot schedule as grpo_shuffled.py. Each step sees
prompts_per_step * group_size distinct GSM8K problems, the same number of sequences
as one GRPO step.
"""

import argparse
import json
import os
import random
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo_shuffled import build_prompt, displacement_stats, optimizer_lag_stats, save_delta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="openbmb/MiniCPM5-2B")
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--prompts-per-step", type=int, default=6)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--out", required=True)
    parser.add_argument("--save-delta-steps", default="")
    parser.add_argument("--delta-dir", default=None)
    args = parser.parse_args()
    save_steps = {int(s) for s in args.save_delta_steps.split(",") if s}
    if save_steps:
        os.makedirs(args.delta_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda"

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, trust_remote_code=True
    ).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    reference = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    reference.eval()
    for param in reference.parameters():
        param.requires_grad_(False)

    baseline = {
        name: param.detach().to(torch.bfloat16).clone()
        for name, param in model.named_parameters()
    }

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=1e-8,
        weight_decay=0.0,
    )

    dataset = load_dataset("openai/gsm8k", "main", split="train")
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    cursor = 0
    sequences_per_step = args.prompts_per_step * args.group_size

    records = []
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    for step in range(1, args.steps + 1):
        step_start = time.time()
        if cursor + sequences_per_step > len(indices):
            random.shuffle(indices)
            cursor = 0
        batch = [dataset[indices[cursor + i]] for i in range(sequences_per_step)]
        cursor += sequences_per_step

        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_tokens = 0
        entropy_sum = 0.0
        kl_sum = 0.0
        n_scored = 0

        for start in range(0, len(batch), args.micro_batch):
            chunk = batch[start : start + args.micro_batch]
            input_rows, mask_rows = [], []
            for example in chunk:
                prompt_ids = tokenizer(
                    build_prompt(tokenizer, example["question"]), add_special_tokens=False
                ).input_ids
                target_ids = tokenizer(
                    example["answer"] + tokenizer.eos_token, add_special_tokens=False
                ).input_ids
                input_rows.append(prompt_ids + target_ids)
                mask_rows.append([0] * len(prompt_ids) + [1] * len(target_ids))
            max_len = max(len(row) for row in input_rows)
            input_ids = torch.full(
                (len(chunk), max_len), tokenizer.pad_token_id, device=device, dtype=torch.long
            )
            loss_mask = torch.zeros((len(chunk), max_len), device=device)
            for row, (ids, mask) in enumerate(zip(input_rows, mask_rows)):
                input_ids[row, : len(ids)] = torch.tensor(ids, device=device)
                loss_mask[row, : len(mask)] = torch.tensor(mask, device=device, dtype=torch.float)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids).logits[:, :-1]
                targets = input_ids[:, 1:]
                mask = loss_mask[:, 1:]
                logprobs = torch.log_softmax(logits.float(), dim=-1)
                token_logprob = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                # Summed over supervised tokens, normalised later by the global token
                # count exactly as in the GRPO arms.
                loss = -(token_logprob * mask).sum()

            loss.backward()
            total_tokens += mask.sum().item()

            with torch.no_grad():
                entropy = -(logprobs.exp() * logprobs).sum(-1)
                entropy_sum += (entropy * mask).sum().item()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ref_logits = reference(input_ids).logits[:, :-1]
                ref_logprobs = torch.log_softmax(ref_logits.float(), dim=-1)
                kl = (logprobs.exp() * (logprobs - ref_logprobs)).sum(-1)
                kl_sum += (kl * mask).sum().item()
                n_scored += mask.sum().item()

        if total_tokens > 0:
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.div_(total_tokens)

        stats = optimizer_lag_stats(model, optimizer, args.beta2, step)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        optimizer.step()

        record = {
            "step": step,
            "entropy": entropy_sum / max(n_scored, 1),
            "kl_to_base": kl_sum / max(n_scored, 1),
            "grad_norm_preclip": grad_norm,
            "tokens": total_tokens,
            "seconds": time.time() - step_start,
            **stats,
        }
        if step % args.eval_every == 0 or step == 1:
            record.update(displacement_stats(model, baseline))
        if step in save_steps:
            save_delta(
                model, baseline, os.path.join(args.delta_dir, f"delta_step{step:04d}.safetensors")
            )
        records.append(record)

        with open(args.out, "w") as handle:
            json.dump({"args": vars(args), "records": records}, handle, indent=2)

        print(
            f"step {step:4d} H={record['entropy']:.4f} KL={record['kl_to_base']:.5f} "
            f"g_rms={record.get('grad_rms', float('nan')):.3e} "
            f"upd/lr={record.get('update_rms_per_lr', float('nan')):.4f} "
            f"({record['seconds']:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
