"""GRPO with an optional within-group reward shuffle: a zero-signal control.

A set of published claims describes how RLVR moves weights: it only touches a
sparse subnetwork, it leaves the spectrum nearly unchanged, it avoids the
principal weight directions, and its footprint is consistent across seeds. All
of those are measured on real RLVR runs over a few hundred optimizer steps.

Adam with beta1 = 0.9 produces a characteristic update-magnitude curve and a
random-walk displacement profile whenever gradients are zero-mean, regardless of
what is being optimized. Earlier pilot GRPO runs sit on that zero-signal curve
to within a few percent, which raises a question
those papers never test: how much of the reported "RL geometry" is the geometry
of Adam noise rather than of the reward signal?

This script answers it by permuting rewards within each group before computing
advantages. The permutation preserves the group reward distribution, the
advantage magnitudes, and the count of zero-variance groups, while making the
expected gradient of every batch exactly zero. Everything else -- rollouts,
optimizer, learning rate, token normalization -- is unchanged.

If the weight-shape metrics of the shuffled arm match the real-reward arm within
seed variation, the published geometric characterizations describe Adam noise at
this step budget. If they separate, the geometry is reward-driven and this line
of inquiry closes.
"""

import argparse
import json
import math
import os
import random
import re
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ANSWER_RE = re.compile(r"(-?\d[\d,]*\.?\d*)")


def extract_final_number(text: str, require_boxed: bool = True):
    """Pull the answer out of a completion.

    The reward requires an explicit \\boxed{} answer. Falling back to "last
    number in the text" produces false positives on truncated completions, which
    would make the reward partly a measure of whether generation hit the token
    cap rather than whether the model solved the problem.
    """
    candidates = re.findall(r"\\boxed\{([^}]*)\}", text)
    if not candidates and not require_boxed:
        candidates = ANSWER_RE.findall(text)
    if not candidates:
        return None
    raw = candidates[-1].replace(",", "").rstrip(".")
    nums = ANSWER_RE.findall(raw)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def gold_answer(example: dict):
    return extract_final_number(example["answer"].split("####")[-1], require_boxed=False)


@torch.no_grad()
def optimizer_lag_stats(model, optimizer, beta2: float, step: int) -> dict:
    """Compare the current gradient scale against Adam's second-moment estimate.

    Returns sums of squares aggregated over all trainable tensors so that the
    ratios below are true global RMS values, not averages of per-tensor ratios.
    """
    grad_sq = 0.0
    vhat_sum = 0.0
    update_sq = 0.0
    n_elem = 0
    bias_correction2 = 1.0 - beta2 ** max(step, 1)

    for group in optimizer.param_groups:
        eps = group.get("eps", 1e-8)
        for param in group["params"]:
            if param.grad is None:
                continue
            grad = param.grad.detach().float()
            grad_sq += grad.pow(2).sum().item()
            n_elem += grad.numel()
            state = optimizer.state.get(param, {})
            if "exp_avg_sq" in state:
                vhat = state["exp_avg_sq"].detach().float() / bias_correction2
                vhat_sum += vhat.sum().item()
                denom = vhat.sqrt().add_(eps)
                exp_avg = state["exp_avg"].detach().float()
                bias_correction1 = 1.0 - group["betas"][0] ** max(step, 1)
                update_sq += (exp_avg / bias_correction1 / denom).pow(2).sum().item()

    if n_elem == 0:
        return {}
    grad_rms = math.sqrt(grad_sq / n_elem)
    stats = {"grad_rms": grad_rms, "grad_norm": math.sqrt(grad_sq)}
    if vhat_sum > 0:
        vhat_rms = math.sqrt(vhat_sum / n_elem)
        stats["vhat_rms"] = vhat_rms
        # lag_ratio ~ 1 means v tracks the current gradient scale. Values well
        # below 1 mean v is anchored to larger past gradients, so every step is
        # scaled down relative to what the current gradient would warrant.
        stats["lag_ratio"] = grad_rms / vhat_rms
        stats["update_rms_per_lr"] = math.sqrt(update_sq / n_elem)
    return stats


@torch.no_grad()
def displacement_stats(model, baseline: dict) -> dict:
    """Parameter displacement from initialization, in absolute and relative terms."""
    delta_sq = 0.0
    base_sq = 0.0
    changed = 0
    changed_bf16 = 0
    total = 0
    for name, param in model.named_parameters():
        if name not in baseline:
            continue
        start = baseline[name].to(param.device, torch.float32)
        delta = param.detach().float() - start
        delta_sq += delta.pow(2).sum().item()
        base_sq += start.pow(2).sum().item()
        changed += (delta != 0).sum().item()
        # What a bf16 checkpoint (and the bf16 autocast matmuls) can see.
        changed_bf16 += (param.detach().to(torch.bfloat16) != baseline[name]).sum().item()
        total += delta.numel()
    return {
        "delta_l2": math.sqrt(delta_sq),
        "relative_delta": math.sqrt(delta_sq / max(base_sq, 1e-12)),
        "fraction_changed": changed / max(total, 1),
        "fraction_changed_bf16": changed_bf16 / max(total, 1),
    }


@torch.no_grad()
def save_delta(model, baseline: dict, path: str) -> None:
    """Write the fp32 displacement W_t - W_0 of every parameter to a safetensors file.

    Tensors are copied to the host before the subtraction so no GPU memory is allocated.
    """
    delta = {
        name: param.detach().cpu() - baseline[name].cpu().float()
        for name, param in model.named_parameters()
        if name in baseline
    }
    save_file(delta, path)


def build_prompt(tokenizer, question: str) -> str:
    messages = [
        {
            "role": "user",
            "content": (
                f"{question}\n\nSolve this step by step, then give the final "
                "numeric answer inside \\boxed{}."
            ),
        }
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="openbmb/MiniCPM5-2B")
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--prompts-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--gen-chunk", type=int, default=0,
                        help="prompts per generate call; 0 keeps the whole step in one call")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument(
        "--shuffle-rewards",
        action="store_true",
        help="Permute rewards within each group, making the expected gradient zero.",
    )
    parser.add_argument(
        "--save-delta-steps",
        default="",
        help="Comma-separated steps at which to save the fp32 weight displacement.",
    )
    parser.add_argument("--delta-dir", default=None)
    parser.add_argument(
        "--update-mask",
        default=None,
        help="safetensors file of boolean per-parameter masks. Coordinates outside the "
             "mask keep their initial value, which tests whether the subnetwork a "
             "published analysis identifies is the one that matters for training.",
    )
    args = parser.parse_args()
    save_steps = {int(s) for s in args.save_delta_steps.split(",") if s}
    if save_steps:
        os.makedirs(args.delta_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda"

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # fp32 master weights. The bf16 round-to-nearest floor would otherwise
    # silently discard small updates and contaminate the displacement readout.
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

    # Zeroing the gradient outside the mask freezes those coordinates exactly: Adam's
    # first and second moments stay at zero there for every step, so the update is zero
    # rather than merely small. Parameters absent from the mask file stay fully trainable
    # in every arm, so the arms differ only in the masked tensors.
    update_mask = {}
    if args.update_mask:
        with safe_open(args.update_mask, "pt") as handle:
            for name in handle.keys():
                update_mask[name] = handle.get_tensor(name).to(device)
        kept = sum(int(m.sum()) for m in update_mask.values())
        covered = sum(m.numel() for m in update_mask.values())
        print(f"update mask: {kept}/{covered} = {kept / covered:.4f} of covered parameters "
              f"trainable, over {len(update_mask)} tensors", flush=True)

    dataset = load_dataset("openai/gsm8k", "main", split="train")
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    cursor = 0

    log_path = args.out
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    records = []

    for step in range(1, args.steps + 1):
        step_start = time.time()
        if cursor + args.prompts_per_step > len(indices):
            random.shuffle(indices)
            cursor = 0
        batch = [dataset[indices[cursor + i]] for i in range(args.prompts_per_step)]
        cursor += args.prompts_per_step

        prompts = [build_prompt(tokenizer, ex["question"]) for ex in batch]
        golds = [gold_answer(ex) for ex in batch]

        # Release last step's gradients before generation; only optimizer.step used them.
        optimizer.zero_grad(set_to_none=True)

        # Rollouts: group_size samples per prompt at temperature 1.0. All prompts
        # go through left-padded generate calls; generation is dominated by per-token
        # Python overhead, so batching is close to free. Past about 48 prompts per step the
        # single call can exceed GPU memory, so --gen-chunk splits it into
        # several calls. The split changes nothing about the resulting batch: every prompt
        # still contributes group_size samples to the same optimizer step.
        model.eval()
        sequences, prompt_lengths, rewards = [], [], []
        chunk_size = args.gen_chunk or args.prompts_per_step
        with torch.no_grad():
            for chunk_start in range(0, len(prompts), chunk_size):
                chunk_prompts = prompts[chunk_start : chunk_start + chunk_size]
                encoded = tokenizer(chunk_prompts, return_tensors="pt", padding=True).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model.config.use_cache = True
                    generated = model.generate(
                        **encoded,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=True,
                        temperature=1.0,
                        top_p=1.0,
                        top_k=0,
                        num_return_sequences=args.group_size,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                    model.config.use_cache = False
                padded_prompt_length = encoded["input_ids"].shape[1]
                real_prompt_lengths = encoded["attention_mask"].sum(dim=1).tolist()
                # generate() repeats each prompt group_size times, so rows are prompt-major.
                for row_index, row in enumerate(generated):
                    local_index = row_index // args.group_size
                    gold = golds[chunk_start + local_index]
                    completion = tokenizer.decode(
                        row[padded_prompt_length:], skip_special_tokens=True
                    )
                    predicted = extract_final_number(completion)
                    correct = (
                        gold is not None
                        and predicted is not None
                        and abs(predicted - gold) < 1e-4
                    )
                    # Strip the left padding: the training forward pass runs without an
                    # attention mask, so every kept token must be real.
                    left_pad = padded_prompt_length - real_prompt_lengths[local_index]
                    sequences.append(row[left_pad:])
                    prompt_lengths.append(real_prompt_lengths[local_index])
                    rewards.append(1.0 if correct else 0.0)
                del generated, encoded
        generation_seconds = time.time() - step_start

        reward_tensor = torch.tensor(rewards, device=device).view(
            args.prompts_per_step, args.group_size
        )
        true_reward_mean = float(reward_tensor.mean().item())
        if args.shuffle_rewards:
            # Permute within each group. Group reward composition, advantage
            # magnitudes and the number of zero-variance groups are preserved;
            # only the pairing between a rollout and its reward is destroyed.
            permuted = torch.stack(
                [row[torch.randperm(args.group_size, device=device)]
                 for row in reward_tensor]
            )
            reward_tensor = permuted
        group_mean = reward_tensor.mean(dim=1, keepdim=True)
        group_std = reward_tensor.std(dim=1, keepdim=True)
        advantages = ((reward_tensor - group_mean) / (group_std + 1e-4)).flatten()

        # Policy gradient pass over the rollouts.
        model.train()
        total_tokens = 0
        entropy_sum = 0.0
        kl_sum = 0.0
        n_scored = 0

        order = list(range(len(sequences)))
        for start in range(0, len(order), args.micro_batch):
            chunk = order[start : start + args.micro_batch]
            max_len = max(sequences[i].shape[0] for i in chunk)
            input_ids = torch.full(
                (len(chunk), max_len), tokenizer.pad_token_id, device=device,
                dtype=torch.long,
            )
            loss_mask = torch.zeros((len(chunk), max_len), device=device)
            for row, i in enumerate(chunk):
                seq = sequences[i]
                input_ids[row, : seq.shape[0]] = seq
                completion_start = prompt_lengths[i]
                real = (seq != tokenizer.pad_token_id).nonzero().max().item() + 1
                loss_mask[row, completion_start:real] = 1.0

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids).logits[:, :-1]
                targets = input_ids[:, 1:]
                mask = loss_mask[:, 1:]
                logprobs = torch.log_softmax(logits.float(), dim=-1)
                token_logprob = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                adv = advantages[chunk].unsqueeze(1)
                # REINFORCE on the sampled tokens; the sum is normalized by the
                # global token count so micro-batches contribute proportionally.
                loss = -(adv * token_logprob * mask).sum()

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

        # Normalize the accumulated gradient by the token count.
        if total_tokens > 0:
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.div_(total_tokens)

        stats = optimizer_lag_stats(model, optimizer, args.beta2, step)
        if update_mask:
            for name, param in model.named_parameters():
                if param.grad is not None and name in update_mask:
                    param.grad.mul_(update_mask[name])
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        optimizer.step()

        record = {
            "step": step,
            "reward_mean": true_reward_mean,
            "reward_std_within_group": float(group_std.mean().item()),
            "entropy": entropy_sum / max(n_scored, 1),
            "kl_to_base": kl_sum / max(n_scored, 1),
            "grad_norm_preclip": grad_norm,
            "tokens": total_tokens,
            "seconds": time.time() - step_start,
            "generation_seconds": generation_seconds,
            **stats,
        }
        if step % args.eval_every == 0 or step == 1:
            record.update(displacement_stats(model, baseline))
        if step in save_steps:
            save_delta(
                model, baseline, os.path.join(args.delta_dir, f"delta_step{step:04d}.safetensors")
            )
        records.append(record)

        with open(log_path, "w") as handle:
            json.dump({"args": vars(args), "records": records}, handle, indent=2)

        print(
            f"step {step:4d} reward={record['reward_mean']:.3f} "
            f"H={record['entropy']:.4f} KL={record['kl_to_base']:.5f} "
            f"g_rms={record.get('grad_rms', float('nan')):.3e} "
            f"lag={record.get('lag_ratio', float('nan')):.4f} "
            f"upd/lr={record.get('update_rms_per_lr', float('nan')):.4f} "
            f"({record['seconds']:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
