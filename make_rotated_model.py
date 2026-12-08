#!/usr/bin/env python
"""Function-preserving weight interventions of 2511.08567 (Sec. 4.3, Appendix D) on MiniCPM5-2B.

The paper rotates the per-head value/output spaces ("Rotate") and relabels attention
heads ("Permute") in selected layers, trains RLVR from the edited model, and reports
that the update overlap with an unedited run collapses to random in the edited layers.
It reads this as causal evidence that pretrained geometry steers RL updates.

Rounding a noise update to bf16 makes the same prediction with no reward involved: the
edit changes the elementwise magnitude map, and bf16 visibility follows the magnitude
map. This script builds the edited checkpoint so that both a real-reward and a
shuffled-reward run can start from it.

Edits (PyTorch nn.Linear stores weight as (out, in)):
* Rotate, with one Haar-random orthogonal R (head_dim x head_dim) shared by all heads:
  v_proj.weight <- blockdiag(R)^T @ v_proj.weight      (rotates each value head)
  o_proj.weight <- o_proj.weight @ blockdiag(R)        (undoes it on every query head)
  RoPE acts on q/k only, so attention is unchanged in exact arithmetic.
* Permute: swap the two KV heads (rows of k_proj / v_proj), move the matching groups of
  query heads (rows of q_proj) and the matching columns of o_proj.
The edited weights are rounded back to bf16, so the function changes by bf16 rounding
only; the script reports the resulting next-token KL on a few prompts.
"""

import argparse
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SNAPSHOT = os.environ.get("RL_BASE_MODEL_DIR", "models/MiniCPM5-2B")
W0_FILE = "model-00000-of-00001.safetensors"
HEAD_DIM = 128
N_Q_HEADS = 16
N_KV_HEADS = 2


def block_diagonal(rotation: torch.Tensor, blocks: int) -> torch.Tensor:
    return torch.block_diag(*([rotation] * blocks))


def head_permutation(order: list, rows_per_head: int) -> torch.Tensor:
    """Index vector that moves head order[i] to position i."""
    return torch.cat([torch.arange(head * rows_per_head, (head + 1) * rows_per_head) for head in order])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=SNAPSHOT, help="local directory of the base checkpoint")
    parser.add_argument("--rotate-layers", default="20,25")
    parser.add_argument("--permute-layers", default="20")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=os.path.join(os.environ.get("RL_MERGED_ROOT", "merged"), "rotated_l20rp_l25r"))
    args = parser.parse_args()
    generator = torch.Generator().manual_seed(args.seed)
    rotate_layers = {int(x) for x in args.rotate_layers.split(",") if x}
    permute_layers = {int(x) for x in args.permute_layers.split(",") if x}

    with safe_open(os.path.join(args.base_model, W0_FILE), "pt") as handle:
        weights = {name: handle.get_tensor(name) for name in handle.keys()}

    for layer in sorted(rotate_layers | permute_layers):
        prefix = f"model.layers.{layer}.self_attn."
        q = weights[prefix + "q_proj.weight"].double()
        k = weights[prefix + "k_proj.weight"].double()
        v = weights[prefix + "v_proj.weight"].double()
        o = weights[prefix + "o_proj.weight"].double()
        if layer in rotate_layers:
            gaussian = torch.randn(HEAD_DIM, HEAD_DIM, generator=generator, dtype=torch.float64)
            orthogonal, upper = torch.linalg.qr(gaussian)
            rotation = orthogonal * torch.sign(torch.diagonal(upper))  # Haar-distributed
            v = block_diagonal(rotation, N_KV_HEADS).T @ v
            o = o @ block_diagonal(rotation, N_Q_HEADS)
        if layer in permute_layers:
            kv_order = list(reversed(range(N_KV_HEADS)))
            group = N_Q_HEADS // N_KV_HEADS
            q_order = [kv * group + i for kv in kv_order for i in range(group)]
            kv_index = head_permutation(kv_order, HEAD_DIM)
            q_index = head_permutation(q_order, HEAD_DIM)
            k = k[kv_index]
            v = v[kv_index]
            q = q[q_index]
            o = o[:, q_index]
        for name, value in (("q_proj", q), ("k_proj", k), ("v_proj", v), ("o_proj", o)):
            weights[prefix + name + ".weight"] = value.to(torch.bfloat16)

    os.makedirs(args.out, exist_ok=True)
    for name in os.listdir(args.base_model):
        if name != W0_FILE:
            shutil.copy(os.path.join(args.base_model, name), args.out)
    save_file(weights, os.path.join(args.out, W0_FILE), metadata={"format": "pt"})

    # Function check: next-token distributions of the original and edited models.
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    texts = [
        "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May.",
        "The derivative of x squared is two x, so the slope of the tangent line at x = 3 is",
        "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    ]
    batch = tokenizer(texts, return_tensors="pt", padding=True)
    log_probs = []
    for path in (args.base_model, args.out):
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
        with torch.no_grad():
            logits = model(**batch).logits
        log_probs.append(torch.log_softmax(logits.double(), dim=-1))
    mask = batch["attention_mask"].bool()
    kl = (log_probs[0].exp() * (log_probs[0] - log_probs[1])).sum(-1)[mask]
    agree = (log_probs[0].argmax(-1) == log_probs[1].argmax(-1))[mask].float().mean()
    print(f"next-token KL original||edited: mean {kl.mean().item():.3e}, max {kl.max().item():.3e}; argmax agreement {agree.item():.4f}")


if __name__ == "__main__":
    main()
