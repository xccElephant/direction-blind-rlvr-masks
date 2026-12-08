# Direction-Blind: What bf16 Update Masks Can and Cannot Say About RLVR

Code, public checkpoint audits, controlled GRPO/SFT experiments, summary metrics, and full adversarial review records investigating how `bfloat16` weight-update masks behave under Reinforcement Learning with Verifiable Rewards (RLVR).

> **Core Finding (v5)**
>
> A `bf16` update mask `1[bf16(W_0 + ΔW) != W_0]` is an exact function of `(|ΔW|, W_0)` on the `bf16` grid of `W_0`, with the sole exception set `{|W_0| = 2^k}` (`0.83%`–`0.85%` of coordinates). It is blind to update direction.
>
> Under the exact Table 2 protocol of [arXiv:2511.08567](https://arxiv.org/abs/2511.08567), the `W_0` binade magnitude map alone accounts for **91%–93%** of the cross-run Jaccard gap above the Bernoulli baseline (`98.5%–99.4%` on pairs with near-orthogonal `fp32` update directions). Zero-information i.i.d. Gaussian perturbations reproduce principal-direction avoidance, low-magnitude preference, ~60% of the Table 2 gap, and format-matched sparsity on 4 of 5 public checkpoints.
>
> The remaining gap carries real reward-driven structure in the form of **magnitude co-location** attenuated by the `bf16` grid gain `G(p, W_0)`, following `excess ≈ G(p, W_0) · corr(|ΔW|)` with `G ≈ 0.20–0.22` at visible fraction `p ≲ 0.2`. Because this residual grows with batch size (`10.8%` of the gap at `96` prompts/step) while remaining blind to direction, unsigned `bf16` mask overlap can neither establish nor rule out a shared RLVR subnetwork. Measuring directional alignment from the exact same `bf16` checkpoints requires signed update statistics, which raise Spearman rank correlation with `fp32` cosine from **0.30 to 1.00** at zero extra cost.

---

## Headline Results at a Glance

| Experiment / Audit | Evidence Class | Primary Measurement | Artifact |
|---|---|---|---|
| **Table 2 Protocol (Layer 13, 7 matrices, 10 pairs)** | Frozen-weight diagnostic | Magnitude null explains **90.8%–93.2%** (Def. 2.1) and **91.4%–93.5%** (`bf16`) of the Jaccard gap above Bernoulli | [results/table2_protocol.json](results/table2_protocol.json) |
| **Near-Orthogonal Public Pairs (`\|cos\| < 0.1`, 7 pairs)** | Frozen-weight diagnostic | Magnitude null explains **98.5%–99.4%** of the gap; sole outlier is lineage-nested `DeepScaleR \| DeepCoder` (`69.8%`) | [results/public_pairs_scatter.json](results/public_pairs_scatter.json) |
| **B9 Exact Sign-Invariance Proposition** | Analytic + empirical (11 pairs, 2 models) | Negating real updates (`+0.95 → −0.95` on SFT, `+0.733 → −0.733` on `DeepScaleR \| DeepCoder`, `+0.448 → −0.448` on megabatch@13) moves Jaccard by `≤ 0.0038`; **100.000%** of sign-sensitive visible coordinates lie on `{\|W_0\| = 2^k}` | [results/sign_invariance.json](results/sign_invariance.json), [results/sign_invariance_public.json](results/sign_invariance_public.json), [results/sign_invariance_highcorr.json](results/sign_invariance_highcorr.json) |
| **B11 Reward-Driven Column Co-Location** | Controlled training (causal) | Binade-centered `\|ΔW\|` column-profile cross-seed correlation reaches **+0.50 to +0.70** (`B=6`) and **+0.94 to +0.97** (`B=96`) on `o/gate/up/down` for true rewards, while zero-signal arms stay within **±0.14** | [results/residual_structure.json](results/residual_structure.json) |
| **B12 Masked Subnetwork Training (GSM8K Test, `n=1319`)** | Controlled training (causal) | `subnet` (`8.15%`) **0.9280** vs `binade` (`8.15%`, random per-binade match) **0.9280** (diff `0.0000`, `z = 0.000`) vs `uniform` (`8.15%`) **0.9052** vs full GRPO **0.9162** vs base **0.7862** | [results/subnet_training.json](results/subnet_training.json) |
| **B′ Constructive Signed-Mask Fix** | Frozen-weight + controlled | Across 8 public pairs, Spearman rank correlation with `fp32` cosine jumps from **0.30** (unsigned Jaccard) to **1.00** (signed excess agreement); cleanly separates true GRPO (`+0.078` to `+0.131`) from shuffled (`+0.006` / `−0.013`) | [results/signed_mask_public.json](results/signed_mask_public.json), [results/signed_mask_minicpm.json](results/signed_mask_minicpm.json) |
| **Table 1 Format & Lineage Audit** | Frozen-weight diagnostic | Table 1 mixes Def. 2.1 (`fp32` files) and `bf16` rounding (`ProRL-v2` `24.46%` Def. 2.1 vs `36.34%` `bf16`); `DeepScaleR` & `DeepCoder` share **6,853 bit-identical modified embedding rows** | [results/table1_reproduction.json](results/table1_reproduction.json), [results/lineage_check.json](results/lineage_check.json) |

---

## Mechanism: The bf16 Visibility Rule

A `bfloat16` scalar in binade `E` (`2^E <= |w| < 2^(E+1)`) changes its stored representation after adding `Δw` when `exponent(Δw) >= E - 8` (observed mismatch rate `0.029%` across all 2.5B parameters of MiniCPM5-2B). Because Adam normalizes per-coordinate step sizes independently of `|W_0|`, whether a parameter appears updated in `bf16` depends primarily on `|W_0|` itself.

The exact visibility threshold is already documented in PULSE ([arXiv:2602.03839](https://arxiv.org/abs/2602.03839)) and in Corollary 3.6 of [arXiv:2511.08567](https://arxiv.org/abs/2511.08567). Section 2.3 of arXiv:2511.08567 argues that precision acts merely as an amplifier because `verl` maintains optimizer states in `fp32`, concluding that sparsity and overlap still require a consistent RL optimization bias. All experiments below test that claim directly with `fp32` master weights and show that the storage-grid threshold alone reproduces cross-run overlap on zero-expectation-gradient runs, principal avoidance, low-magnitude preference, and basis-rotation collapse, while removing directional sensitivity almost everywhere.

### Exact Sign-Invariance Proposition (B9)

Let `W_0` be stored in `bf16`. Then the binary update mask `1[bf16(W_0 + ΔW) != W_0]` is an exact function of `(|ΔW|, W_0)` independent of `sign(ΔW)` everywhere except on the binade-boundary set `{|W_0| = 2^k}`, where the downward ULP is half the upward ULP.

- On MiniCPM5-2B (`7` controlled runs), `{|W_0| = 2^k}` covers `0.828%` of parameters and accounts for **100.000%** of the `0.56%`–`0.58%` visible coordinates affected by negating `ΔW`.
- On DeepSeek-R1-Distill-Qwen-1.5B (`5` public RLVR checkpoints), `{|W_0| = 2^k}` covers `0.845%` of parameters and accounts for **100.000%** of the `0.15%`–`0.50%` sign-sensitive visible coordinates.
- Negating real updates (`ΔW -> -ΔW`) or randomizing every coordinate's sign leaves Jaccard and excess overlap `J - Mag` unchanged to 3 decimal places across SFT (`cos +0.950 -> -0.950`, `J` `0.8424 -> 0.8386`), lineage-nested `DeepScaleR | DeepCoder` (`cos +0.733 -> -0.733`, `J` `0.5445 -> 0.5438`), and megabatch GRPO `B=96 @ step 13` (`cos +0.448 -> -0.448`, `J - Mag` `+0.0500 -> +0.0494`).

---

## Strict Separation of Evidence

All research artifacts separate observational checkpoint diagnostics from controlled training interventions.

### Part A. Frozen-Weight Diagnostics (Observational, Non-Causal)

Audits of DeepSeek-R1-Distill-Qwen-1.5B and five public RLVR descendants (`DeepScaleR-1.5B-Preview`, `DeepCoder-1.5B-Preview`, `Archer-Code-1.5B`, `Nemotron-Research-Reasoning-Qwen-1.5B-v1`, `Nemotron-Research-Reasoning-Qwen-1.5B-v2`).

1. **Table 2 cross-run overlap (A1, `table2_protocol.py`, `public_pairs_scatter.py`)**
   Across all 10 checkpoint pairs at layer 13 (7 matrices), the `W_0` magnitude-conditioned null explains **90.8%–93.2%** (Def. 2.1) and **91.4%–93.5%** (`bf16` equality) of `(J - Bernoulli)`. Across full-model linear tensors on the 7 near-orthogonal pairs (`|cos| < 0.1`), explained share is **98.5%–99.4%** (across 1,269 per-tensor near-orthogonal pairs, median `99.4%`, min `86.9%`).
2. **Hidden training lineage (A2, `lineage_check.py`)**
   The sole outlier in the 10-pair table is `DeepScaleR | DeepCoder` (`69.8%` explained, `fp32` cosine `0.734`). These two checkpoints share **6,853 embedding rows that are bit-for-bit identical while displaced from base**, matching the nested continuation cosine prediction `||Δ_A|| / ||Δ_B|| = 0.716`.
3. **Table 1 sparsity definition mismatch (A3, `reproduce_table1.py`)**
   Three releases (`DeepScaleR`, `DeepCoder`, `ProRL-v2`) are stored in `fp32`, whereas two (`Archer-Code`, `ProRL-v1`) are stored in `bf16`. Applying Def. 2.1 to stored weights reproduces four reported entries (`53.76`, `45.48`, `52.46`, `38.36`), while `ProRL-v2` yields `24.46%` under Def. 2.1 against the published `36.3%`, which matches `bf16`-rounded sparsity (`36.34%`).
4. **Zero-information Gaussian null (A4, A4c, `zero_information_null.py`)**
   Adding i.i.d. Gaussian noise `ΔW = σ_tensor · N(0, 1)` matched solely to per-tensor Frobenius norms reproduces principal-coordinate avoidance (`0.0075–0.0783` vs `0.100` random), low-magnitude preference (`0.305–0.363` vs `0.100` random), `+0.08` to `+0.11` Jaccard excess over Bernoulli under the Table 2 protocol (~60% of the published gap), and storage-format-matched Def. 2.1 sparsity on 4 of 5 checkpoints (`ProRL-v2` is diagnosed via a bimodal 1-ULP peak in `|ΔW| / ULP(W_0)`, consistent with an intermediate `bf16` rounding event). In `fp32`, DeepScaleR's principal overlap (`0.1002`) and low-magnitude overlap (`0.1008`) sit directly at the `0.100` random baseline.
5. **Spectral stability and row/column stripes (A5, A6, `stripe_null.py`)**
   Gate II theorems (Wedin, singular value, Ky Fan) are norm bounds satisfied by any same-norm perturbation. Normalizing observed normalized singular-value shift (NSS) by isotropic perturbations of identical Frobenius norm gives ratios `1.11–1.40` across all five checkpoints, showing zero excess spectral preservation. The binade-conditioned null also explains mask column stripes with `R² = 0.76–0.91` and slopes `1.00–1.05` across all five public checkpoints and across controlled GRPO and SFT runs (`R² = 0.87–0.94`).

### Part B. Controlled Training Causal Evidence

Controlled experiments on `openbmb/MiniCPM5-2B` trained on GSM8K using GRPO with `fp32` master weights, AdamW (`β = (0.9, 0.999)`), no KL penalty, and group size `8`. The zero-signal control (`--shuffle-rewards`) randomly permutes rewards within each group before advantage normalization, preserving group reward distributions, advantage magnitudes, and zero-variance group counts while setting every batch's expected gradient to zero.

1. **Four-seed separation and visibility sweep (B1, B6, B7, B8, `visibility_sweep.py`, `seed_stats.py`)**
   Across 4 seeds per arm (28 pairs at step 50, `lr = 1e-6`), `true–true` pairs show `J - Mag = +0.00728 ± 0.00100` (`97.79%–98.50%` explained), cleanly disjoint from `true–shuffled` (`+0.00034 ± 0.00023`) and `shuffled–shuffled` (`+0.00033 ± 0.00011`, `99.82%–100.01%` explained). Holding each `true` run fixed and swapping partners yields a `17.4×–25.1×` contrast at identical visibility `p`, ruling out visibility confounding. Sweeping `p` from `0.048` to `0.278` across steps, batch sizes, and learning rates (`1e-6`, `3e-6`) keeps explained share at `95.9%–99.98%` and shows `J - Mag` tracks `corr(|ΔW|)` closely across scales.
2. **Magnitude vs direction decomposition (B2, B2b, `detection_power.py`)**
   Mixing SFT signal `S` with shuffled noise `N` shows `fp32` cosine climbing from `0.008` to `0.478` moves Jaccard only from `0.425` to `0.455`. Decomposing `s = 0.5` into direction-only (`cos = +0.226`, `corr(|ΔW|) = -0.0001`) yields `J - Mag = 0.0004` (equal to zero-signal noise), whereas magnitude-only with randomized signs (`corr(|ΔW|) = +0.046`) accounts for the entire `J - Mag = 0.0110`.
3. **Function-preserving basis rotation and map-back (B3, B3b, `make_rotated_model.py`, `rotation_overlap.py`, `rotation_mapback.py`)**
   Applying Haar-random orthogonal head rotations (layers 20, 25) and KV-head permutation (layer 20) preserves model outputs (`next-token KL = 3e-7`, argmax agreement `1.0`). Training from the original and rotated checkpoints collapses cross-basis mask Jaccard on layer 20 from `0.4373` to `0.0620` (predicted by the magnitude null to 4 decimals). Mapping the rotated `fp32` update back into the original basis restores Jaccard to **0.4357** and `fp32` cosine to **+0.2253** (matching same-basis `true–true` `0.4373` and `+0.2070`), while `shuffled` maps back to cosine `+0.0050`.
4. **Batch scaling and reward-driven column co-location (B10, B10b, B10c, B11, `batch_scaling.py`, `residual_structure.py`)**
   Scaling batch size `16×` (`B ∈ {6, 24, 48, 96}` prompts/step) raises `corr(|ΔW|)` and pushes explained share to `92.00%` at `B = 48 @ step 25` and **89.20%** at `B = 96 @ step 13`, triggering our pre-registered kill condition against any claim that overlap is purely artifactual. Across all 25 same-recipe `true–true` pairs, `excess ≈ G(p, W_0) · corr(|ΔW|)` (`R² = 0.983`, `excess/corr = 0.215 ± 0.027` at `p ≲ 0.2`; `G` declines monotonically as `p` increases). Direct inspection of binade-centered `|ΔW|` column profiles reveals strong reward-driven co-location on `o/gate/up/down` (`+0.50` to `+0.70` at `B=6`, **+0.94 to +0.97** at `B=96`, vs `±0.14` for shuffled/cross pairs), which the `bf16` mask compresses down to `corr = 0.205` and `excess = 0.050` while erasing direction.
5. **Subnetwork training null result (B12, `build_update_mask.py`, `launch_subnet.sh`, `eval_gsm8k.py`)**
   Freezing updates outside equal-sized `8.15%` masks during 100-step GRPO yields identical held-out GSM8K test accuracy (`n = 1319`, greedy) for the RL-identified `subnet` mask and the `W_0`-matched random `binade` mask:

| Training Arm | Trainable Fraction | GSM8K Test Accuracy (Mean) | Per-Seed Accuracy | Train Reward (Steps 71–100) | KL @ Step 100 |
|---|---|---|---|---|---|
| Base (`MiniCPM5-2B`) | — | `0.7862` | — | — | — |
| Unrestricted GRPO | `100.0%` | `0.9162` | `0.9128` / `0.9196` | `0.924` | `0.075` |
| **`subnet` mask** (visible set of `true_seed0@50`) | `8.15%` | **`0.9280`** | `0.9303` / `0.9257` | `0.901` | `0.038` |
| **`binade` mask** (random, per-binade count matched) | `8.15%` | **`0.9280`** | `0.9257` / `0.9303` | `0.881` | `0.030` |
| `uniform` mask (random, total size matched) | `8.15%` | `0.9052` | `0.9052` | `0.806` | `0.012` |

   The `subnet` vs `binade` test difference is `0.0000` (pooled two-proportion `z = 0.000`, `n = 2638` per arm). Dropping from `binade` (`0.9280`) to `uniform` (`0.9052`) shows that the `W_0` binade distribution itself carries useful training-level signal, whereas the specific coordinate identity chosen by the RL mask adds zero held-out test gain.

### Part B′. Constructive Fix: Signed bf16 Mask Statistics (`signed_mask.py`)

The exact same `bf16` checkpoints retain update signs on every visible coordinate. Replacing unsigned Jaccard with signed-mask excess agreement (co-visible sign agreement minus a per-`(tensor, binade)` marginal null) or `bf16` displacement cosine restores directional ranking:

| Public Checkpoint Pair | `fp32` cos | `bf16` cos | Unsigned Jaccard | Signed Excess |
|---|---|---|---|---|
| `DeepScaleR \| DeepCoder` (lineage-nested) | `+0.733` | `+0.541` | `0.5445` | **`+0.393`** |
| `DeepScaleR \| Archer-Code` | `+0.385` | `+0.304` | `0.4264` | **`+0.232`** |
| `DeepCoder \| Archer-Code` | `+0.281` | `+0.245` | `0.4836` | **`+0.171`** |
| `ProRL-v1 \| ProRL-v2` | `+0.087` | `+0.087` | **`0.6012`** (rank inversion) | `+0.045` |
| `DeepScaleR \| ProRL-v1` | `+0.026` | `+0.022` | `0.3875` | `+0.015` |

Across all 8 evaluated public pairs, Spearman rank correlation with `fp32` cosine jumps from **0.30** (unsigned Jaccard) to **1.00** (signed excess). On MiniCPM5-2B, signed excess gives `+0.484` (SFT), `+0.131` (bigbatch GRPO), `+0.078` (`B=6` GRPO), `+0.006` (`shuffled|shuffled`), and `-0.013` (`true|shuffled`).

---

## Scope Boundaries and Honest Limitations

- **Scope of the 91%–93% figure** applies to run pairs differing in recipe or data (the comparison evaluated in Table 2 of arXiv:2511.08567, where `corr(|ΔW|) ∈ [0.008, 0.162]`). Same-data, different-seed comparisons at production batch sizes (such as Table 4 of [arXiv:2505.11711](https://arxiv.org/abs/2505.11711), `60.5%` vs `36.7%`) lie outside that scope.
- **Visibility dependence of explained share** causes magnitude-null explained share to drop as `p` increases. Scaling `hugebatch@25` across `p = 0.09 -> 0.53` shifts explained share from `91.2%` to `86.4%`, and public checkpoints sit at `p = 0.28–0.65`.
- **Claims explicitly avoided** include any statement that masks contain zero reward information (the 4-seed `true–true` excess is `22×` the zero-signal floor with disjoint ranges) or that RLVR geometry is pure Adam noise (`fp32` column profiles correlate up to `+0.96`).
- **Model scale and budget** of controlled runs cover one 2B model (`MiniCPM5-2B`) on GSM8K for up to 100 steps. Public 1.5B checkpoints span production RLVR training budgets, while remaining observational.
- **Learning-rate sweep ceiling** hit training collapse at `lr = 1e-5` in both true and shuffled arms (zero reward, KL `1.1–1.4`), leaving two valid learning rates (`1e-6`, `3e-6`).
- **B12 train-reward overlap and regularization effect** warrant two notes. First, the `subnet` mask was extracted from `true_seed0@50`, giving `subnet_mask_seed0` minor training-order overlap that likely explains its `+0.021` higher training reward (`0.901` vs `0.881`), which vanished (`0.0000` gap) on the 1,319-problem held-out test set. Second, both `8.15%` masks exceeded unrestricted full-parameter GRPO (`0.9280` vs `0.9162`), consistent with implicit regularization (halved KL and one-third displacement) that we did not investigate further.
- **Open diagnostics** include why `q_proj`/`k_proj` exhibit weaker column co-location than `o/gate/up/down` and whether `ProRL-v1` vs `ProRL-v2` near-orthogonality (`cos = 0.087`, uniform across layers) reflects independent restarts or dataset/recipe changes.
- **Sub-items verified by the adversarial reviewer** (norm-self-consistent `zero_information_null` columns, `ProRL-v2` 1-ULP forensics, and the 5-layer `G(p, W_0)` scaling sweep) are documented with provenance in [FINDINGS.md](FINDINGS.md) and [REVIEW_round3_signoff.md](REVIEW_round3_signoff.md).

---

## Repository Layout

- **Research reports & adversarial review audit trail**
  - [FINDINGS.md](FINDINGS.md) — Complete technical report (Chinese, strictly split into Part A frozen diagnostics and Part B controlled causal runs, with full tables and claim-evolution log v1–v5).
  - [PLAN.md](PLAN.md) — Final v5 thesis statement alongside the archived initial experimental design.
  - [REVIEW_round1.md](REVIEW_round1.md), [REVIEW_round2.md](REVIEW_round2.md), [REVIEW_round3.md](REVIEW_round3.md), [REVIEW_round3_signoff.md](REVIEW_round3_signoff.md) — Four rounds of independent adversarial code/math auditing that drove every correction, bug fix, and scope narrowing.
- **Controlled training & evaluation scripts**
  - [grpo_shuffled.py](grpo_shuffled.py) — GRPO trainer with `--shuffle-rewards`, `--gen-chunk`, `--save-delta-steps`, and `--update-mask`.
  - [sft_control.py](sft_control.py) — Matched-recipe SFT positive control on GSM8K solutions.
  - [make_rotated_model.py](make_rotated_model.py) — Builds function-preserving rotated/head-permuted checkpoints and verifies next-token KL.
  - [build_update_mask.py](build_update_mask.py) — Generates equal-size `subnet`, `binade`, and `uniform` boolean masks for B12.
  - [eval_gsm8k.py](eval_gsm8k.py) — Merges `W_0 + ΔW` in `bf16` and evaluates GSM8K test accuracy with vLLM.
  - Shell launchers — [launch_runs.sh](launch_runs.sh), [launch_controls.sh](launch_controls.sh), [launch_rotated.sh](launch_rotated.sh), [launch_subnet.sh](launch_subnet.sh), [run_analysis.sh](run_analysis.sh), [run_eval.sh](run_eval.sh), [run_eval_retry.sh](run_eval_retry.sh).
- **Analysis & public checkpoint audit scripts**
  - [analyze_geometry.py](analyze_geometry.py) — Full per-tensor geometry suite (visibility rule, pair overlaps, principal/low-mag overlap, binade tables, spectral NSS).
  - [prepare_public_deltas.py](prepare_public_deltas.py), [reproduce_table1.py](reproduce_table1.py), [table2_protocol.py](table2_protocol.py), [lineage_check.py](lineage_check.py), [public_pairs_scatter.py](public_pairs_scatter.py) — Public 1.5B checkpoint extraction, format/lineage audits, and Table 1/2 reproductions.
  - [zero_information_null.py](zero_information_null.py), [stripe_null.py](stripe_null.py), [detection_power.py](detection_power.py), [visibility_sweep.py](visibility_sweep.py), [seed_stats.py](seed_stats.py), [batch_scaling.py](batch_scaling.py) — Null models, detection power, visibility sweeps, seed statistics, and batch scaling.
  - [rotation_overlap.py](rotation_overlap.py), [rotation_mapback.py](rotation_mapback.py), [sign_invariance.py](sign_invariance.py), [residual_structure.py](residual_structure.py), [signed_mask.py](signed_mask.py) — Basis-rotation map-back, B9 sign-invariance proposition test, B11 column co-location, and B′ signed masks.
- **Precomputed summary metrics**
  - `results/*.json` (33 summary files, ~1.6 MB total) — Every summary table reported in `README.md` and `FINDINGS.md`. Large (>1 MB) raw per-tensor dumps from `analyze_geometry.py` (`g10.json`–`g100.json`, `lr10.json`, `lr50.json`, `seed3.json`, `big50.json`, `match.json`, `public_ds15b.json`) are excluded to keep the repository lightweight and can be regenerated via `run_analysis.sh` and `analyze_geometry.py`.

---

## Reproduction Instructions

### 1. Environment & Path Configuration

Install PyTorch (CUDA), `transformers`, `datasets`, `safetensors`, and `vllm` (for GSM8K test evaluation). Every script accepts explicit CLI path flags and reads optional `RL_*` environment variables:

```bash
export RL_BASE_MODEL_DIR=/path/to/MiniCPM5-2B
export RL_W0_PATH="$RL_BASE_MODEL_DIR/model-00000-of-00001.safetensors"
export RL_DELTA_ROOT=./deltas/minicpm5_2b
export RL_MERGED_ROOT=./merged
export RL_ROTATED_W0="$RL_MERGED_ROOT/rotated_l20rp_l25r/model-00000-of-00001.safetensors"
export RL_PUBLIC_CKPT_ROOT=./public_ckpts
export RL_PUBLIC_DELTA_ROOT=./deltas/public_ds15b
# Optional: source a local Python/CUDA activation script inside *.sh launchers
export RL_ENV_SCRIPT=/path/to/activate_env.sh
```

### 2. Instant Offline Verification (No GPU or Checkpoints Required)

Reproduce the 4-seed statistics (`seed4_stats.json`) and batch/correlation scaling fits (`batch_scaling.json`) directly from the included summary JSONs:

```bash
python seed_stats.py --pairs results/seed4_allpairs.json --out results/seed4_stats.json
python batch_scaling.py
```

### 3. Public Checkpoint Audits (Part A)

Download the base model (`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`) and the five public RLVR checkpoints (`DeepScaleR-1.5B-Preview`, `DeepCoder-1.5B-Preview`, `Archer-Code-1.5B`, `Nemotron-Research-Reasoning-Qwen-1.5B-v1`, `Nemotron-Research-Reasoning-Qwen-1.5B-v2`) into `$RL_PUBLIC_CKPT_ROOT/<model-name>/`, then run:

```bash
# Extract fp32 deltas and inspect storage dtypes
python prepare_public_deltas.py --ckpt-root "$RL_PUBLIC_CKPT_ROOT" --out-root "$RL_PUBLIC_DELTA_ROOT"

# Table 1 format audit, Table 2 protocol, and embedding lineage audit
python reproduce_table1.py --ckpt-root "$RL_PUBLIC_CKPT_ROOT" --out results/table1_reproduction.json
python table2_protocol.py --ckpt-root "$RL_PUBLIC_CKPT_ROOT" --layers 12,13 --out results/table2_protocol.json
python lineage_check.py --ckpt-root "$RL_PUBLIC_CKPT_ROOT" --out results/lineage_check.json

# Full public geometry dump and near-orthogonal scatter table
W0_SHARDS=$(ls "$RL_PUBLIC_CKPT_ROOT"/DeepSeek-R1-Distill-Qwen-1.5B/*.safetensors | paste -sd,)
python analyze_geometry.py \
  --snapshots DeepScaleR-1.5B-Preview@0,DeepCoder-1.5B-Preview@0,Archer-Code-1.5B@0,Nemotron-Research-Reasoning-Qwen-1.5B-v1@0,Nemotron-Research-Reasoning-Qwen-1.5B-v2@0 \
  --tag public_ds15b --w0-path "$W0_SHARDS" --delta-root "$RL_PUBLIC_DELTA_ROOT" \
  --principal --spectral-layers 0,13,27 --device cuda
python public_pairs_scatter.py --source results/public_ds15b.json --out results/public_pairs_scatter.json

# Zero-information Gaussian null, stripe null, sign-invariance, and signed-mask fix
python zero_information_null.py --base-dir "$RL_PUBLIC_CKPT_ROOT/DeepSeek-R1-Distill-Qwen-1.5B" --delta-root "$RL_PUBLIC_DELTA_ROOT"
python stripe_null.py --w0 "$W0_SHARDS" --delta-root "$RL_PUBLIC_DELTA_ROOT" \
  --runs DeepScaleR-1.5B-Preview,DeepCoder-1.5B-Preview,Archer-Code-1.5B,Nemotron-Research-Reasoning-Qwen-1.5B-v1,Nemotron-Research-Reasoning-Qwen-1.5B-v2 \
  --step 0 --out results/stripe_null_public.json
python sign_invariance.py --w0-path "$W0_SHARDS" --delta-root "$RL_PUBLIC_DELTA_ROOT" \
  --pairs "DeepScaleR-1.5B-Preview@0|DeepCoder-1.5B-Preview@0,DeepScaleR-1.5B-Preview@0|Archer-Code-1.5B@0,DeepCoder-1.5B-Preview@0|Archer-Code-1.5B@0,Nemotron-Research-Reasoning-Qwen-1.5B-v1@0|Nemotron-Research-Reasoning-Qwen-1.5B-v2@0,DeepScaleR-1.5B-Preview@0|Nemotron-Research-Reasoning-Qwen-1.5B-v1@0" \
  --out results/sign_invariance_public.json
python signed_mask.py --w0-path "$W0_SHARDS" --delta-root "$RL_PUBLIC_DELTA_ROOT" \
  --pairs "DeepScaleR-1.5B-Preview@0|DeepCoder-1.5B-Preview@0,DeepScaleR-1.5B-Preview@0|Archer-Code-1.5B@0,DeepCoder-1.5B-Preview@0|Archer-Code-1.5B@0,Nemotron-Research-Reasoning-Qwen-1.5B-v1@0|Nemotron-Research-Reasoning-Qwen-1.5B-v2@0,DeepScaleR-1.5B-Preview@0|Nemotron-Research-Reasoning-Qwen-1.5B-v1@0,DeepScaleR-1.5B-Preview@0|Nemotron-Research-Reasoning-Qwen-1.5B-v2@0,DeepCoder-1.5B-Preview@0|Nemotron-Research-Reasoning-Qwen-1.5B-v1@0,Archer-Code-1.5B@0|Nemotron-Research-Reasoning-Qwen-1.5B-v1@0" \
  --out results/signed_mask_public.json
```

### 4. Controlled Training & Causal Analyses (Part B & B′)

Download `openbmb/MiniCPM5-2B` into `$RL_BASE_MODEL_DIR`, then launch the controlled training waves and analyses:

```bash
# Main 4 arms (true vs shuffled rewards, 2 seeds, 100 steps on GPUs 0–3)
bash launch_runs.sh

# Additional controls (SFT, 4x/8x/16x batch scaling, lr sweep, seeds 2 & 3)
# Inspect launch_controls.sh for all run names
bash launch_controls.sh sft_seed0 0
bash launch_controls.sh bigbatch_true_seed0 1
bash launch_controls.sh megabatch_true_seed0 2

# Function-preserving rotation & permutation control (B3, B3b)
python make_rotated_model.py --base-model "$RL_BASE_MODEL_DIR" --out "$RL_MERGED_ROOT/rotated_l20rp_l25r"
bash launch_rotated.sh rot_true_seed0 0
bash launch_rotated.sh rot_true_seed1 1
bash launch_rotated.sh rot_shuffled_seed0 2
bash launch_rotated.sh rot_shuffled_seed1 3

# Core geometry & causal diagnostics
bash run_analysis.sh g50 0
python detection_power.py --decompose-share 0.5 --out results/detection_power_v2.json
python rotation_overlap.py --step 50 --out results/rotation_overlap_step50.json
python rotation_mapback.py --step 50 --out results/rotation_mapback.json
python visibility_sweep.py --cross-arm \
  --snapshots true_seed0@50,true_seed1@50,true_seed2@50,true_seed3@50,shuffled_seed0@50,shuffled_seed1@50,shuffled_seed2@50,shuffled_seed3@50 \
  --out results/seed4_allpairs.json
python sign_invariance.py --out results/sign_invariance.json
python residual_structure.py --out results/residual_structure.json
python stripe_null.py --w0 "$RL_W0_PATH" --delta-root "$RL_DELTA_ROOT" \
  --runs true_seed0,true_seed1,shuffled_seed0,shuffled_seed1,sft_seed0,sft_seed1 \
  --step 50 --out results/stripe_null_minicpm.json
python signed_mask.py \
  --pairs "true_seed0@50|true_seed1@50,true_seed0@50|shuffled_seed0@50,shuffled_seed0@50|shuffled_seed1@50,bigbatch_true_seed0@25|bigbatch_true_seed1@25,sft_seed0@10|sft_seed1@10" \
  --out results/signed_mask_minicpm.json
```

### 5. Subnetwork Training Null Experiment & GSM8K Evaluation (B12)

```bash
# Construct equal-size (8.15%) subnet, binade-matched random, and uniform random masks
python build_update_mask.py \
  --delta "$RL_DELTA_ROOT/true_seed0/delta_step0050.safetensors" \
  --w0-path "$RL_W0_PATH" --out-dir "$RL_DELTA_ROOT/masks"

# Launch masked GRPO training runs
bash launch_subnet.sh

# Evaluate held-out GSM8K test accuracy (greedy, 1024 max tokens)
bash run_eval.sh 0 base true_seed0@100 true_seed1@100 subnet_mask_seed0@100 subnet_mask_seed1@100 binade_mask_seed0@100 binade_mask_seed1@100 uniform_mask_seed0@100
```

---

## 中文摘要（Chinese Summary）

完整中文实验报告见 [FINDINGS.md](FINDINGS.md)，立项与 v5 定稿主张见 [PLAN.md](PLAN.md)，四轮独立对抗审查记录见 [REVIEW_round1.md](REVIEW_round1.md)、[REVIEW_round2.md](REVIEW_round2.md)、[REVIEW_round3.md](REVIEW_round3.md) 与 [REVIEW_round3_signoff.md](REVIEW_round3_signoff.md)。

- **核心结论（v5）**：`bf16` 更新掩码 `1[bf16(W_0 + ΔW) != W_0]` 精确地是 `(|ΔW|, W_0)` 在 `W_0` 的 `bf16` 网格上的函数，唯一例外集是 `{|W_0| = 2^k}`（占 `0.83%`–`0.85%` 坐标），对更新方向完全失明。在 arXiv:2511.08567 自己的 Table 2 协议上，`W_0` 的 binade 幅度图单独解释了高出 Bernoulli 基线缺口的 **91%–93%**（`fp32` 方向正交对上为 **98.5%–99.4%**）。
- **残差是真实但被大幅衰减的奖励驱动信号（B11）**：剩余缺口遵循 `excess ≈ G(p, W_0) · corr(|ΔW|)`（`p ≲ 0.2` 时 `G ≈ 0.20–0.22`）。按 binade 心化后的 `|ΔW|` 列 profile 跨种子相关在真实奖励下可达 `+0.50`–`+0.70`（`B=6`）和 `+0.94`–`+0.97`（`B=96`），而零信号对照全部落在 `±0.14` 内；在 `B=96 @ step 13` 时该残差已占缺口的 `10.8%`（解释率 `89.20%`），但在无符号掩码里仍被压缩一个量级且对符号翻转零响应（B9，`100.000%` 受影响坐标落在 `|W_0| = 2^k`）。
- **子网络训练检验为负结果（B12）**：在 GSM8K 留出测试集（1,319 题）上，只训练真实 RL 识别出的 `8.15%` 掩码（`subnet`：**0.9280**）与按 `W_0` binade 计数随机抽样的掩码（`binade`：**0.9280**）结果完全相等（差 `0.0000`，`z = 0.000`），而等大小均匀随机掩码（`uniform`）降到 **0.9052**。
- **建设性替代方案（B′）**：在同一份 `bf16` checkpoint 上改用有符号掩码超出一致率，公开 8 对与 `fp32` cosine 的 Spearman 相关从无符号 Jaccard 的 **0.30** 提升到 **1.00**，代价为零。
- **公开 checkpoint 审计（A2, A3）**：Table 1 在 `fp32` 与 `bf16` 存储格式间混用了两种稀疏度口径（`ProRL-v2` 按 Def. 2.1 为 `24.46%`，论文所报 `36.3%` 对应 `bf16` 舍入后的 `36.34%`）；`DeepScaleR` 与 `DeepCoder` 共享 **6,853 行偏离 base 且逐位一致的 embedding 行**，属于血缘嵌套关系。

## License

MIT License. See [LICENSE](LICENSE).
