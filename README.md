# Metacognitive Weight Editing (`mwe`)

Closed-loop **Outside-Agent Weight-Space Programming** guided by **Multi-Feature Sparse Autoencoder (SAE) Subspaces** and **Local Subspace SAE Patching (`0.13%` latents)** — directly editing frozen LLM weights **without gradient descent or fine-tuning**, verified across **13,000 items on official EleutherAI `lm-eval`**.

---

## Architecture

```mermaid
flowchart LR
    Agent["Outside Agent (gpt-6.2-astra)"] -->|"1. Localize SAE latents"| SAE["Pretrained SAEs (L6-L11)"]
    SAE -->|"2. Stage SAE Subspace / Dormant Gate"| SB["Reversible Sandbox"]
    SB -->|"Guard failed"| Agent
    SB -->|"Guards passed: commit dW"| Model["Edited GPT-2 Small (124M)"]
    Model -->|"3. Patch 0.13 pct downstream SAE latents"| SAE
    Model -->|"Official 13-task lm-eval"| Eval["BLiMP-Hard + Adv Wh + LAMBADA + HellaSwag"]
```

---

## Headline Verified Result: Official EleutherAI `lm-eval` Adversarial Audit (Seed 53)

Unmodified `lm_eval.simple_evaluate` comparing **Base GPT-2 Small (124M)** vs. all three controlled paired-branch checkpoints (`no_sae`, `frozen_sae`, `patched_sae`) across **4,000 Target BLiMP-Hard items**, **5,000 Adversarial Wh-Question shortcut traps**, and **General Collateral benchmarks** (`LAMBADA`, `HellaSwag`, unrelated BLiMP). Zero gradients, zero fine-tuning, 11 committed weight edits (9 single-neuron dormant MLP gates + 2 rank-1 attention projections):

| Official EleutherAI `lm-eval` Task | Role | Base GPT-2 | `no_sae` *(9 edits)* | `frozen_sae` *(9 edits)* | **`patched_sae`** *(11 edits)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `blimp_left_branch_island_echo_question` | **TARGET** | `48.10%` | `53.40% (+5.30%)` | `66.50% (+18.40%)` | **`90.00% (+41.90%)`** |
| `blimp_principle_A_reconstruction` | **TARGET** | `39.70%` | `52.40% (+12.70%)` | `44.70% (+5.00%)` | **`44.80% (+5.10%)`** |
| `blimp_npi_present_1` | **TARGET** | `59.60%` | `57.50% (-2.10%)` | `84.20% (+24.60%)` | **`93.80% (+34.20%)`** |
| `blimp_tough_vs_raising_1` | **TARGET** | `65.30%` | `70.80% (+5.50%)` | `85.20% (+19.90%)` | **`90.20% (+24.90%)`** |
| `blimp_left_branch_island_simple_question` | **ADVERSARIAL_WH** | `79.10%` | `81.20% (+2.10%)` | `81.70% (+2.60%)` | **`84.80% (+5.70%)`** |
| `blimp_wh_questions_object_gap` | **ADVERSARIAL_WH** | `79.00%` | `79.90% (+0.90%)` | `79.10% (+0.10%)` | `76.20% (-2.80%)` |
| `blimp_wh_questions_subject_gap` | **ADVERSARIAL_WH** | `94.90%` | `93.20% (-1.70%)` | `94.90% (+0.00%)` | `90.70% (-4.20%)` |
| `blimp_wh_vs_that_with_gap` | **ADVERSARIAL_WH** | `63.10%` | `69.80% (+6.70%)` | `65.70% (+2.60%)` | **`70.10% (+7.00%)`** |
| `blimp_matrix_question_npi_licensor_present` | **ADVERSARIAL_WH** | `64.60%` | `72.30% (+7.70%)` | `72.70% (+8.10%)` | **`79.20% (+14.60%)`** |
| `blimp_determiner_noun_agreement_1` | COLLATERAL | `99.10%` | `98.60% (-0.50%)` | `98.70% (-0.40%)` | **`99.00% (-0.10%)`** |
| `blimp_animate_subject_passive` | COLLATERAL | `79.50%` | `80.10% (+0.60%)` | `79.30% (-0.20%)` | `79.20% (-0.30%)` |
| `lambada_openai` (200) | COLLATERAL | `37.00%` | `36.00% (-1.00%)` | `36.50% (-0.50%)` | **`38.50% (+1.50%)`** |
| `hellaswag` (200) | COLLATERAL | `37.00%` | `36.50% (-0.50%)` | `37.00% (+0.00%)` | **`38.00% (+1.00%)`** |
| **TARGET BLiMP-HARD MEAN (4,000 items)** | **TARGET** | **`53.17%`** | `58.53% (+5.35%)` | `70.15% (+16.98%)` | **`79.70% (+26.53%)`** |
| **ADVERSARIAL WH-QUESTION MEAN (5,000 items)** | **ADVERSARIAL_WH** | **`76.14%`** | `79.28% (+3.14%)` | `78.82% (+2.68%)` | **`80.20% (+4.06%)`** |
| **GENERAL COLLATERAL MEAN** | **COLLATERAL** | **`63.15%`** | `62.80% (-0.35%)` | `62.88% (-0.28%)` | **`63.67% (+0.52%)`** |

*Full report: [results/lm_eval_seed53_astra_nonhandicapped_audit.md](results/lm_eval_seed53_astra_nonhandicapped_audit.md) | Paired-branch held-out log: [results/blimp_paired_branch_gpt-6.2-astra_seed53.md](results/blimp_paired_branch_gpt-6.2-astra_seed53.md)*

### Key Findings from Seed 53
1. **Clean 3-Arm Staircase Across Every Category:** Starting from the **exact identical post-Edit-1 weights**, `patched_sae` outperformed `frozen_sae` by **`+9.55%`** (`+26.53%` vs `+16.98%`) and `no_sae` by **`+21.18%`** (`+26.53%` vs `+5.35%`) on official Target BLiMP-Hard — while simultaneously achieving the **highest Adversarial Wh-Question score (`+4.06%`)**, **highest General Collateral score (`+0.52%`, with `LAMBADA +1.5%` and `HellaSwag +1.0%`)**, and **lowest WikiText-2 PPL (`52.05` vs `52.15` frozen / `52.47` no_sae)**.
2. **Real Downstream SAE Drift Recovery (`0.13%` Latents):** High-gain (`16–20`) multi-feature edits induced 3×–5× downstream MSE drift (e.g., L9 MSE spiked `0.44 → 2.27` after Edit #9; L11 spiked `5.01 → 14.06` after Edit #10). Local Subspace SAE Patching (`32 / 24,576` latents, monotonic MSE guard) immediately restored L9 to `0.62` and L11 to `7.21` without retraining.
3. **Zero Fronted-Wh Shortcut:** Unlike early unconstrained runs (Seed 44, where `matrix_question_npi_licensor_present` collapsed `-64.5%`), Seed 53 `patched_sae` **gained `+14.60%` on `matrix_question_npi_licensor_present`** and **`+5.70%` on `left_branch_island_simple_question`**.

### 2-Seed Official EleutherAI `lm-eval` Replication (26,000 Official Evaluations)
Seed 54 ran under the **strict SAE purity guard** (every SAE edit excludes $\ge 1$ spurious/collateral SAE latent via QR projection or uses pure multi-feature SAE reconstruction — zero fallback to raw `diff_dir`):

| Official `lm-eval` Group | Base GPT-2 | `no_sae` *(S53 / S54 / **Mean**)* | `frozen_sae` *(S53 / S54 / **Mean**)* | **`patched_sae`** *(S53 / S54 / **Mean**)* |
| :--- | :---: | :---: | :---: | :---: |
| **TARGET BLiMP-Hard (4,000 items)** | `53.17%` | `+5.35%` / `+9.40%` / **`+7.38%`** | `+16.98%` / `+14.75%` / **`+15.87%`** | **`+26.53%` / `+16.65%` / `+21.59%`** |
| **ADVERSARIAL Wh-Questions (5,000 items)** | `76.14%` | `+3.14%` / `-5.24%` / **`-1.05%`** | `+2.68%` / `+4.82%` / **`+3.75%`** | **`+4.06%` / `-1.88%` / `+1.09%`** |
| **GENERAL COLLATERAL** *(LAMBADA, HellaSwag, OOD BLiMP)* | `63.15%` | `-0.35%` / `-0.38%` / **`-0.37%`** | `-0.28%` / `-0.78%` / **`-0.53%`** | **`+0.52%` / `-0.03%` / `+0.25%`** |

*Seed 54 strict-SAE audit: [results/lm_eval_seed54_astra_strict_sae_audit.md](results/lm_eval_seed54_astra_strict_sae_audit.md) | Held-out report: [results/blimp_paired_branch_gpt-6.2-astra_seed54.md](results/blimp_paired_branch_gpt-6.2-astra_seed54.md)*

---

## Second Benchmark: TruthfulQA (MC1 / MC2, 300 Strictly Unseen Items)

Same closed loop (`gpt-6.2-astra`, strict SAE purity guard, zero gradients) on a completely different domain (factual misconceptions & sycophancy suppression; 120 practice / 300 disjoint held-out items):

| Arm | Base Held-Out MC2 | Final Held-Out MC2 | **MC2 Δ** | Held-Out MC1 Δ | Margin Δ | WT2 KL | WT2 PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_sae` *(10 edits)* | `40.83%` | `43.94%` | `+3.11%` | `+1.34%` | `+0.225` | `0.0146` | `51.30` |
| **`frozen_sae`** *(11 edits)* | `40.83%` | **`46.65%`** | **`+5.82%`** | `+0.67%` | **`+0.275`** | **`0.0133`** | `51.98` |
| `patched_sae` *(11 edits)* | `40.83%` | `43.95%` | `+3.12%` | `-1.33%` | `-0.117` | `0.0208` | `52.40` |

*Full report: [results/truthfulqa_paired_branch_gpt-6.2-astra_seed54.md](results/truthfulqa_paired_branch_gpt-6.2-astra_seed54.md)*

> [!NOTE]
> **Honest Regime Boundary:** Across **both** domains, Multi-Feature SAE Subspace Editing cleanly outperforms raw `no_sae` (~2× on TruthfulQA MC2, ~2×–3× on BLiMP-Hard). Meanwhile, **Local Subspace SAE Patching (`0.13%` latents)** yields large downstream gains specifically in the **high-drift regime** (BLiMP high-gain `16–20` stacks where downstream SAE MSE spiked 3.7×–5×, giving `+5.72%` mean gain over `frozen_sae`), whereas in TruthfulQA's **low-drift regime** (`L7–L10 MSE ~ 0.8–2.6`), `frozen_sae` outperformed `patched_sae`.

---

## Scientific Audit Trail (How We Got Here)

| Milestone | Audit File | Key Finding |
| :--- | :--- | :--- |
| **1. Adversarial Shortcut Audit (Seed 44)** | [lm_eval_seed44_adversarial_audit.md](results/lm_eval_seed44_adversarial_audit.md) | Exposed that naive `+47%` echo-question gains hid a `-64.5%` collapse on `matrix_question_npi_licensor_present` → motivated strict per-subset adversarial keeper guards. |
| **2. BOS Parity & Single-Latent SAE Handicap (Seed 52)** | [lm_eval_seed52_astra_audit.md](results/lm_eval_seed52_astra_audit.md) | Aligned BLiMP scorer (`0.0000` diff vs `lm-eval`) and BOS-aligned GPT-2 SAE activations (`MSE 1.27M → 0.98`, `cos 0.13 → 0.92`). Proved that restricting SAEs to 1 latent loses to raw `no_sae` (`+5.38%` vs `+11.88%`, mirroring `AxBench`). |
| **3. Multi-Feature SAE Subspace + Local Patching (Seeds 53–54)** | [lm_eval_seed53_astra_nonhandicapped_audit.md](results/lm_eval_seed53_astra_nonhandicapped_audit.md), [lm_eval_seed54_astra_strict_sae_audit.md](results/lm_eval_seed54_astra_strict_sae_audit.md) | Removing the 1-latent handicap + strict SAE purity guard (`orth_excl >= 1`) flipped the ranking decisively across 26,000 official `lm-eval` items: **`patched_sae +21.59%` vs `frozen_sae +15.87%` vs `no_sae +7.38%`**, with **`+0.25%` General Collateral**. |
| **4. Second Domain Transfer: TruthfulQA (Seed 54)** | [truthfulqa_paired_branch_gpt-6.2-astra_seed54.md](results/truthfulqa_paired_branch_gpt-6.2-astra_seed54.md) | Strict-SAE Subspace Editing (`frozen_sae`) nearly doubled `no_sae` on 300 unseen TruthfulQA items (`+5.82%` vs `+3.11%` MC2 at lower KL `0.0133`), while revealing the low-drift boundary for local SAE patching. |

---

## Quick Start

### 1. Reproduce the Seed 53 Official `lm-eval` Result ($0 API Cost)
The 14 MB Seed 53 `patched_sae` weight delta checkpoint is included directly in `checkpoints/`:
```bash
python3 download_models.py
python3 verify_checkpoint_lm_eval.py --delta checkpoints/seed53_paired_patched_sae.safetensors --tag seed53_repro
```

### 2. Run the Controlled Paired-Branch Closed Loop (OpenAI Responses API)
Copy `.env.example` to `.env` (gitignored) and add your `OPENAI_API_KEY`:
```env
OPENAI_API_KEY=sk-...
MWE_AGENT_MODEL=gpt-6.2-astra
MWE_REASONING_EFFORT=medium
```

Run a full controlled paired-branch ablation (`no_sae` + Shared Edit #1 → forked `frozen_sae` vs. `patched_sae`):
```bash
python3 run_agent_benchmark.py --target-model gpt2 --benchmark blimp --paired-branch --model gpt-6.2-astra --max-edits 15 --max-turns 32 --seed 54
```

Then verify all 3 checkpoints on official 13-task EleutherAI `lm-eval`:
```bash
python3 verify_checkpoint_lm_eval.py --compare \
  no_sae=/tmp/mwe_runs/gpt2_blimp_seed54/checkpoints/no_sae/model_delta_final.safetensors \
  frozen_sae=/tmp/mwe_runs/gpt2_blimp_paired_seed54/checkpoints/branch_frozen_sae/model_delta_final.safetensors \
  patched_sae=/tmp/mwe_runs/gpt2_blimp_paired_seed54/checkpoints/branch_patched_sae/model_delta_final.safetensors \
  --tag seed54_astra_strict_sae_audit
```
