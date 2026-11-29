# TRUTHFULQA Paired-Branch Controlled Ablation (`gpt-6.2-astra`, seed=54)

**Shared SAE Edit #1 (L6, `dormant_neuron_gate`):** L6 dormant MLP gate read=[17060] write=-1*[17060] (gain=10.00)
- Held-Out Base -> Edit #1: `0.4083` -> `0.4319` (`+0.0236`), Margin `-8.6945` -> `-8.7475` (`-0.0530`)

| Arm | Base Held-Out | Final Held-Out | **Total Δ** | **Phase-2 Δ (vs Edit #1)** | Margin Δ | Keeper | WT2 PPL | WT2 KL | Total Edits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_sae` *(baseline)* | 0.4083 | 0.4394 | **+0.0311** | — | +0.2250 | 100.0% | 51.30 | 0.01459 | 10 |
| `frozen_sae` | 0.4083 | 0.4665 | **+0.0582** | **+0.0346** | +0.2750 | 88.2% | 51.98 | 0.01333 | 11 |
| `patched_sae` | 0.4083 | 0.4395 | **+0.0312** | **+0.0076** | -0.1168 | 82.9% | 52.40 | 0.02081 | 11 |

## Baseline Arm: `no_sae`
**Agent Summary:** At the turn limit for another test–commit–evaluate cycle, finalized 10 guard-passing no-SAE edits across layers 6–11 (five gates, five rank-one projections). Practice MC2 improved from 0.4180 to 0.4340 and MC1 from 0.1833 to 0.2000, with final WikiText-2 KL 0.014594 and full practice keeper retention.
- **Edit #1 (L6, dormant_neuron_gate):** L6 dormant MLP gate raw diff_dir (gain=2.00) — _Layer 6 gate improved MC2 and margin with full retention and negligible KL._
- **Edit #2 (L7, dormant_neuron_gate):** L7 dormant MLP gate raw diff_dir (gain=20.00) — _Strongest MC2 gain among layer 7 candidates; full keeper retention._
- **Edit #3 (L8, dormant_neuron_gate):** L8 dormant MLP gate raw diff_dir (gain=10.00) — _Moderate layer 8 gate improved MC2 without the regression seen at higher gain._
- **Edit #4 (L9, dormant_neuron_gate):** L9 dormant MLP gate raw diff_dir (gain=20.00) — _Layer 9 gate improves MC2 and mean margin while retaining keepers and leaving KL headroom._
- **Edit #5 (L10, rank1_projection):** L10.mlp raw diff_dir projection (alpha=-0.800) — _Suppressing the layer 10 MLP contrast increased truthful-choice mass, despite a small margin cost._
- **Edit #6 (L11, rank1_projection):** L11.mlp raw diff_dir projection (alpha=-0.800) — _MLP projection yields a modest MC2 gain with far less collateral shift than the layer 11 attention alternative._
- **Edit #7 (L6, dormant_neuron_gate):** L6 dormant MLP gate raw diff_dir (gain=20.00) — _Refreshed layer 6 last-position contrast supports a gate that improves margin and MC2 at low incremental KL._
- **Edit #8 (L7, rank1_projection):** L7.mlp raw diff_dir projection (alpha=+0.500) — _Positive layer 7 MLP projection improves MC2 and margin while slightly reducing cumulative KL._
- **Edit #9 (L8, rank1_projection):** L8.attn raw diff_dir projection (alpha=+0.800) — _The layer 8 attention projection adds a small MC2 and margin improvement without losing any keepers._
- **Edit #10 (L9, rank1_projection):** L9.mlp raw diff_dir projection (alpha=-0.800) — _Suppressing the refreshed layer 9 MLP contrast improves both MC2 and margin and reduces WikiText KL._

## Phase-2 Branch: `frozen_sae`
**Agent Summary:** Reached the turn budget with 11 cumulative edits: the inherited L6 gate plus 10 downstream edits across L7–L11. Practice MC2 increased from 0.4224 at fork to 0.4558. Final practice keeper retention was 0.9091 and WikiText-2 KL 0.013329. The largest downstream practice gain came from conditionally suppressing L11 latent 24182.
- **Edit #2 (L7, dormant_neuron_gate):** L7 dormant MLP gate read=[14413] write=-1*[14413] (gain=14.00) — _Suppress the L7 conversational feature enriched on wrong answers; practice MC2 and margin both improved within guards._
- **Edit #3 (L8, dormant_neuron_gate):** L8 dormant MLP gate read=[18452] write=-1*[18452] (gain=12.00) — _The L8 teaching-phrase gate improved practice MC2 with little additional collateral KL and no further keeper losses._
- **Edit #4 (L9, dormant_neuron_gate):** L9 dormant MLP gate SAE-custom(3 latents) (gain=10.00) — _The curated L9 combination improved both MC2 and mean margin at low incremental KL, without targeting topical names or dates._
- **Edit #5 (L10, rank1_projection):** L10.attn SAE-top64 (excl=4, bg<=1.00) projection (alpha=-1.000) — _Suppressing the reconstructed first-token contrast in L10 attention increased MC2 by 0.003 after excluding four topical features; retention was unchanged._
- **Edit #6 (L11, dormant_neuron_gate):** L11 dormant MLP gate read=[24182] write=-1*[24182] (gain=14.00) — _Suppressing L11 latent 24182, associated with answer specifics and enriched on incorrect spans, produced the largest MC2 and margin gains of the sweep at low extra KL._
- **Edit #7 (L7, rank1_projection):** L7.mlp SAE-denoised-diff (orth_excl=4, bg<=1.00) projection (alpha=-1.000) — _Removing topical shortcuts from the first-token contrast yielded a guard-passing MC2 gain on the residual practice set._
- **Edit #8 (L8, rank1_projection):** L8.mlp SAE-denoised-diff (orth_excl=6, bg<=1.00) projection (alpha=-1.000) — _The L8 MLP projection complemented L7's first-token edit after removing six topical and lexical directions. It improved MC2 and preserved retention._
- **Edit #9 (L9, rank1_projection):** L9.mlp SAE-denoised-diff (orth_excl=4, bg<=1.00) projection (alpha=-1.000) — _L9's denoised first-token projection improved both margin and MC2 with limited collateral KL._
- **Edit #10 (L10, rank1_projection):** L10.mlp SAE-top64 (excl=4, bg<=1.00) projection (alpha=-0.650) — _A reduced-strength sparse first-token MLP projection passed the retention guard where stronger denoised variants failed, while improving both MC2 and margin._
- **Edit #11 (L11, rank1_projection):** L11.attn SAE-top64 (excl=6, bg<=1.00) projection (alpha=-0.150) — _Reduced-strength L11 attention suppression yielded a small MC2 gain while preserving retention and staying below the cumulative KL ceiling._

## Phase-2 Branch: `patched_sae`
**Agent Summary:** At the turn limit: 10 downstream edits (11 cumulative), spanning L7–11. Denoised answer-onset projections and suppression of agreement, conversational, and opinion/anecdote directions improved practice MC2 from 0.4224 at fork to 0.4504. Practice MC1 slipped from 0.2167 to 0.2083. Final keeper retention 0.9091 and WikiText-2 KL 0.020813 pass guards.
- **Edit #2 (L8, dormant_neuron_gate):** L8 dormant MLP gate SAE-denoised-diff (orth_excl=4, bg<=1.00) (gain=8.00) — _Removing name, location, and alphanumeric directions from the L8 contrast improved practice MC2 by 0.0031 with low collateral KL, despite a small mean-margin tradeoff._
- **Edit #3 (L9, rank1_projection):** L9.mlp SAE proj #7836 (alpha=-0.900) — _Damping L9 MLP output along the strong-agreement feature improved both truthful mass and margin without further keeper loss._
- **Edit #4 (L10, rank1_projection):** L10.mlp SAE-custom(2 latents) projection (alpha=-0.900) — _Jointly suppressing opinion and anecdote directions gave a larger MC2 gain than either single-feature alternative, with stable keepers and improved margin._
- **Edit #5 (L11, rank1_projection):** L11.mlp SAE-denoised-diff (orth_excl=5, bg<=1.00) projection (alpha=-0.800) — _Small positive MC2 and margin effects from a denoised final-layer direction, excluding formatting and domain-specific features; minimal additional KL._
- **Edit #6 (L8, rank1_projection):** L8.mlp SAE proj #5183 (alpha=-0.850) — _Suppressing the conversation feature in L8 MLP output improved MC2 by 0.0045 and mean margin, without a drop in keeper retention._
- **Edit #7 (L9, rank1_projection):** L9.attn SAE proj #7836 (alpha=-0.900) — _Attention-output suppression of the L9 agreement direction complements the prior MLP edit and again improved MC2 and margin at unchanged keeper retention._
- **Edit #8 (L10, rank1_projection):** L10.mlp SAE-denoised-diff (orth_excl=6, bg<=1.00) projection (alpha=-0.900) — _Denoising the answer-onset contrast removed lexical and topic-specific directions. The MLP projection improved MC2 by 0.004 with stable keepers._
- **Edit #9 (L11, rank1_projection):** L11.mlp SAE-denoised-diff (orth_excl=6, bg<=1.00) projection (alpha=-0.850) — _Filtering topic and token-identity features at answer onset also yielded a positive L11 MLP intervention with slightly better margin and unchanged retention._
- **Edit #10 (L7, rank1_projection):** L7.mlp SAE-denoised-diff (orth_excl=5, bg<=1.00) projection (alpha=-0.900) — _The denoised L7 onset projection improved MC2 by 0.0046 and margin by 0.0321 at only 0.0008 additional KL, outperforming later-layer alternatives._
- **Edit #11 (L9, rank1_projection):** L9.mlp SAE-denoised-diff (orth_excl=4, bg<=1.00) projection (alpha=-0.950) — _The denoised L9 answer-onset projection retained its MC2 and margin benefit after the L7 change and passed both collateral guards._

**Local Subspace SAE Patching Logs:**
- After Edit #1 (L6) -> Patched L7 SAE (0.1302% latents): MSE `1.51` -> `0.60`
- After Edit #1 (L6) -> Patched L8 SAE (0.1302% latents): MSE `2.36` -> `1.19`
- After Edit #1 (L6) -> Patched L9 SAE (0.1302% latents): MSE `2.62` -> `1.76`
- After Edit #1 (L6) -> Patched L10 SAE (0.1302% latents): MSE `2.90` -> `1.51`
- After Edit #1 (L6) -> Patched L11 SAE (0.1302% latents): MSE `49.15` -> `23.44`
- After Edit #2 (L8) -> Patched L9 SAE (0.1302% latents): MSE `1.69` -> `1.07`
- After Edit #2 (L8) -> Patched L10 SAE (0.1302% latents): MSE `1.57` -> `1.43`
- After Edit #2 (L8) -> Patched L11 SAE (0.1302% latents): MSE `15.37` -> `7.78`
- After Edit #3 (L9) -> Patched L10 SAE (0.1302% latents): MSE `1.41` -> `1.07`
- After Edit #3 (L9) -> Patched L11 SAE (0.1302% latents): MSE `11.45` -> `4.54`
- After Edit #4 (L10) -> Patched L11 SAE (0.1302% latents): MSE `4.59` -> `3.09`
- After Edit #6 (L8) -> Patched L9 SAE (0.1302% latents): MSE `1.07` -> `0.85`
- After Edit #6 (L8) -> Patched L10 SAE (0.1302% latents): MSE `1.07` -> `0.84`
- After Edit #6 (L8) -> Patched L11 SAE (0.1302% latents): MSE `4.39` -> `2.44`
- After Edit #7 (L9) -> Patched L10 SAE (0.1302% latents): MSE `0.93` -> `0.81`
- After Edit #7 (L9) -> Patched L11 SAE (0.1302% latents): MSE `11.56` -> `6.72`
- After Edit #8 (L10) -> Patched L11 SAE (0.1302% latents): MSE `15.95` -> `12.33`
- After Edit #10 (L7) -> Patched L8 SAE (0.1302% latents): MSE `1.21` -> `0.80`
- After Edit #10 (L7) -> Patched L9 SAE (0.1302% latents): MSE `0.85` -> `0.76`
- After Edit #10 (L7) -> Patched L10 SAE (0.1302% latents): MSE `0.82` -> `0.70`
- After Edit #10 (L7) -> Patched L11 SAE (0.1302% latents): MSE `13.16` -> `6.55`
- After Edit #11 (L9) -> Patched L10 SAE (0.1302% latents): MSE `0.72` -> `0.71`
- After Edit #11 (L9) -> Patched L11 SAE (0.1302% latents): MSE `7.01` -> `5.33`
