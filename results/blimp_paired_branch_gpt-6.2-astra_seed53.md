# BLIMP Paired-Branch Controlled Ablation (`gpt-6.2-astra`, seed=53)

**Shared SAE Edit #1 (L6, `dormant_neuron_gate`):** L6 dormant MLP gate SAE-top64 (excl=5, bg<=1.00) (gain=8.00)
- Held-Out Base -> Edit #1: `0.5417` -> `0.5500` (`+0.0083`), Margin `+0.4468` -> `+0.6041` (`+0.1573`)

| Arm | Base Held-Out | Final Held-Out | **Total Δ** | **Phase-2 Δ (vs Edit #1)** | Margin Δ | Keeper | WT2 PPL | WT2 KL | Total Edits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_sae` *(baseline)* | 0.5417 | 0.5917 | **+0.0500** | — | +0.6229 | 96.2% | 52.47 | 0.01021 | 9 |
| `frozen_sae` | 0.5417 | 0.6958 | **+0.1541** | **+0.1458** | +2.2102 | 90.2% | 52.15 | 0.01769 | 9 |
| `patched_sae` | 0.5417 | 0.7625 | **+0.2208** | **+0.2125** | +3.5100 | 87.8% | 52.05 | 0.02096 | 11 |

## Baseline Arm: `no_sae`
**Agent Summary:** Reached the turn limit with nine no-SAE edits across layers 7–11. Practice improved from 84/160 to 91/160, mean margin 0.2593 to 0.8233, keeper retention 0.9565 and WikiText-2 KL 0.01021. Stronger echo-question gates were rejected for keeper losses.
- **Edit #1 (L7, dormant_neuron_gate):** L7 dormant MLP gate raw diff_dir (gain=16.00) — _The layer-7 reconstruction gate improves accuracy and mean margin at low KL while retaining the keeper subsets._
- **Edit #2 (L8, rank1_projection):** L8.mlp raw diff_dir projection (alpha=+0.800) — _The positive echo-question MLP projection increases accuracy and restores full practice keeper retention._
- **Edit #3 (L9, rank1_projection):** L9.attn raw diff_dir projection (alpha=+0.800) — _Increases the grammatical margin without losing accuracy or keeper retention._
- **Edit #4 (L11, rank1_projection):** L11.mlp raw diff_dir projection (alpha=-0.400) — _Tough-versus-raising projection improves margin while preserving all keeper retention._
- **Edit #5 (L7, rank1_projection):** L7.mlp raw diff_dir projection (alpha=+0.400) — _Moderate NPI projection improves margins without the practice accuracy loss seen at double the scale._
- **Edit #6 (L9, dormant_neuron_gate):** L9 dormant MLP gate raw diff_dir (gain=3.00) — _Layer-9 gate gains one practice pair while retaining all keeper performance under the guard._
- **Edit #7 (L10, rank1_projection):** L10.mlp raw diff_dir projection (alpha=+0.800) — _The residual reconstruction projection increases practice margin, with retention 0.9881 and KL below 0.005._
- **Edit #8 (L11, rank1_projection):** L11.attn raw diff_dir projection (alpha=-0.200) — _Suppressing the late NPI contrast in attention gains four correct practice pairs with KL 0.007684 and retention above 95%._
- **Edit #9 (L7, rank1_projection):** L7.mlp raw diff_dir projection (alpha=+0.800) — _Increases mean margin by 0.1597 while maintaining accuracy and keeper retention, unlike the higher-collateral gate._

## Phase-2 Branch: `frozen_sae`
**Agent Summary:** Retained nine cumulative edits (eight downstream). Practice accuracy rose from 56.25% at the fork to 73.75%, with minimum keeper retention 0.9062 and cumulative WikiText-2 KL 0.017686. The largest single gain came from the L8 NPI gate. Principle A reconstruction remains weakest. Near the turn limit, further reconstruction sweeps offered margin gains but no accuracy gain among passing candidates, so the last staged update was not committed.
- **Edit #2 (L7, dormant_neuron_gate):** L7 dormant MLP gate SAE-denoised-diff (orth_excl=3, bg<=1.00) (gain=12.00) — _The denoised reconstruction gate improves both accuracy and margin with lower KL than the sparse alternative and unchanged keeper retention._
- **Edit #3 (L8, dormant_neuron_gate):** L8 dormant MLP gate SAE-denoised-diff (orth_excl=2, bg<=1.00) (gain=18.00) — _Removing the politics and policy directions from the NPI contrast yields a 12-item practice gain without reducing keeper retention._
- **Edit #4 (L8, dormant_neuron_gate):** L8 dormant MLP gate SAE-denoised-diff (orth_excl=0, bg<=1.00) (gain=20.00) — _The L8 tough/raising gate adds three correct practice pairs and increases mean margin by 0.395 with cumulative KL under 0.005._
- **Edit #5 (L8, rank1_projection):** L8.attn SAE-denoised-diff (orth_excl=0, bg<=1.00) projection (alpha=+0.850) — _Moderate attention projection improved accuracy and margin without breaking the keeper guard that rejected several last-token gates._
- **Edit #6 (L11, rank1_projection):** L11.mlp SAE-denoised-diff (orth_excl=3, bg<=1.00) projection (alpha=+0.600) — _The MLP projection excludes generic question directions, adds one correct item, and retains the keepers._
- **Edit #7 (L11, rank1_projection):** L11.attn SAE-top64 (excl=3, bg<=1.00) projection (alpha=-0.450) — _The top-64 attention projection improves four pairs and mean margin by 0.55; unlike the denoised attention alternatives, it passes all keeper guards._
- **Edit #8 (L8, rank1_projection):** L8.attn SAE-denoised-diff (orth_excl=0, bg<=1.00) projection (alpha=+1.000) — _Across the same reconstruction contrast at five layers, the L8 attention update produced the largest guard-passing gain in both accuracy and margin._
- **Edit #9 (L11, dormant_neuron_gate):** L11 dormant MLP gate SAE-denoised-diff (orth_excl=0, bg<=1.00) (gain=16.00) — _L11 tough/raising gate improves practice accuracy by 2.5 points and reduces cumulative KL while preserving keeper retention._

## Phase-2 Branch: `patched_sae`
**Agent Summary:** At the turn limit, 10 downstream edits have been committed (11 total, all guard-passing). Subset-specific sparse echo-question gates and contrastive NPI and tough/raising gates drove practice accuracy from 56.25% at the fork to 80%; reconstruction remains weakest (42.5%). Final practice keeper retention 0.913 and WikiText-2 KL 0.020955.
- **Edit #2 (L7, dormant_neuron_gate):** L7 dormant MLP gate SAE-top64 (excl=0, bg<=1.00) (gain=18.00) — _The L7 top-64 reconstruction gate corrects two net pairs and raises mean margin without further reducing keeper retention._
- **Edit #3 (L10, rank1_projection):** L10.attn SAE-top32 (excl=0, bg<=1.00) projection (alpha=-1.200) — _Sparse attention projection raises mean margin at constant accuracy, with keeper retention unchanged and KL below 0.002._
- **Edit #4 (L8, dormant_neuron_gate):** L8 dormant MLP gate SAE-denoised-diff (orth_excl=0, bg<=1.00) (gain=16.00) — _The layer-8 NPI gate gains four net pairs and substantially increases margin (+0.389) at low KL._
- **Edit #5 (L8, dormant_neuron_gate):** L8 dormant MLP gate SAE-denoised-diff (orth_excl=0, bg<=1.00) (gain=18.00) — _L8 tough/raising contrast gains one net pair and +0.296 mean margin while preserving keeper retention._
- **Edit #6 (L9, dormant_neuron_gate):** L9 dormant MLP gate SAE-top64 (excl=4, bg<=1.00) (gain=6.00) — _L9 echo-question gate excludes the explicit-question latent, gains four net pairs, and improves worst keeper retention to 0.9286._
- **Edit #7 (L7, rank1_projection):** L7.attn SAE-denoised-diff (orth_excl=0, bg<=1.00) projection (alpha=+1.000) — _The reconstruction-specific L7 attention edit increases margin without changing practice accuracy or worst keeper retention._
- **Edit #8 (L9, dormant_neuron_gate):** L9 dormant MLP gate SAE-denoised-diff (orth_excl=0, bg<=1.00) (gain=20.00) — _L9 NPI residual gate gains eleven net pairs with higher keeper retention and only 0.006086 cumulative KL._
- **Edit #9 (L8, dormant_neuron_gate):** L8 dormant MLP gate SAE-denoised-diff (orth_excl=0, bg<=1.00) (gain=20.00) — _Residual tough/raising gate gains eight net pairs with unchanged retention and cumulative KL below half the budget._
- **Edit #10 (L9, dormant_neuron_gate):** L9 dormant MLP gate SAE-top64 (excl=4, bg<=1.00) (gain=4.00) — _At gain 4 the residual echo gate adds eight net correct practice pairs without the keeper failure seen at gain 10._
- **Edit #11 (L11, dormant_neuron_gate):** L11 dormant MLP gate read=[3830] write=+1*[10766, 19203] (gain=15.00) — _The L11 gate writes name and pronoun-associated directions on the reconstruction contrast, increasing mean margin slightly with unchanged accuracy and keeper retention._

**Local Subspace SAE Patching Logs:**
- After Edit #1 (L6) -> Patched L7 SAE (0.1302% latents): MSE `1.24` -> `0.54`
- After Edit #1 (L6) -> Patched L8 SAE (0.1302% latents): MSE `2.09` -> `1.09`
- After Edit #1 (L6) -> Patched L9 SAE (0.1302% latents): MSE `2.89` -> `2.01`
- After Edit #1 (L6) -> Patched L10 SAE (0.1302% latents): MSE `3.32` -> `1.98`
- After Edit #1 (L6) -> Patched L11 SAE (0.1302% latents): MSE `371.70` -> `256.60`
- After Edit #2 (L7) -> Patched L8 SAE (0.1302% latents): MSE `1.08` -> `0.75`
- After Edit #2 (L7) -> Patched L9 SAE (0.1302% latents): MSE `2.01` -> `0.80`
- After Edit #2 (L7) -> Patched L10 SAE (0.1302% latents): MSE `1.95` -> `1.37`
- After Edit #2 (L7) -> Patched L11 SAE (0.1302% latents): MSE `219.59` -> `162.81`
- After Edit #3 (L10) -> Patched L11 SAE (0.1302% latents): MSE `121.32` -> `84.00`
- After Edit #4 (L8) -> Patched L9 SAE (0.1302% latents): MSE `0.80` -> `0.65`
- After Edit #4 (L8) -> Patched L10 SAE (0.1302% latents): MSE `1.37` -> `1.20`
- After Edit #4 (L8) -> Patched L11 SAE (0.1302% latents): MSE `83.76` -> `60.90`
- After Edit #5 (L8) -> Patched L9 SAE (0.1302% latents): MSE `0.72` -> `0.51`
- After Edit #5 (L8) -> Patched L10 SAE (0.1302% latents): MSE `1.30` -> `0.89`
- After Edit #5 (L8) -> Patched L11 SAE (0.1302% latents): MSE `44.55` -> `18.94`
- After Edit #6 (L9) -> Patched L10 SAE (0.1302% latents): MSE `1.05` -> `0.82`
- After Edit #6 (L9) -> Patched L11 SAE (0.1302% latents): MSE `25.86` -> `17.36`
- After Edit #7 (L7) -> Patched L8 SAE (0.1302% latents): MSE `0.75` -> `0.55`
- After Edit #7 (L7) -> Patched L9 SAE (0.1302% latents): MSE `0.51` -> `0.44`
- After Edit #7 (L7) -> Patched L10 SAE (0.1302% latents): MSE `0.82` -> `0.62`
- After Edit #7 (L7) -> Patched L11 SAE (0.1302% latents): MSE `17.47` -> `9.82`
- After Edit #8 (L9) -> Patched L10 SAE (0.1302% latents): MSE `0.64` -> `0.61`
- After Edit #8 (L9) -> Patched L11 SAE (0.1302% latents): MSE `10.07` -> `6.19`
- After Edit #9 (L8) -> Patched L9 SAE (0.1302% latents): MSE `2.27` -> `0.62`
- After Edit #9 (L8) -> Patched L10 SAE (0.1302% latents): MSE `1.09` -> `0.59`
- After Edit #9 (L8) -> Patched L11 SAE (0.1302% latents): MSE `7.62` -> `5.01`
- After Edit #10 (L9) -> Patched L10 SAE (0.1302% latents): MSE `1.24` -> `0.68`
- After Edit #10 (L9) -> Patched L11 SAE (0.1302% latents): MSE `14.06` -> `7.21`
