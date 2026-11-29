# BLIMP Paired-Branch Controlled Ablation (`gpt-6.2-astra`, seed=54)

**Shared SAE Edit #1 (L6, `dormant_neuron_gate`):** L6 dormant MLP gate SAE-denoised-diff (orth_excl=5, bg<=0.35) (gain=10.00)
- Held-Out Base -> Edit #1: `0.6167` -> `0.6167` (`+0.0000`), Margin `+0.7752` -> `+0.8343` (`+0.0591`)

| Arm | Base Held-Out | Final Held-Out | **Total Δ** | **Phase-2 Δ (vs Edit #1)** | Margin Δ | Keeper | WT2 PPL | WT2 KL | Total Edits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_sae` *(baseline)* | 0.6167 | 0.6958 | **+0.0791** | — | +0.8515 | 81.8% | 51.79 | 0.00434 | 7 |
| `frozen_sae` | 0.6167 | 0.7292 | **+0.1125** | **+0.1125** | +1.6375 | 97.8% | 52.86 | 0.03135 | 10 |
| `patched_sae` | 0.6167 | 0.7375 | **+0.1208** | **+0.1208** | +1.7089 | 88.6% | 52.58 | 0.01647 | 11 |

## Baseline Arm: `no_sae`
**Agent Summary:** Near the 32-turn limit, seven guard-passing edits across layers 6, 7, 8, 10 and 11 raised practice BLiMP from 91/160 to 106/160. The L7 echo-question gate produced the largest gain. Additional sweeps often failed individual keeper retention; final practice retention 0.9118, KL 0.004345.
- **Edit #1 (L6, rank1_projection):** L6.mlp raw diff_dir projection (alpha=-0.200) — _The small layer-6 reconstruction projection improves practice accuracy and margin with full keeper retention._
- **Edit #2 (L7, dormant_neuron_gate):** L7 dormant MLP gate raw diff_dir (gain=8.00) — _Gate produced a seven-pair net gain and stronger margins while passing every keeper guard._
- **Edit #3 (L8, rank1_projection):** L8.mlp raw diff_dir projection (alpha=+0.800) — _Positive L8 MLP projection improves practice by three pairs without further loss in minimum keeper retention._
- **Edit #4 (L10, rank1_projection):** L10.mlp raw diff_dir projection (alpha=+0.500) — _Two additional correct pairs, improved margin, low KL on the NPI-targeted L10 sweep._
- **Edit #5 (L11, rank1_projection):** L11.mlp raw diff_dir projection (alpha=-0.300) — _Halving the L11 MLP suppression retains keepers and gains a pair at modest KL._
- **Edit #6 (L10, rank1_projection):** L10.mlp raw diff_dir projection (alpha=+0.200) — _Small L10 residual projection adds one correct pair and raises margins with all guards intact._
- **Edit #7 (L11, rank1_projection):** L11.mlp raw diff_dir projection (alpha=+0.550) — _Raises residual tough-vs-raising direction's average practice margin with unchanged accuracy and passing keeper and KL metrics._

## Phase-2 Branch: `frozen_sae`
**Agent Summary:** Completed two sequential sweeps across downstream layers within the 32-turn budget. Nine downstream edits plus inherited L6 gate take practice accuracy from 58.75% at the fork to 70.63%, with improvements in all four subsets, minimum keeper retention 97.06%, and WikiText-2 KL 0.031349. Frozen SAEs were used throughout.
- **Edit #2 (L7, dormant_neuron_gate):** L7 dormant MLP gate SAE-denoised-diff (orth_excl=5, bg<=0.35) (gain=15.00) — _Echo-question denoised gate improved accuracy by four pairs and margin by 0.4314 while excluding generic question latents and passing keeper guards._
- **Edit #3 (L8, rank1_projection):** L8.mlp SAE-denoised-diff (orth_excl=4, bg<=1.00) projection (alpha=+1.500) — _Denoised MLP projection on Principle A added three correct pairs with positive margin gain and no reduction in minimum keeper retention._
- **Edit #4 (L9, dormant_neuron_gate):** L9 dormant MLP gate SAE-denoised-diff (orth_excl=4, bg<=1.00) (gain=10.00) — _NPI-specific gate was the only tested edit with a clear accuracy and margin gain, with minimum keeper retention still above 0.90._
- **Edit #5 (L10, rank1_projection):** L10.mlp SAE-denoised-diff (orth_excl=3, bg<=1.00) projection (alpha=+1.000) — _Improves accuracy and margin on aggregate without further reducing keeper retention; reversal of its sign was strongly detrimental._
- **Edit #6 (L11, rank1_projection):** L11.attn SAE-denoised-diff (orth_excl=4, bg<=1.00) projection (alpha=+0.650) — _Positive L11 attention edit improved margin by 0.576 and accuracy by four pairs; retention recovered to 0.9706. Both tested positive scales showed the accuracy gain._
- **Edit #7 (L7, rank1_projection):** L7.attn SAE-denoised-diff (orth_excl=4, bg<=1.00) projection (alpha=+0.850) — _Small positive average margin change with unchanged accuracy and keepers, and negligible added KL._
- **Edit #8 (L8, rank1_projection):** L8.mlp SAE proj #4790 (alpha=-0.800) — _Damping the L8 verb-of-ability latent correlated with tough/raising failures improved mean margin with retention unchanged and very small marginal KL._
- **Edit #9 (L9, rank1_projection):** L9.mlp SAE proj #21753 (alpha=+0.700) — _L9 latent 21753 distinguished grammatical reconstruction spans (AUC 0.083); amplification modestly improved margins while leaving retention unchanged._
- **Edit #10 (L10, rank1_projection):** L10.mlp SAE-denoised-diff (orth_excl=3, bg<=1.00) projection (alpha=+0.650) — _Both mean- and max-pooled residual reconstruction projections improved accuracy; mean pooling yielded the greater margin and accuracy gains, without reducing retention._

## Phase-2 Branch: `patched_sae`
**Agent Summary:** Committed 10 downstream edits across L7–L11 (11 total including inherited L6), within the 32-turn budget. Practice improved from 94/160 at fork to 121/160, with all committed candidates guard-passing. Final practice keeper retention 0.9118, WikiText-2 KL 0.016469. Gains concentrated in echo questions, NPIs, and tough vs raising; Principle A remained weakest.
- **Edit #2 (L7, rank1_projection):** L7.mlp SAE proj #9822 (alpha=+0.600) — _Amplify the good-side participant/action feature rather than suppress fronted questions; the practice margin improved with little KL._
- **Edit #3 (L8, rank1_projection):** L8.mlp SAE proj #5760 (alpha=+1.000) — _Amplifying the good-side personal-pronoun feature improved accuracy and margin with minimal KL on the reconstruction sweep._
- **Edit #4 (L9, dormant_neuron_gate):** L9 dormant MLP gate SAE-denoised-diff (orth_excl=4, bg<=1.00) (gain=16.00) — _NPI-targeted gate gave a positive accuracy delta and +0.1274 mean margin without violating the individual keeper guard._
- **Edit #5 (L10, dormant_neuron_gate):** L10 dormant MLP gate SAE-denoised-diff (orth_excl=5, bg<=1.00) (gain=15.00) — _Stripping name and topical latents from the tough/raising direction yielded eight more correct practice pairs and improved margin at unchanged keeper retention._
- **Edit #6 (L11, rank1_projection):** L11.attn SAE-denoised-diff (orth_excl=5, bg<=1.00) projection (alpha=+0.400) — _Positive attention scaling improved mean margin and restored keeper headroom, whereas the negative sign degraded both._
- **Edit #7 (L7, dormant_neuron_gate):** L7 dormant MLP gate SAE-top64 (excl=2, bg<=1.00) (gain=9.00) — _At gain 9, the echo-question gate excluding two generic question latents improved practice by six pairs while preserving sibling keeper subsets._
- **Edit #8 (L8, dormant_neuron_gate):** L8 dormant MLP gate SAE-top48 (excl=4, bg<=1.00) (gain=18.00) — _Last-token sparse gate improves margin while excluding punctuation and three unrelated topical latents; keeper retention is unchanged._
- **Edit #9 (L10, dormant_neuron_gate):** L10 dormant MLP gate SAE-denoised-diff (orth_excl=4, bg<=1.00) (gain=18.00) — _The layer-10 denoised NPI gate adds four net correct pairs and improves margin with no additional KL or keeper loss._
- **Edit #10 (L11, rank1_projection):** L11.attn SAE-denoised-diff (orth_excl=7, bg<=1.00) projection (alpha=+0.250) — _The modest L11 echo-question attention projection improves accuracy and margin with seven topical features excluded and no reduction in keeper retention._
- **Edit #11 (L7, dormant_neuron_gate):** L7 dormant MLP gate SAE-denoised-diff (orth_excl=4, bg<=1.00) (gain=8.00) — _The gain-8 L7 gate adds two net correct pairs with higher mean margin, excludes generic question features, and passes every practice guard._

**Local Subspace SAE Patching Logs:**
- After Edit #1 (L6) -> Patched L7 SAE (0.1302% latents): MSE `1.17` -> `0.36`
- After Edit #1 (L6) -> Patched L8 SAE (0.1302% latents): MSE `2.04` -> `1.64`
- After Edit #1 (L6) -> Patched L9 SAE (0.1302% latents): MSE `3.42` -> `2.27`
- After Edit #1 (L6) -> Patched L10 SAE (0.1302% latents): MSE `4.04` -> `2.85`
- After Edit #1 (L6) -> Patched L11 SAE (0.1302% latents): MSE `454.51` -> `327.31`
- After Edit #2 (L7) -> Patched L8 SAE (0.1302% latents): MSE `1.65` -> `0.56`
- After Edit #2 (L7) -> Patched L9 SAE (0.1302% latents): MSE `2.26` -> `1.22`
- After Edit #2 (L7) -> Patched L10 SAE (0.1302% latents): MSE `2.85` -> `1.21`
- After Edit #2 (L7) -> Patched L11 SAE (0.1302% latents): MSE `324.05` -> `224.24`
- After Edit #3 (L8) -> Patched L9 SAE (0.1302% latents): MSE `1.25` -> `1.08`
- After Edit #3 (L8) -> Patched L10 SAE (0.1302% latents): MSE `1.22` -> `1.08`
- After Edit #3 (L8) -> Patched L11 SAE (0.1302% latents): MSE `241.02` -> `181.03`
- After Edit #4 (L9) -> Patched L10 SAE (0.1302% latents): MSE `1.08` -> `0.70`
- After Edit #4 (L9) -> Patched L11 SAE (0.1302% latents): MSE `182.76` -> `132.58`
- After Edit #5 (L10) -> Patched L11 SAE (0.1302% latents): MSE `232.26` -> `162.87`
- After Edit #7 (L7) -> Patched L8 SAE (0.1302% latents): MSE `1.00` -> `0.61`
- After Edit #7 (L7) -> Patched L9 SAE (0.1302% latents): MSE `1.47` -> `1.29`
- After Edit #7 (L7) -> Patched L10 SAE (0.1302% latents): MSE `1.07` -> `0.70`
- After Edit #7 (L7) -> Patched L11 SAE (0.1302% latents): MSE `175.70` -> `105.29`
- After Edit #8 (L8) -> Patched L9 SAE (0.1302% latents): MSE `4.73` -> `3.33`
- After Edit #8 (L8) -> Patched L10 SAE (0.1302% latents): MSE `1.78` -> `0.77`
- After Edit #8 (L8) -> Patched L11 SAE (0.1302% latents): MSE `218.24` -> `174.47`
- After Edit #9 (L10) -> Patched L11 SAE (0.1302% latents): MSE `172.71` -> `147.00`
- After Edit #11 (L7) -> Patched L8 SAE (0.1302% latents): MSE `0.62` -> `0.47`
- After Edit #11 (L7) -> Patched L9 SAE (0.1302% latents): MSE `3.31` -> `1.11`
- After Edit #11 (L7) -> Patched L10 SAE (0.1302% latents): MSE `0.77` -> `0.63`
- After Edit #11 (L7) -> Patched L11 SAE (0.1302% latents): MSE `147.98` -> `130.60`
