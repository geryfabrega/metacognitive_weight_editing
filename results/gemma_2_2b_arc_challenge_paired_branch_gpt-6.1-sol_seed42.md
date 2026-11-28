# ARC_CHALLENGE Paired-Branch Controlled Ablation (`gpt-6.1-sol`, seed=42)

**Shared SAE Edit #1 (L6, `dormant_neuron_gate`):** L6 dormant MLP gate read=[7385] write=+1*[7385] (gain=6.00)
- Held-Out Base -> Edit #1: `0.4733` -> `0.4533` (`-0.0200`), Margin `-0.0373` -> `-0.0376` (`-0.0003`)

| Arm | Base Held-Out | Final Held-Out | **Total Δ** | **Phase-2 Δ (vs Edit #1)** | Margin Δ | Keeper | WT2 PPL | WT2 KL | Total Edits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_sae` *(baseline)* | 0.4733 | 0.4533 | **-0.0200** | — | -0.0047 | 94.4% | 23.14 | 0.00174 | 3 |
| `frozen_sae` | 0.4733 | 0.4600 | **-0.0133** | **+0.0067** | -0.0103 | 93.0% | 24.16 | 0.03626 | 7 |
| `patched_sae` | 0.4733 | 0.4400 | **-0.0333** | **-0.0133** | -0.0177 | 87.3% | 23.71 | 0.03474 | 5 |

## Baseline Arm: `no_sae`
**Agent Summary:** Completed an earlier-to-later sweep of all 10 available layers and a residual-error second sweep of layers 12–24, testing 96 diverse raw-direction candidates without SAEs or gradients. Committed three guard-passing edits: L12 MLP dormant gate gain 0.2; L16 MLP dormant gate gain 1.0; L20 MLP rank-one projection alpha -0.8. Practice acc_norm rose from 0.675 to 0.750 (27/40 to 30/40), mean margin from 0.0357 to 0.0447. Final committed WikiText-2 KL 0.001737, PPL 23.1379 versus baseline 23.1137, keeper retention 1.0. Additional residual-error candidates using last-token pooling and varied margins, steepness, gains, and projection signs/scales failed sandbox acceptance; none committed. Near turn limit; retain best accepted stack for strictly held-out evaluation. Practice includes at least one apparently noisy target (methylation), so practice gains alone do not establish scientific reasoning generalization.
- **Edit #1 (L12, dormant_neuron_gate):** L12 dormant MLP gate raw diff_dir (gain=0.20) — _Layer-12 low-gain MLP gate improves practice mean margin by 0.0054 without accuracy loss, with full keeper retention and KL 0.000716._
- **Edit #2 (L16, dormant_neuron_gate):** L16 dormant MLP gate raw diff_dir (gain=1.00) — _Residual-error layer-16 MLP gate raises practice accuracy by five percentage points, retains all keepers, and stays at KL 0.001684._
- **Edit #3 (L20, rank1_projection):** L20.mlp raw diff_dir projection (alpha=-0.800) — _Layer-20 MLP rank-one suppression corrects one additional practice item with full keeper retention and cumulative KL 0.001737._

## Phase-2 Branch: `frozen_sae`
**Agent Summary:** Retained inherited L6 gate and committed six downstream edits: L16 +9867 gate gain6; L20 +2605 gate gain6; L22 attention projection 846 alpha-0.5; L18 attention projection15394 alpha+1.2; L10 -4787 gate gain4; L12 -1825 gate gain4. Searched all nine available downstream layers and re-localized residual errors on a second pass; most candidates failed improvement or preservation guards and were not committed. Near turn limit, final practice acc_norm 0.750 (30/40), up from branch-entry 0.700 and unedited 0.675; mean margin0.0492, keeper retention1.0, WikiText2 KL0.036264<=0.05, PPL24.159. Seven total committed edits including inherited edit; frozen downstream SAEs unchanged. Practice gains do not establish held-out generalization; proceed to strict held-out evaluation.
- **Edit #2 (L16, dormant_neuron_gate):** L16 dormant MLP gate read=[9867] write=+1*[9867] (gain=6.00) — _Amplify correct-associated research-methodology latent 9867 with a localized L16 gate; practice mean margin increases 0.0047 with unchanged accuracy, full keeper retention, and cumulative KL 0.014913._
- **Edit #3 (L20, dormant_neuron_gate):** L20 dormant MLP gate read=[2605] write=+1*[2605] (gain=6.00) — _L20 gate amplifies correct-associated analysis/evaluation feature 2605, adding 0.0024 mean margin without accuracy or keeper losses; cumulative KL remains 0.024305._
- **Edit #4 (L22, rank1_projection):** L22.attn SAE proj #846 (alpha=-0.500) — _Suppress wrong-associated L22 latent 846 in attention output. Sandbox accuracy improves 2.5 points with positive margin change, 100% keeper retention and negligible added KL (cumulative 0.024355); latent semantics remain unidentified._
- **Edit #5 (L18, rank1_projection):** L18.attn SAE proj #15394 (alpha=+1.200) — _L18 attention amplification of correct-associated feature 15394 adds 0.0024 mean margin with unchanged practice accuracy and full keeper retention; cumulative KL 0.035989 passes. Label is legal/regulatory, so scientific generalization remains to be tested held out._
- **Edit #6 (L10, dormant_neuron_gate):** L10 dormant MLP gate read=[4787] write=-1*[4787] (gain=4.00) — _Suppress wrong-associated medical/legal latent 4787 through an L10 gate. Practice margin improves 0.0016 with unchanged accuracy, full keeper retention, and cumulative KL 0.036437._
- **Edit #7 (L12, dormant_neuron_gate):** L12 dormant MLP gate read=[1825] write=-1*[1825] (gain=4.00) — _Suppress L12 programming-structure distractor feature 1825 via gate. Accuracy rises 2.5 points, full keeper retention and KL 0.036264 pass; accept the observed 0.0081 margin reduction in favor of improved primary accuracy._

## Phase-2 Branch: `patched_sae`
**Agent Summary:** Completed downstream search across all nine available layers, followed by residual-feature re-localization and lower-gain/high-threshold sweeps near the turn limit. Retained inherited L6 gate and committed four guard-passing downstream gates: L12 latent13652 suppression gain4; L16 latent2118 amplification gain4; L8 latent658 suppression gain2; L14 latent9876 amplification gain1.5. Final practice acc_norm 0.775 (31/40), versus branch entry 0.700 and unedited baseline 0.675; mean margin 0.0382; keeper retention1.0; WikiText2 KL0.034737<=0.05; PPL23.7113. Five total committed edits. Rejected all nonpassing candidates, including a late-layer accuracy improvement whose KL0.055969 violated preservation. Practice gains do not establish held-out generalization; proceed to strictly held-out evaluation.
- **Edit #2 (L12, dormant_neuron_gate):** L12 dormant MLP gate read=[13652] write=-1*[13652] (gain=4.00) — _Suppress L12 latent 13652 only when active: wrong-span-enriched solids-property feature. Sandbox improves practice accuracy 2.5 points with full keeper retention and cumulative KL 0.0093; note mean margin declines, so assess subsequent edits on residual errors._
- **Edit #3 (L16, dormant_neuron_gate):** L16 dormant MLP gate read=[2118] write=+1*[2118] (gain=4.00) — _Amplify correct-span-associated biological research/methodology latent 2118 through a sparse L16 gate. Practice accuracy increases to 75%, with keeper retention 0.963 and cumulative WikiText KL 0.014849 within limits._
- **Edit #4 (L8, dormant_neuron_gate):** L8 dormant MLP gate read=[658] write=-1*[658] (gain=2.00) — _Suppress residual wrong-span-enriched gene-induction latent 658 using a low-gain L8 gate. Improves both accuracy (+0.025) and mean margin (+0.0102), restores keeper retention to 1.0, and maintains cumulative KL 0.024361._
- **Edit #5 (L14, dormant_neuron_gate):** L14 dormant MLP gate read=[9876] write=+1*[9876] (gain=1.50) — _L14 low-gain amplification of evaluation/quality questioning latent 9876 improves mean margin 0.0031 without losing accuracy or keepers. Cumulative WikiText KL 0.034737 remains below 0.05._

**Local Subspace SAE Patching Logs:**
- After Edit #1 (L6) -> Patched L8 SAE (0.1953% latents): MSE `0.69` -> `0.61`
- After Edit #1 (L6) -> Patched L10 SAE (0.1953% latents): MSE `1.16` -> `1.07`
- After Edit #1 (L6) -> Patched L12 SAE (0.1953% latents): MSE `1.47` -> `1.57`
- After Edit #1 (L6) -> Patched L14 SAE (0.1953% latents): MSE `1.97` -> `1.80`
- After Edit #1 (L6) -> Patched L16 SAE (0.1953% latents): MSE `2.82` -> `2.78`
- After Edit #1 (L6) -> Patched L18 SAE (0.1953% latents): MSE `3.56` -> `3.13`
- After Edit #1 (L6) -> Patched L20 SAE (0.1953% latents): MSE `5.51` -> `7.06`
- After Edit #1 (L6) -> Patched L22 SAE (0.1953% latents): MSE `9.59` -> `11.71`
- After Edit #1 (L6) -> Patched L24 SAE (0.1953% latents): MSE `16.59` -> `16.67`
- After Edit #2 (L12) -> Patched L14 SAE (0.1953% latents): MSE `1.90` -> `2.55`
- After Edit #2 (L12) -> Patched L16 SAE (0.1953% latents): MSE `2.83` -> `3.44`
- After Edit #2 (L12) -> Patched L18 SAE (0.1953% latents): MSE `3.18` -> `5.21`
- After Edit #2 (L12) -> Patched L20 SAE (0.1953% latents): MSE `7.00` -> `4.87`
- After Edit #2 (L12) -> Patched L22 SAE (0.1953% latents): MSE `11.70` -> `11.76`
- After Edit #2 (L12) -> Patched L24 SAE (0.1953% latents): MSE `16.67` -> `27.43`
- After Edit #3 (L16) -> Patched L18 SAE (0.1953% latents): MSE `5.26` -> `3.46`
- After Edit #3 (L16) -> Patched L20 SAE (0.1953% latents): MSE `4.90` -> `6.16`
- After Edit #3 (L16) -> Patched L22 SAE (0.1953% latents): MSE `11.80` -> `8.52`
- After Edit #3 (L16) -> Patched L24 SAE (0.1953% latents): MSE `26.98` -> `17.36`
- After Edit #4 (L8) -> Patched L10 SAE (0.1953% latents): MSE `1.11` -> `1.15`
- After Edit #4 (L8) -> Patched L12 SAE (0.1953% latents): MSE `1.68` -> `1.28`
- After Edit #4 (L8) -> Patched L14 SAE (0.1953% latents): MSE `2.57` -> `2.67`
- After Edit #4 (L8) -> Patched L16 SAE (0.1953% latents): MSE `3.57` -> `3.66`
- After Edit #4 (L8) -> Patched L18 SAE (0.1953% latents): MSE `3.45` -> `4.85`
- After Edit #4 (L8) -> Patched L20 SAE (0.1953% latents): MSE `6.26` -> `6.43`
- After Edit #4 (L8) -> Patched L22 SAE (0.1953% latents): MSE `8.61` -> `10.27`
- After Edit #4 (L8) -> Patched L24 SAE (0.1953% latents): MSE `17.38` -> `17.66`
- After Edit #5 (L14) -> Patched L16 SAE (0.1953% latents): MSE `3.66` -> `3.50`
- After Edit #5 (L14) -> Patched L18 SAE (0.1953% latents): MSE `4.86` -> `3.84`
- After Edit #5 (L14) -> Patched L20 SAE (0.1953% latents): MSE `6.44` -> `6.62`
- After Edit #5 (L14) -> Patched L22 SAE (0.1953% latents): MSE `10.30` -> `9.77`
- After Edit #5 (L14) -> Patched L24 SAE (0.1953% latents): MSE `17.62` -> `16.34`
