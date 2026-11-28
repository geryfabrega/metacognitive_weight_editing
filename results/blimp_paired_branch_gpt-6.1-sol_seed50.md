# BLIMP Paired-Branch Controlled Ablation (`gpt-6.1-sol`, seed=50)

**Shared SAE Edit #1 (L7, `dormant_neuron_gate`):** L7 dormant MLP gate read=[11434, 15444] write=+1*[14669] (gain=6.00)
- Held-Out Base -> Edit #1: `0.4813` -> `0.4799` (`-0.0014`), Margin `-0.2601` -> `-0.3015` (`-0.0414`)

| Arm | Base Held-Out | Final Held-Out | **Total Δ** | **Phase-2 Δ (vs Edit #1)** | Margin Δ | Keeper | WT2 PPL | WT2 KL | Total Edits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_sae` *(baseline)* | 0.4813 | 0.4958 | **+0.0145** | — | +0.1281 | 97.1% | 48.34 | 0.00072 | 2 |
| `frozen_sae` | 0.4813 | 0.4896 | **+0.0083** | **+0.0097** | +0.0820 | 97.1% | 48.36 | 0.00487 | 3 |
| `patched_sae` | 0.4813 | 0.4888 | **+0.0075** | **+0.0089** | +0.0180 | 97.1% | 48.32 | 0.00054 | 3 |

## Baseline Arm: `no_sae`
**Agent Summary:** Committed two no-SAE rank-1 MLP projections: L8 alpha +0.8 using principle_A_reconstruction direction and L9 alpha +1.2 using npi_present_1 direction. Practice BLiMP accuracy improved from 0.5062 to 0.525 (3 additional correct pairs), mean margin from -0.1651 to -0.0352. Final WikiText-2 KL 0.000716, perplexity 48.3368 versus baseline 48.1774, keeper retention 0.9697, all individual keeper guards passed. Echo-question edits at L7/L8, negative projections, and dormant-neuron gates produced no reliable practice gain and were not committed. Stopping conservatively after limited gains rather than over-tuning practice; proceed to strictly held-out evaluation.
- **Edit #1 (L8, rank1_projection):** L8.mlp raw diff_dir projection (alpha=+0.800) — _Layer-8 MLP positive-direction projection improves reconstruction and tough/raising accuracy, raises overall accuracy by 1.26 points and mean margin by 0.0932, with KL 0.00044 and all keeper guards passing. Suppression had the opposite effect._
- **Edit #2 (L9, rank1_projection):** L9.mlp raw diff_dir projection (alpha=+1.200) — _Complementary layer-9 NPI-targeted projection improves NPI accuracy from 57.5% to 60% and overall accuracy to 52.5%, with improved mean margin, cumulative KL 0.000716 and unchanged keeper retention 0.9697._

## Phase-2 Branch: `frozen_sae`
**Agent Summary:** Retained inherited L7 gate and added two downstream rank-one edits: L8 MLP latent 21459 alpha +.5; L11 attention latent 10282 alpha +.25. Tested both projection and dormant gates; discarded candidates lacking clear accuracy gain or violating retention. Phase-2 practice accuracy improved 51.25% to 52.50% (unmodified baseline 50.62%), echo-question accuracy 35% to 40%, mean margin -.1700 to -.0252. Final WikiText-2 KL .004868 and worst-subset keeper retention .913 pass guards. Stopped with unused budget because gains were modest and retention headroom narrow; held-out generalization remains to be evaluated. Frozen SAEs unchanged.
- **Edit #2 (L8, rank1_projection):** L8.mlp SAE proj #21459 (alpha=+0.500) — _Amplify L8 good-associated latent 21459 (AUC .005) with a moderate MLP rank-one edit. Overall practice improves .5125 to .5188 with KL .000382 and worst keeper retention .9565. Improvement is in echo questions rather than the localization subset, so evidence of transfer remains modest._
- **Edit #3 (L11, rank1_projection):** L11.attn SAE proj #10282 (alpha=+0.250) — _Modest amplification of L11 attention output along good-associated latent 10282 improves overall practice accuracy .5188 to .525 and mean margin by .1463. Halving alpha from .5 to .25 restores every keeper retention guard (.913 worst) while keeping WikiText KL .004868. Targeted tough/raising accuracy is unchanged, so do not infer subset-specific or held-out gains._

## Phase-2 Branch: `patched_sae`
**Agent Summary:** Retained inherited L7 gate and committed two complementary downstream rank-1 MLP amplifications: L9 feature 16914 alpha +0.6 (pronoun/action, reconstruction) and L10 feature 10474 alpha +0.8 (adjective qualities, tough/raising). Re-localized patched downstream SAEs after commits. Fork practice accuracy improved .5125 to .5312 (baseline .5062); reconstruction .50→.525, NPI .575→.60, tough/raising .625→.65, echo unchanged .35. Final committed KL .000544 <= .05; keeper retention .9565 >= .9; PPL 48.3157. Tested both projection and sparse gates; unhelpful L8 and L11 candidates and question suppression were not committed. Stopping on diminishing returns rather than spending remaining edits on weak or negative practice evidence. Held-out generalization remains to be evaluated.
- **Edit #2 (L9, rank1_projection):** L9.mlp SAE proj #16914 (alpha=+0.600) — _Amplify L9 pronoun/action feature 16914, strongly associated with grammatical reconstruction spans (AUC .15). Improves reconstruction and NPI accuracy by 2.5 points each, overall by 1.25 points, and mean margin by .0218; cumulative KL .000188 and keeper retention .9565 pass guards. Earlier L8 candidates lacked targeted gains and were not committed._
- **Edit #3 (L10, rank1_projection):** L10.mlp SAE proj #10474 (alpha=+0.800) — _Amplify L10 MLP adjective-quality feature 10474, good-associated in tough-versus-raising pairs. Target accuracy improves .625 to .65 and overall .525 to .5312, with mean margin +.0406. Cumulative WikiText KL .000544 and keeper retention .9565 pass; question keeper accuracy is preserved or improved._

**Local Subspace SAE Patching Logs:**
- After Edit #1 (L7) -> Patched L8 SAE (0.1302% latents): MSE `947338.31` -> `288538.72`
- After Edit #1 (L7) -> Patched L9 SAE (0.1302% latents): MSE `829092.44` -> `218576.72`
- After Edit #1 (L7) -> Patched L10 SAE (0.1302% latents): MSE `655131.44` -> `404132.94`
- After Edit #1 (L7) -> Patched L11 SAE (0.1302% latents): MSE `1148288.62` -> `373058.47`
- After Edit #2 (L9) -> Patched L10 SAE (0.1302% latents): MSE `410086.81` -> `223814.19`
- After Edit #2 (L9) -> Patched L11 SAE (0.1302% latents): MSE `377431.53` -> `27214.57`
- After Edit #3 (L10) -> Patched L11 SAE (0.1302% latents): MSE `27921.30` -> `10639.97`
