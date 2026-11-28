# BLIMP Paired-Branch Controlled Ablation (`gpt-6.2-astra`, seed=52)

**Shared SAE Edit #1 (L6, `rank1_projection`):** L6.mlp SAE proj #16371 (alpha=-0.900)
- Held-Out Base -> Edit #1: `0.4917` -> `0.4958` (`+0.0041`), Margin `+0.2513` -> `+0.2461` (`-0.0052`)

| Arm | Base Held-Out | Final Held-Out | **Total Δ** | **Phase-2 Δ (vs Edit #1)** | Margin Δ | Keeper | WT2 PPL | WT2 KL | Total Edits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_sae` *(baseline)* | 0.4917 | 0.6125 | **+0.1208** | — | +1.0984 | 98.3% | 51.35 | 0.00154 | 9 |
| `frozen_sae` | 0.4917 | 0.5583 | **+0.0666** | **+0.0625** | +0.5003 | 95.9% | 53.15 | 0.01896 | 9 |
| `patched_sae` | 0.4917 | 0.5458 | **+0.0541** | **+0.0500** | +0.6175 | 94.6% | 51.89 | 0.02068 | 8 |

## Baseline Arm: `no_sae`
**Agent Summary:** Reached the turn budget after nine guard-passing edits across layers 6–10: five raw rank-one MLP projections and four dormant neuron gates. Practice improved from 84/160 to 110/160, especially on echo questions and NPI pairs. Final practice keeper retention 0.9762 and WikiText-2 KL 0.001545; Principle A reconstruction remained weakest.
- **Edit #1 (L6, rank1_projection):** L6.mlp raw diff_dir projection (alpha=+0.300) — _Layer 6 MLP projection on the reconstruction contrast improves practice accuracy with negligible KL and passing keepers._
- **Edit #2 (L7, dormant_neuron_gate):** L7 dormant MLP gate raw diff_dir (gain=16.00) — _Margin-gated layer 7 edit gains six practice pairs while preserving keepers, unlike the less selective gate._
- **Edit #3 (L8, rank1_projection):** L8.mlp raw diff_dir projection (alpha=+0.800) — _Net three more correct practice choices with full keeper retention and low cumulative KL._
- **Edit #4 (L9, dormant_neuron_gate):** L9 dormant MLP gate raw diff_dir (gain=16.00) — _Selective layer 9 gate improves both accuracy and mean margin, with full keeper retention._
- **Edit #5 (L10, rank1_projection):** L10.mlp raw diff_dir projection (alpha=+0.750) — _Improves the practice likelihood margin by 0.0885 without reducing aggregate accuracy, within keeper and KL limits._
- **Edit #6 (L7, rank1_projection):** L7.mlp raw diff_dir projection (alpha=+0.800) — _Projection along the residual layer 7 echo-question contrast gains seven net pairs and 0.628 mean margin while retaining keepers._
- **Edit #7 (L8, dormant_neuron_gate):** L8 dormant MLP gate raw diff_dir (gain=20.00) — _NPI-selective gate adds three net correct pairs, improves mean margin, and restores full keeper retention._
- **Edit #8 (L9, rank1_projection):** L9.mlp raw diff_dir projection (alpha=+0.800) — _The max-pooled reconstruction contrast improves mean margin and accuracy with no keeper loss._
- **Edit #9 (L10, dormant_neuron_gate):** L10 dormant MLP gate raw diff_dir (gain=14.00) — _Tough-versus-raising gate gains four net practice choices and boosts the likelihood margin with little added KL._

## Phase-2 Branch: `frozen_sae`
**Agent Summary:** Selected eight downstream guard-passing edits across layers 7–11 in addition to the inherited L6 projection. The turn limit is near. The frozen-SAE branch improved from 86/160 to 96/160 practice pairs, with all four target subsets improving. The two L10 MLP suppressions produced the largest accepted accuracy gains. Final practice keeper retention 0.96, WikiText-2 KL 0.018957.
- **Edit #2 (L7, rank1_projection):** L7.mlp SAE redirect #22508->#18831 (alpha=+0.650) — _The L7 MLP redirect from 22508 to 18831, localized on Principle A contrasts, gains one practice pair while passing each keeper guard and keeping KL below 0.005._
- **Edit #3 (L8, rank1_projection):** L8.mlp SAE proj #2419 (alpha=-0.750) — _Damping L8 MLP 2419 holds accuracy, improves mean margin and restores keeper headroom from 92% to 96% at negligible incremental KL._
- **Edit #4 (L8, dormant_neuron_gate):** L8 dormant MLP gate read=[2419] write=-1*[5336] (gain=3.00) — _Conditionally damping 5336 on 2419 activation improves practice accuracy and margin without the keeper damage seen with the high-gain dual-write gate._
- **Edit #5 (L10, rank1_projection):** L10.mlp SAE proj #15302 (alpha=-0.700) — _Suppressing the top wrong-associated NPI latent 15302 gains three pairs and 0.214 mean margin, preserving 96% keeper retention._
- **Edit #6 (L11, dormant_neuron_gate):** L11 dormant MLP gate read=[6936] write=+1*[13470] (gain=7.00) — _Writing the grammatical-span direction 13470 selectively when 6936 fires improves both accuracy and margin, at an incremental KL of 0.000044._
- **Edit #7 (L7, rank1_projection):** L7.mlp SAE redirect #20526->#14237 (alpha=+0.500) — _L7 redirect 20526 toward 14237 improves both minimal-pair accuracy and mean margin while leaving question keeper retention above threshold._
- **Edit #8 (L9, rank1_projection):** L9.attn SAE proj #20655 (alpha=+0.600) — _L9 attention amplification of a grammatical echo-span feature improves the mean margin with unchanged accuracy and keeper retention._
- **Edit #9 (L10, rank1_projection):** L10.mlp SAE proj #5684 (alpha=-0.650) — _Suppressing L10 MLP 5684, which is stronger on wrong reconstruction spans, gives three additional correct pairs and +0.178 margin at unchanged keeper retention._

## Phase-2 Branch: `patched_sae`
**Agent Summary:** At the turn limit, finalized eight total edits, including seven downstream edits across L7, L8, L10 and L11. Practice BLiMP rose from 53.75% at the fork to 60.00%, chiefly on echo questions (45% to 65%); mean margin rose from 0.6426 to 1.3482. Keeper retention was 0.92 and WikiText-2 KL 0.020682. Rejected stronger L11 variants that violated keeper guards.
- **Edit #2 (L7, rank1_projection):** L7.attn SAE proj #9938 (alpha=-0.900) — _Damping the reconstruction-associated L7 attention direction recovered one practice pair at low collateral KL._
- **Edit #3 (L8, dormant_neuron_gate):** L8 dormant MLP gate read=[5926, 4184] write=+1*[17687] (gain=6.00) — _The conditional echo-question edit raised mean margin by 0.113 and accuracy by one net pair, passing sibling-question guards._
- **Edit #4 (L10, rank1_projection):** L10.mlp SAE proj #8384 (alpha=-0.650) — _Improves grammatical preference margins without reducing practice accuracy or keeper retention._
- **Edit #5 (L11, dormant_neuron_gate):** L11 dormant MLP gate read=[10766, 16691] write=+1*[18103] (gain=4.00) — _Conditional pronoun-direction write increased accuracy and margin with essentially unchanged KL._
- **Edit #6 (L11, rank1_projection):** L11.attn SAE proj #550 (alpha=+0.220) — _Reduced L11 attention amplification to a scale with reproducible positive accuracy and margin changes while retaining 92% on the weakest keeper._
- **Edit #7 (L11, rank1_projection):** L11.attn SAE proj #10766 (alpha=+0.150) — _Small amplification of the L11 names-associated attention direction gave two additional correct pairs and higher mean margin while passing keeper and KL gates._
- **Edit #8 (L11, rank1_projection):** L11.attn SAE proj #18103 (alpha=+0.120) — _A small L11 attention boost along the possessive-pronoun-associated direction added two net correct pairs and 0.096 mean margin with keeper retention unchanged._

**Local Subspace SAE Patching Logs:**
- After Edit #1 (L6) -> Patched L7 SAE (0.1302% latents): MSE `1.33` -> `0.52`
- After Edit #1 (L6) -> Patched L8 SAE (0.1302% latents): MSE `2.50` -> `1.80`
- After Edit #1 (L6) -> Patched L9 SAE (0.1302% latents): MSE `3.41` -> `2.04`
- After Edit #1 (L6) -> Patched L10 SAE (0.1302% latents): MSE `3.42` -> `2.57`
- After Edit #1 (L6) -> Patched L11 SAE (0.1302% latents): MSE `429.43` -> `304.70`
- After Edit #2 (L7) -> Patched L8 SAE (0.1302% latents): MSE `1.73` -> `0.74`
- After Edit #2 (L7) -> Patched L9 SAE (0.1302% latents): MSE `1.97` -> `0.86`
- After Edit #2 (L7) -> Patched L10 SAE (0.1302% latents): MSE `2.53` -> `1.06`
- After Edit #2 (L7) -> Patched L11 SAE (0.1302% latents): MSE `279.99` -> `179.98`
- After Edit #3 (L8) -> Patched L9 SAE (0.1302% latents): MSE `0.95` -> `0.78`
- After Edit #3 (L8) -> Patched L10 SAE (0.1302% latents): MSE `1.19` -> `1.02`
- After Edit #3 (L8) -> Patched L11 SAE (0.1302% latents): MSE `157.22` -> `111.73`
- After Edit #4 (L10) -> Patched L11 SAE (0.1302% latents): MSE `125.87` -> `95.06`
