# BLIMP Paired-Branch Controlled Ablation (`gpt-6.2-astra`, seed=51)

**Shared SAE Edit #1 (L6, `dormant_neuron_gate`):** L6 dormant MLP gate read=[23227] write=-1*[23227] (gain=4.00)
- Held-Out Base -> Edit #1: `0.5542` -> `0.5625` (`+0.0083`), Margin `+0.3509` -> `+0.4180` (`+0.0671`)

| Arm | Base Held-Out | Final Held-Out | **Total Δ** | **Phase-2 Δ (vs Edit #1)** | Margin Δ | Keeper | WT2 PPL | WT2 KL | Total Edits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_sae` *(baseline)* | 0.5542 | 0.6333 | **+0.0791** | — | +0.7488 | 96.3% | 52.15 | 0.00932 | 8 |
| `frozen_sae` | 0.5542 | 0.5875 | **+0.0333** | **+0.0250** | +0.4587 | 74.1% | 51.77 | 0.00642 | 9 |
| `patched_sae` | 0.5542 | 0.5583 | **+0.0041** | **-0.0042** | +0.1548 | 66.7% | 51.24 | 0.00500 | 7 |

## Baseline Arm: `no_sae`
**Agent Summary:** Reached the 32-turn budget with eight no-SAE edits across layers 6–11: six rank-one MLP projections and two selective dormant-neuron gates. Practice accuracy rose from 82/160 to 98/160, with mean margin 0.057 to 0.708. Final practice keeper retention 0.9231 and WikiText-2 KL 0.009323 passed both guards.
- **Edit #1 (L6, rank1_projection):** L6.mlp raw diff_dir projection (alpha=-0.250) — _Small layer-6 MLP projection recovered a practice pair with full keeper retention and negligible KL._
- **Edit #2 (L8, rank1_projection):** L8.mlp raw diff_dir projection (alpha=-0.800) — _Layer-8 MLP suppression improved both accuracy and margin without practice keeper losses._
- **Edit #3 (L9, rank1_projection):** L9.mlp raw diff_dir projection (alpha=-0.800) — _Improved mean grammatical margin with unchanged accuracy and comfortable keeper headroom._
- **Edit #4 (L10, rank1_projection):** L10.mlp raw diff_dir projection (alpha=+0.800) — _Positive reconstruction contrast on L10 MLP improved practice accuracy and margin together within both guards._
- **Edit #5 (L11, rank1_projection):** L11.mlp raw diff_dir projection (alpha=+0.600) — _Prefer the L11 MLP gain in accuracy and margin to the more costly attention projection; retain KL headroom._
- **Edit #6 (L6, dormant_neuron_gate):** L6 dormant MLP gate raw diff_dir (gain=14.00) — _Selective layer-6 NPI gate adds seven net practice pairs with nearly unchanged KL; less selective high gains violated retention._
- **Edit #7 (L7, dormant_neuron_gate):** L7 dormant MLP gate raw diff_dir (gain=12.00) — _Selective echo-question gate improves accuracy and margin with unchanged worst keeper retention._
- **Edit #8 (L8, rank1_projection):** L8.mlp raw diff_dir projection (alpha=+0.800) — _Residual reconstruction projection improves mean margin with no change in practice accuracy or retention._

## Phase-2 Branch: `frozen_sae`
**Agent Summary:** At the turn limit, retained 9 total edits (inherited L6 plus 8 downstream). Practice improved from 86/160 at the fork to 95/160, mean margin 0.1306 to 0.4881; keeper retention 0.9231 and WikiText-2 KL 0.006419. Stronger L11 redirections failed keeper retention and were not committed.
- **Edit #2 (L7, dormant_neuron_gate):** L7 dormant MLP gate read=[18209] write=-1*[18209] (gain=4.00) — _Suppression of the reconstruction-error-enriched L7 feature improves mean pair margin without losing accuracy or keeper retention._
- **Edit #3 (L8, dormant_neuron_gate):** L8 dormant MLP gate read=[6039] write=-1*[6039] (gain=5.00) — _The L8 gate targets a latent firing on 92% of wrong versus 24% of correct spans in reconstruction failures. It adds two net correct practice pairs with unchanged keeper retention._
- **Edit #4 (L9, dormant_neuron_gate):** L9 dormant MLP gate read=[19060] write=+1*[19060] (gain=4.00) — _Amplifying a good-span-enriched L9 direction gave three net practice wins with negligible change to mean margin and KL._
- **Edit #5 (L11, rank1_projection):** L11.attn SAE proj #12414 (alpha=+0.120) — _Small L11 attention amplification improves both accuracy and mean margin substantially relative to the fork, with keeper retention preserved; stronger amplification failed retention._
- **Edit #6 (L7, rank1_projection):** L7.mlp SAE proj #2716 (alpha=+0.650) — _Amplification of the negative-evaluation feature, stronger on grammatical NPI spans, increases practice accuracy and margin within both collateral limits._
- **Edit #7 (L8, rank1_projection):** L8.mlp SAE redirect #19034->#9603 (alpha=+0.400) — _Redirecting the wrong-span direction toward a last-token grammatical correlate improves mean margin at unchanged practice accuracy, with no added KL cost._
- **Edit #8 (L9, rank1_projection):** L9.mlp SAE proj #23252 (alpha=+0.650) — _L9 latent 23252 discriminates grammatical reconstruction endings. Its MLP amplification adds a net correct pair with unchanged keeper retention and low incremental KL._
- **Edit #9 (L10, rank1_projection):** L10.mlp SAE proj #1838 (alpha=-0.400) — _Modest suppression of a wrong-ending-enriched L10 feature raises mean margin with unchanged accuracy and keeper retention._

## Phase-2 Branch: `patched_sae`
**Agent Summary:** Reached the turn limit with six new guard-passing edits across L7–L11 (seven cumulative). Practice increased from 86/160 at the fork to 91/160, with gains in all four subsets, mean margin 0.1306 to 0.2381, keeper retention 0.9231, and WikiText-2 KL 0.004996. Submit for held-out evaluation.
- **Edit #2 (L8, rank1_projection):** L8.mlp SAE proj #3118 (alpha=+0.600) — _L8 MLP amplification of 3118, enriched on grammatical echo-question spans, improved both accuracy and margin at unchanged keeper retention._
- **Edit #3 (L9, rank1_projection):** L9.mlp SAE proj #1863 (alpha=-0.800) — _Dampening 1863, a direction enriched on bad reconstruction endings, gave a positive practice accuracy and margin delta with low KL._
- **Edit #4 (L7, dormant_neuron_gate):** L7 dormant MLP gate read=[20567] write=+1*[2716] (gain=6.00) — _Conditional amplification of 2716 keyed to the NPI grammatical-span detector 20567 improved mean margin by 0.037 and accuracy by one pair, unlike the unconditional projection._
- **Edit #5 (L9, rank1_projection):** L9.mlp SAE proj #15396 (alpha=+0.650) — _Amplify the adjective direction present on eight of twelve grammatical tough/raising spans and none of the bad spans; increases mean margin without reducing accuracy or keeper retention._
- **Edit #6 (L10, dormant_neuron_gate):** L10 dormant MLP gate read=[7216, 23534] write=+1*[7216] (gain=4.00) — _The conditional verb-direction injection outperformed suppression in a sign-controlled comparison, increasing accuracy and margin with negligible added KL._
- **Edit #7 (L11, rank1_projection):** L11.attn SAE redirect #13219->#16691 (alpha=+0.120) — _Small L11 attention redirection from the proper-name direction to the pronoun/verb direction improved accuracy by one pair while passing keeper and KL guards; the stronger redirection failed retention._

**Local Subspace SAE Patching Logs:**
- After Edit #1 (L6) -> Patched L7 SAE (0.1302% latents): MSE `924705.06` -> `765947.19`
- After Edit #1 (L6) -> Patched L8 SAE (0.1302% latents): MSE `869709.75` -> `643981.19`
- After Edit #1 (L6) -> Patched L9 SAE (0.1302% latents): MSE `763568.38` -> `521379.44`
- After Edit #1 (L6) -> Patched L10 SAE (0.1302% latents): MSE `597371.62` -> `370178.88`
- After Edit #1 (L6) -> Patched L11 SAE (0.1302% latents): MSE `1032556.00` -> `667104.81`
- After Edit #2 (L8) -> Patched L9 SAE (0.1302% latents): MSE `527257.56` -> `339282.78`
- After Edit #2 (L8) -> Patched L10 SAE (0.1302% latents): MSE `374210.66` -> `219460.72`
- After Edit #2 (L8) -> Patched L11 SAE (0.1302% latents): MSE `671315.38` -> `417713.59`
- After Edit #3 (L9) -> Patched L10 SAE (0.1302% latents): MSE `216227.41` -> `189942.41`
- After Edit #3 (L9) -> Patched L11 SAE (0.1302% latents): MSE `412927.56` -> `335207.19`
- After Edit #4 (L7) -> Patched L8 SAE (0.1302% latents): MSE `643775.19` -> `446379.12`
- After Edit #4 (L7) -> Patched L9 SAE (0.1302% latents): MSE `339051.41` -> `188490.50`
- After Edit #4 (L7) -> Patched L10 SAE (0.1302% latents): MSE `189919.53` -> `103585.65`
- After Edit #4 (L7) -> Patched L11 SAE (0.1302% latents): MSE `335090.44` -> `225249.20`
- After Edit #5 (L9) -> Patched L10 SAE (0.1302% latents): MSE `106432.73` -> `83996.65`
- After Edit #5 (L9) -> Patched L11 SAE (0.1302% latents): MSE `229731.70` -> `208828.91`
- After Edit #6 (L10) -> Patched L11 SAE (0.1302% latents): MSE `208118.28` -> `146525.05`
