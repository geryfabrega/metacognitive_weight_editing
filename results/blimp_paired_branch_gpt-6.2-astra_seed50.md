# BLIMP Paired-Branch Controlled Ablation (`gpt-6.2-astra`, seed=50)

**Shared SAE Edit #1 (L6, `dormant_neuron_gate`):** L6 dormant MLP gate read=[23227, 21264] write=-1*[23227] (gain=8.00)
- Held-Out Base -> Edit #1: `0.4083` -> `0.4167` (`+0.0084`), Margin `-0.8910` -> `-0.6663` (`+0.2247`)

| Arm | Base Held-Out | Final Held-Out | **Total Δ** | **Phase-2 Δ (vs Edit #1)** | Margin Δ | Keeper | WT2 PPL | WT2 KL | Total Edits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_sae` *(baseline)* | 0.4083 | 0.4792 | **+0.0709** | — | +0.9218 | 94.3% | 54.02 | 0.04709 | 10 |
| `frozen_sae` | 0.4083 | 0.4583 | **+0.0500** | **+0.0416** | +0.7432 | 91.4% | 51.47 | 0.01389 | 9 |
| `patched_sae` | 0.4083 | 0.4958 | **+0.0875** | **+0.0791** | +0.9353 | 91.4% | 51.43 | 0.00953 | 10 |

## Baseline Arm: `no_sae`
**Agent Summary:** Committed 10 no-SAE rank-one edits across layers 6–11 within the turn budget. Practice accuracy rose from 81/160 to 99/160, with the largest improvement on left-branch island echo questions. Final practice keeper retention was 0.9091, WikiText-2 KL 0.04709, and perplexity 54.0206 versus 51.0362 initially.
- **Edit #1 (L6, rank1_projection):** L6.attn raw diff_dir projection (alpha=-0.200) — _Small layer-6 attention projection gains one practice pair with negligible KL._
- **Edit #2 (L7, rank1_projection):** L7.mlp raw diff_dir projection (alpha=+0.800) — _Increases grammatical-pair mean margin without losing practice accuracy or keeper retention._
- **Edit #3 (L8, rank1_projection):** L8.mlp raw diff_dir projection (alpha=-0.800) — _Last-token residual projection improves mean margin at essentially unchanged KL._
- **Edit #4 (L9, rank1_projection):** L9.attn raw diff_dir projection (alpha=+0.800) — _Principle A attention projection corrects two additional practice pairs with improved mean margin._
- **Edit #5 (L10, rank1_projection):** L10.attn raw diff_dir projection (alpha=+0.800) — _Attention edit improves accuracy and margin while keeping KL at 0.0051._
- **Edit #6 (L11, rank1_projection):** L11.attn raw diff_dir projection (alpha=-0.120) — _Scaled-down layer-11 attention edit gains seven correct practice pairs while passing both collateral checks._
- **Edit #7 (L6, rank1_projection):** L6.attn raw diff_dir projection (alpha=-0.600) — _Corrects one more pair with essentially unchanged collateral._
- **Edit #8 (L7, rank1_projection):** L7.mlp raw diff_dir projection (alpha=+0.700) — _NPI-derived MLP projection improves mean margin and slightly lowers cumulative KL._
- **Edit #9 (L10, rank1_projection):** L10.mlp raw diff_dir projection (alpha=+0.800) — _Layer-10 NPI projection gains four correct pairs and improves keeper retention to 95.45%._
- **Edit #10 (L11, rank1_projection):** L11.attn raw diff_dir projection (alpha=-0.060) — _Final small attention adjustment gains two more pairs and improves mean margin within both sandbox limits._

## Phase-2 Branch: `frozen_sae`
**Agent Summary:** At the turn limit, 8 downstream edits across L7–L11 plus the inherited L6 gate raised practice accuracy from 85/160 at the fork to 96/160, with improvement in every target subset. The small L11 attention redirect contributed four net pairs. Final practice keeper retention was 0.9565 and WikiText-2 KL 0.013886; all committed edits passed sandbox guards and downstream SAEs remained frozen.
- **Edit #2 (L7, rank1_projection):** L7.mlp SAE proj #19164 (alpha=-0.750) — _Modest L7 damping of 19164 improves the echo-question-targeted sweep by one net practice pair, without the keeper losses of stronger gates._
- **Edit #3 (L8, dormant_neuron_gate):** L8 dormant MLP gate read=[22110] write=+1*[22110, 21459] (gain=5.00) — _22110 was inactive on bad reconstruction spans and active on most good ones; reinforcing the associated directions increases mean margin 0.122 without additional keeper loss._
- **Edit #4 (L10, rank1_projection):** L10.mlp SAE proj #15508 (alpha=-0.900) — _The sign comparison favored damping L10 MLP output along 15508: two net pairs gained, better mean margin and unchanged keeper retention._
- **Edit #5 (L9, dormant_neuron_gate):** L9 dormant MLP gate read=[22703] write=+1*[2531, 13159] (gain=8.00) — _Read the NPI-separating negation latent and write the two good-associated NPI directions. This improved mean margin and net accuracy at unchanged keeper retention._
- **Edit #6 (L10, dormant_neuron_gate):** L10 dormant MLP gate read=[23349, 10662] write=+1*[11939] (gain=6.00) — _The L10 gate improved both retention and mean margin while changing net accuracy by one pair, with only 0.000025 additional KL._
- **Edit #7 (L11, rank1_projection):** L11.attn SAE redirect #1011->#10312 (alpha=-0.095) — _Smaller L11 attention update retained the four-pair gain of the larger negative redirection, with higher retention and substantially lower KL._
- **Edit #8 (L7, dormant_neuron_gate):** L7 dormant MLP gate read=[11434, 19164] write=-1*[19164] (gain=5.00) — _A higher-threshold gate conditioned on the two specific What-is latents improved margin by 0.1015 while retaining 95.65% on the keeper metric._
- **Edit #9 (L8, rank1_projection):** L8.mlp SAE proj #9591 (alpha=+0.650) — _The positive L8 MLP projection gained one net pair where suppression lost two; retention was unchanged and cumulative KL remained below 0.014._

## Phase-2 Branch: `patched_sae`
**Agent Summary:** At the turn limit, 9 downstream edits (6 projections/redirects and 3 gates) were added across layers 7–11 to the inherited L6 gate. Practice accuracy rose from 85/160 at the fork to 99/160, with most gains on echo questions and Principle A. Final practice keeper retention 0.9545, WikiText-2 KL 0.009534. The largest gain was six echo-question pairs from the final conditional L7 gate.
- **Edit #2 (L7, rank1_projection):** L7.mlp SAE proj #11434 (alpha=-0.700) — _Damp the What-is-associated L7 MLP direction; the projection improves practice margin and accuracy without the sibling-question losses seen with the gates._
- **Edit #3 (L8, rank1_projection):** L8.mlp SAE proj #11131 (alpha=+0.700) — _Amplifying L8 feature 11131, enriched on grammatical NPI spans, improves mean margin without sacrificing any keeper successes._
- **Edit #4 (L9, rank1_projection):** L9.mlp SAE proj #15396 (alpha=+0.700) — _Amplifying the L9 adjective direction that distinguishes grammatical tough/raising pairs gains one practice pair with full keeper retention._
- **Edit #5 (L10, rank1_projection):** L10.attn SAE redirect #21292->#7759 (alpha=+0.700) — _Redirect between two L10 attention question directions with opposite enrichment on echo-question endings. Margin improves without losing any keeper successes._
- **Edit #6 (L11, rank1_projection):** L11.attn SAE proj #16691 (alpha=-0.220) — _A small damping rather than amplification of the L11 attention pronoun/verb direction improved the measured margin by 0.1394 and accuracy by one pair within both guards._
- **Edit #7 (L7, dormant_neuron_gate):** L7 dormant MLP gate read=[11915, 4428] write=+1*[11915] (gain=6.00) — _The L7 gate conditionally reinforces a direction found on grammatical reconstruction spans, adding a correct pair and 0.0909 mean margin without further keeper loss._
- **Edit #8 (L8, dormant_neuron_gate):** L8 dormant MLP gate read=[15298, 19460] write=-1*[19460] (gain=6.00) — _Conditionally damping the pronoun/copula direction with an action-question read improves three net practice pairs without further loss in keeper retention._
- **Edit #9 (L9, rank1_projection):** L9.attn SAE proj #15463 (alpha=+0.650) — _Amplifying the grammatical-span-associated L9 sentence-ending attention direction improves both pair accuracy and margin with no further keeper loss._
- **Edit #10 (L7, dormant_neuron_gate):** L7 dormant MLP gate read=[11434, 19164, 23286] write=-1*[19164] (gain=6.00) — _The higher-threshold, three-feature L7 gate suppresses 19164 conditionally rather than damping all question openings. It gains six net pairs and 0.3324 margin with unchanged keeper retention._

**Local Subspace SAE Patching Logs:**
- After Edit #1 (L6) -> Patched L7 SAE (0.1302% latents): MSE `1047302.69` -> `880648.12`
- After Edit #1 (L6) -> Patched L8 SAE (0.1302% latents): MSE `987904.00` -> `731903.88`
- After Edit #1 (L6) -> Patched L9 SAE (0.1302% latents): MSE `868372.69` -> `584857.81`
- After Edit #1 (L6) -> Patched L10 SAE (0.1302% latents): MSE `697134.25` -> `436481.56`
- After Edit #1 (L6) -> Patched L11 SAE (0.1302% latents): MSE `1200694.75` -> `773298.94`
- After Edit #2 (L7) -> Patched L8 SAE (0.1302% latents): MSE `726614.06` -> `494255.03`
- After Edit #2 (L7) -> Patched L9 SAE (0.1302% latents): MSE `580778.12` -> `351917.28`
- After Edit #2 (L7) -> Patched L10 SAE (0.1302% latents): MSE `432804.06` -> `242281.59`
- After Edit #2 (L7) -> Patched L11 SAE (0.1302% latents): MSE `768259.75` -> `470067.47`
- After Edit #3 (L8) -> Patched L9 SAE (0.1302% latents): MSE `346410.28` -> `184443.03`
- After Edit #3 (L8) -> Patched L10 SAE (0.1302% latents): MSE `236906.56` -> `110243.42`
- After Edit #3 (L8) -> Patched L11 SAE (0.1302% latents): MSE `461926.06` -> `258824.47`
- After Edit #4 (L9) -> Patched L10 SAE (0.1302% latents): MSE `113489.61` -> `77271.99`
- After Edit #4 (L9) -> Patched L11 SAE (0.1302% latents): MSE `264499.19` -> `160169.16`
- After Edit #5 (L10) -> Patched L11 SAE (0.1302% latents): MSE `157630.72` -> `41047.68`
- After Edit #7 (L7) -> Patched L8 SAE (0.1302% latents): MSE `492914.34` -> `353751.66`
- After Edit #7 (L7) -> Patched L9 SAE (0.1302% latents): MSE `184054.16` -> `57987.38`
- After Edit #7 (L7) -> Patched L10 SAE (0.1302% latents): MSE `77128.29` -> `60851.60`
- After Edit #7 (L7) -> Patched L11 SAE (0.1302% latents): MSE `41083.37` -> `19069.71`
- After Edit #8 (L8) -> Patched L9 SAE (0.1302% latents): MSE `59123.95` -> `14248.25`
- After Edit #8 (L8) -> Patched L10 SAE (0.1302% latents): MSE `62218.22` -> `53551.74`
- After Edit #8 (L8) -> Patched L11 SAE (0.1302% latents): MSE `18853.82` -> `12204.01`
- After Edit #9 (L9) -> Patched L10 SAE (0.1302% latents): MSE `52450.61` -> `19004.31`
- After Edit #9 (L9) -> Patched L11 SAE (0.1302% latents): MSE `12629.44` -> `9666.89`
- After Edit #10 (L7) -> Patched L8 SAE (0.1302% latents): MSE `401132.72` -> `235339.36`
- After Edit #10 (L7) -> Patched L9 SAE (0.1302% latents): MSE `20902.15` -> `10316.99`
- After Edit #10 (L7) -> Patched L10 SAE (0.1302% latents): MSE `26575.60` -> `14755.66`
- After Edit #10 (L7) -> Patched L11 SAE (0.1302% latents): MSE `17536.73` -> `9721.15`
