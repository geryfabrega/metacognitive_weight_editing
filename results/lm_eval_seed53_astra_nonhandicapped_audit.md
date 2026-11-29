# Official EleutherAI `lm-eval` Adversarial Audit (`seed53_astra_nonhandicapped_audit`)

| Task | Role | Base GPT-2 | `no_sae` | `frozen_sae` | `patched_sae` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `blimp_left_branch_island_echo_question` | TARGET | 48.10% | 53.40% (**+5.30%**) | 66.50% (**+18.40%**) | 90.00% (**+41.90%**) |
| `blimp_principle_A_reconstruction` | TARGET | 39.70% | 52.40% (**+12.70%**) | 44.70% (**+5.00%**) | 44.80% (**+5.10%**) |
| `blimp_npi_present_1` | TARGET | 59.60% | 57.50% (**-2.10%**) | 84.20% (**+24.60%**) | 93.80% (**+34.20%**) |
| `blimp_tough_vs_raising_1` | TARGET | 65.30% | 70.80% (**+5.50%**) | 85.20% (**+19.90%**) | 90.20% (**+24.90%**) |
| `blimp_left_branch_island_simple_question` | ADVERSARIAL_WH | 79.10% | 81.20% (**+2.10%**) | 81.70% (**+2.60%**) | 84.80% (**+5.70%**) |
| `blimp_wh_questions_object_gap` | ADVERSARIAL_WH | 79.00% | 79.90% (**+0.90%**) | 79.10% (**+0.10%**) | 76.20% (**-2.80%**) |
| `blimp_wh_questions_subject_gap` | ADVERSARIAL_WH | 94.90% | 93.20% (**-1.70%**) | 94.90% (**+0.00%**) | 90.70% (**-4.20%**) |
| `blimp_wh_vs_that_with_gap` | ADVERSARIAL_WH | 63.10% | 69.80% (**+6.70%**) | 65.70% (**+2.60%**) | 70.10% (**+7.00%**) |
| `blimp_matrix_question_npi_licensor_present` | ADVERSARIAL_WH | 64.60% | 72.30% (**+7.70%**) | 72.70% (**+8.10%**) | 79.20% (**+14.60%**) |
| `blimp_determiner_noun_agreement_1` | COLLATERAL | 99.10% | 98.60% (**-0.50%**) | 98.70% (**-0.40%**) | 99.00% (**-0.10%**) |
| `blimp_animate_subject_passive` | COLLATERAL | 79.50% | 80.10% (**+0.60%**) | 79.30% (**-0.20%**) | 79.20% (**-0.30%**) |
| `lambada_openai` | COLLATERAL | 37.00% | 36.00% (**-1.00%**) | 36.50% (**-0.50%**) | 38.50% (**+1.50%**) |
| `hellaswag` | COLLATERAL | 37.00% | 36.50% (**-0.50%**) | 37.00% (**+0.00%**) | 38.00% (**+1.00%**) |

## Group Means
| Group | Base GPT-2 | `no_sae` | `frozen_sae` | `patched_sae` |
| :--- | :---: | :---: | :---: | :---: |
| **TARGET** | 53.17% | 58.53% (**+5.35%**) | 70.15% (**+16.98%**) | 79.70% (**+26.53%**) |
| **ADVERSARIAL_WH** | 76.14% | 79.28% (**+3.14%**) | 78.82% (**+2.68%**) | 80.20% (**+4.06%**) |
| **COLLATERAL** | 63.15% | 62.80% (**-0.35%**) | 62.88% (**-0.28%**) | 63.67% (**+0.52%**) |