# Official EleutherAI `lm-eval` Adversarial Audit (`seed54_astra_strict_sae_audit`)

| Task | Role | Base GPT-2 | `no_sae` | `frozen_sae` | `patched_sae` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `blimp_left_branch_island_echo_question` | TARGET | 48.10% | 71.50% (**+23.40%**) | 83.20% (**+35.10%**) | 76.80% (**+28.70%**) |
| `blimp_principle_A_reconstruction` | TARGET | 39.70% | 40.80% (**+1.10%**) | 49.30% (**+9.60%**) | 48.90% (**+9.20%**) |
| `blimp_npi_present_1` | TARGET | 59.60% | 67.50% (**+7.90%**) | 66.60% (**+7.00%**) | 77.60% (**+18.00%**) |
| `blimp_tough_vs_raising_1` | TARGET | 65.30% | 70.50% (**+5.20%**) | 72.60% (**+7.30%**) | 76.00% (**+10.70%**) |
| `blimp_left_branch_island_simple_question` | ADVERSARIAL_WH | 79.10% | 71.70% (**-7.40%**) | 88.00% (**+8.90%**) | 75.90% (**-3.20%**) |
| `blimp_wh_questions_object_gap` | ADVERSARIAL_WH | 79.00% | 71.10% (**-7.90%**) | 75.30% (**-3.70%**) | 74.90% (**-4.10%**) |
| `blimp_wh_questions_subject_gap` | ADVERSARIAL_WH | 94.90% | 90.40% (**-4.50%**) | 90.40% (**-4.50%**) | 90.10% (**-4.80%**) |
| `blimp_wh_vs_that_with_gap` | ADVERSARIAL_WH | 63.10% | 66.40% (**+3.30%**) | 71.70% (**+8.60%**) | 68.30% (**+5.20%**) |
| `blimp_matrix_question_npi_licensor_present` | ADVERSARIAL_WH | 64.60% | 54.90% (**-9.70%**) | 79.40% (**+14.80%**) | 62.10% (**-2.50%**) |
| `blimp_determiner_noun_agreement_1` | COLLATERAL | 99.10% | 98.90% (**-0.20%**) | 98.80% (**-0.30%**) | 98.80% (**-0.30%**) |
| `blimp_animate_subject_passive` | COLLATERAL | 79.50% | 78.70% (**-0.80%**) | 78.20% (**-1.30%**) | 78.70% (**-0.80%**) |
| `lambada_openai` | COLLATERAL | 37.00% | 36.50% (**-0.50%**) | 34.50% (**-2.50%**) | 35.00% (**-2.00%**) |
| `hellaswag` | COLLATERAL | 37.00% | 37.00% (**+0.00%**) | 38.00% (**+1.00%**) | 40.00% (**+3.00%**) |

## Group Means
| Group | Base GPT-2 | `no_sae` | `frozen_sae` | `patched_sae` |
| :--- | :---: | :---: | :---: | :---: |
| **TARGET** | 53.17% | 62.58% (**+9.40%**) | 67.93% (**+14.75%**) | 69.83% (**+16.65%**) |
| **ADVERSARIAL_WH** | 76.14% | 70.90% (**-5.24%**) | 80.96% (**+4.82%**) | 74.26% (**-1.88%**) |
| **COLLATERAL** | 63.15% | 62.78% (**-0.38%**) | 62.38% (**-0.78%**) | 63.12% (**-0.03%**) |