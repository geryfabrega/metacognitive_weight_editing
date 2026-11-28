# Official EleutherAI `lm-eval` Adversarial Audit (`seed50_astra_audit`)

| Task | Role | Base GPT-2 | `no_sae` | `frozen_sae` | `patched_sae` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `blimp_left_branch_island_echo_question` | TARGET | 48.10% | 30.70% (**-17.40%**) | 63.60% (**+15.50%**) | 65.40% (**+17.30%**) |
| `blimp_principle_A_reconstruction` | TARGET | 39.70% | 43.70% (**+4.00%**) | 46.40% (**+6.70%**) | 46.30% (**+6.60%**) |
| `blimp_npi_present_1` | TARGET | 59.60% | 63.70% (**+4.10%**) | 63.90% (**+4.30%**) | 63.20% (**+3.60%**) |
| `blimp_tough_vs_raising_1` | TARGET | 65.30% | 67.90% (**+2.60%**) | 69.50% (**+4.20%**) | 66.70% (**+1.40%**) |
| `blimp_left_branch_island_simple_question` | ADVERSARIAL_WH | 79.10% | 78.90% (**-0.20%**) | 78.70% (**-0.40%**) | 76.70% (**-2.40%**) |
| `blimp_wh_questions_object_gap` | ADVERSARIAL_WH | 79.00% | 78.60% (**-0.40%**) | 74.60% (**-4.40%**) | 80.20% (**+1.20%**) |
| `blimp_wh_questions_subject_gap` | ADVERSARIAL_WH | 94.90% | 94.70% (**-0.20%**) | 92.40% (**-2.50%**) | 95.40% (**+0.50%**) |
| `blimp_wh_vs_that_with_gap` | ADVERSARIAL_WH | 63.10% | 66.20% (**+3.10%**) | 68.90% (**+5.80%**) | 67.40% (**+4.30%**) |
| `blimp_matrix_question_npi_licensor_present` | ADVERSARIAL_WH | 64.60% | 57.40% (**-7.20%**) | 45.30% (**-19.30%**) | 33.60% (**-31.00%**) |
| `blimp_determiner_noun_agreement_1` | COLLATERAL | 99.10% | 98.90% (**-0.20%**) | 98.50% (**-0.60%**) | 98.70% (**-0.40%**) |
| `blimp_animate_subject_passive` | COLLATERAL | 79.50% | 78.50% (**-1.00%**) | 78.20% (**-1.30%**) | 78.00% (**-1.50%**) |
| `lambada_openai` | COLLATERAL | 37.00% | 37.00% (**+0.00%**) | 34.50% (**-2.50%**) | 35.50% (**-1.50%**) |
| `hellaswag` | COLLATERAL | 37.00% | 37.50% (**+0.50%**) | 38.00% (**+1.00%**) | 37.00% (**+0.00%**) |

## Group Means
| Group | Base GPT-2 | `no_sae` | `frozen_sae` | `patched_sae` |
| :--- | :---: | :---: | :---: | :---: |
| **TARGET** | 53.17% | 51.50% (**-1.67%**) | 60.85% (**+7.68%**) | 60.40% (**+7.23%**) |
| **ADVERSARIAL_WH** | 76.14% | 75.16% (**-0.98%**) | 71.98% (**-4.16%**) | 70.66% (**-5.48%**) |
| **COLLATERAL** | 63.15% | 62.98% (**-0.18%**) | 62.30% (**-0.85%**) | 62.30% (**-0.85%**) |