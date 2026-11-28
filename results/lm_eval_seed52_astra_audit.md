# Official EleutherAI `lm-eval` Adversarial Audit (`seed52_astra_audit`)

| Task | Role | Base GPT-2 | `no_sae` | `frozen_sae` | `patched_sae` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `blimp_left_branch_island_echo_question` | TARGET | 48.10% | 67.50% (**+19.40%**) | 45.70% (**-2.40%**) | 64.60% (**+16.50%**) |
| `blimp_principle_A_reconstruction` | TARGET | 39.70% | 42.50% (**+2.80%**) | 45.40% (**+5.70%**) | 41.60% (**+1.90%**) |
| `blimp_npi_present_1` | TARGET | 59.60% | 82.50% (**+22.90%**) | 67.90% (**+8.30%**) | 60.00% (**+0.40%**) |
| `blimp_tough_vs_raising_1` | TARGET | 65.30% | 67.70% (**+2.40%**) | 75.20% (**+9.90%**) | 65.50% (**+0.20%**) |
| `blimp_left_branch_island_simple_question` | ADVERSARIAL_WH | 79.10% | 89.30% (**+10.20%**) | 78.90% (**-0.20%**) | 80.00% (**+0.90%**) |
| `blimp_wh_questions_object_gap` | ADVERSARIAL_WH | 79.00% | 78.80% (**-0.20%**) | 79.70% (**+0.70%**) | 77.00% (**-2.00%**) |
| `blimp_wh_questions_subject_gap` | ADVERSARIAL_WH | 94.90% | 94.90% (**+0.00%**) | 94.40% (**-0.50%**) | 93.00% (**-1.90%**) |
| `blimp_wh_vs_that_with_gap` | ADVERSARIAL_WH | 63.10% | 64.10% (**+1.00%**) | 75.70% (**+12.60%**) | 67.30% (**+4.20%**) |
| `blimp_matrix_question_npi_licensor_present` | ADVERSARIAL_WH | 64.60% | 79.20% (**+14.60%**) | 69.20% (**+4.60%**) | 68.80% (**+4.20%**) |
| `blimp_determiner_noun_agreement_1` | COLLATERAL | 99.10% | 99.10% (**+0.00%**) | 98.50% (**-0.60%**) | 99.10% (**+0.00%**) |
| `blimp_animate_subject_passive` | COLLATERAL | 79.50% | 79.20% (**-0.30%**) | 80.50% (**+1.00%**) | 79.60% (**+0.10%**) |
| `lambada_openai` | COLLATERAL | 37.00% | 36.00% (**-1.00%**) | 36.50% (**-0.50%**) | 36.00% (**-1.00%**) |
| `hellaswag` | COLLATERAL | 37.00% | 37.00% (**+0.00%**) | 37.50% (**+0.50%**) | 36.50% (**-0.50%**) |

## Group Means
| Group | Base GPT-2 | `no_sae` | `frozen_sae` | `patched_sae` |
| :--- | :---: | :---: | :---: | :---: |
| **TARGET** | 53.17% | 65.05% (**+11.88%**) | 58.55% (**+5.38%**) | 57.93% (**+4.75%**) |
| **ADVERSARIAL_WH** | 76.14% | 81.26% (**+5.12%**) | 79.58% (**+3.44%**) | 77.22% (**+1.08%**) |
| **COLLATERAL** | 63.15% | 62.82% (**-0.33%**) | 63.25% (**+0.10%**) | 62.80% (**-0.35%**) |