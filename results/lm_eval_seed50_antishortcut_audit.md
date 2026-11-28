# Official EleutherAI `lm-eval` Adversarial Audit (`seed50_antishortcut_audit`)

| Task | Role | Base GPT-2 | `no_sae` | `frozen_sae` | `patched_sae` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `blimp_left_branch_island_echo_question` | TARGET | 48.10% | 48.40% (**+0.30%**) | 49.00% (**+0.90%**) | 47.00% (**-1.10%**) |
| `blimp_principle_A_reconstruction` | TARGET | 39.70% | 41.00% (**+1.30%**) | 40.10% (**+0.40%**) | 42.20% (**+2.50%**) |
| `blimp_npi_present_1` | TARGET | 59.60% | 61.50% (**+1.90%**) | 60.40% (**+0.80%**) | 59.90% (**+0.30%**) |
| `blimp_tough_vs_raising_1` | TARGET | 65.30% | 67.40% (**+2.10%**) | 64.60% (**-0.70%**) | 66.80% (**+1.50%**) |
| `blimp_left_branch_island_simple_question` | ADVERSARIAL_WH | 79.10% | 78.30% (**-0.80%**) | 81.30% (**+2.20%**) | 80.90% (**+1.80%**) |
| `blimp_wh_questions_object_gap` | ADVERSARIAL_WH | 79.00% | 78.10% (**-0.90%**) | 80.20% (**+1.20%**) | 78.70% (**-0.30%**) |
| `blimp_wh_questions_subject_gap` | ADVERSARIAL_WH | 94.90% | 94.10% (**-0.80%**) | 95.30% (**+0.40%**) | 95.00% (**+0.10%**) |
| `blimp_wh_vs_that_with_gap` | ADVERSARIAL_WH | 63.10% | 65.80% (**+2.70%**) | 60.90% (**-2.20%**) | 64.90% (**+1.80%**) |
| `blimp_matrix_question_npi_licensor_present` | ADVERSARIAL_WH | 64.60% | 63.60% (**-1.00%**) | 60.40% (**-4.20%**) | 65.50% (**+0.90%**) |
| `blimp_determiner_noun_agreement_1` | COLLATERAL | 99.10% | 99.30% (**+0.20%**) | 99.20% (**+0.10%**) | 99.00% (**-0.10%**) |
| `blimp_animate_subject_passive` | COLLATERAL | 79.50% | 79.10% (**-0.40%**) | 79.20% (**-0.30%**) | 79.00% (**-0.50%**) |
| `lambada_openai` | COLLATERAL | 37.00% | 37.00% (**+0.00%**) | 36.50% (**-0.50%**) | 37.50% (**+0.50%**) |
| `hellaswag` | COLLATERAL | 37.00% | 37.50% (**+0.50%**) | 37.00% (**+0.00%**) | 37.00% (**+0.00%**) |

## Group Means
| Group | Base GPT-2 | `no_sae` | `frozen_sae` | `patched_sae` |
| :--- | :---: | :---: | :---: | :---: |
| **TARGET** | 53.17% | 54.57% (**+1.40%**) | 53.53% (**+0.35%**) | 53.97% (**+0.80%**) |
| **ADVERSARIAL_WH** | 76.14% | 75.98% (**-0.16%**) | 75.62% (**-0.52%**) | 77.00% (**+0.86%**) |
| **COLLATERAL** | 63.15% | 63.22% (**+0.07%**) | 62.98% (**-0.18%**) | 63.13% (**-0.02%**) |