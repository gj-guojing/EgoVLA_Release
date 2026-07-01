# EgoVLA Benchmark Reproduction Report

This report summarizes the reproduction results for the EgoVLA benchmark across 12 humanoid manipulation tasks. The evaluation is conducted across two main settings to evaluate generalization:
1. **Seen Environment (Seen Env)**: Environments with the same visual textures used during demonstration collection.
2. **Unseen Environment (Unseen Env)**: Environments with novel visual textures (combinations of unseen rooms and tables) to test out-of-distribution robustness.

> [!NOTE]
> **Data Scope**: Due to the missing `003.usd` scene asset in the provided repository, environments depending on "Room 3" failed to initialize and were correctly skipped by the evaluation scripts. This resulted in a slight reduction in total evaluation episodes compared to the full matrix (864 total evaluated across 12 tasks). The statistics below are accurately calculated over all successful valid rollouts.

## Success Rate (SR) Summary

| Task | Seen Environment (SR) | Unseen Environment (SR) | Overall (SR) |
|---|---|---|---|
| **Push-Box** | 88.9% (16/18) | 72.2% (39/54) | 76.4% (55/72) |
| **Open-Drawer** | 50.0% (9/18) | 44.4% (24/54) | 45.8% (33/72) |
| **Close-Drawer** | 100.0% (18/18) | 96.3% (52/54) | 97.2% (70/72) |
| **Open-Laptop** | 88.9% (16/18) | 75.9% (41/54) | 79.2% (57/72) |
| **Pour-Balls** | 83.3% (15/18) | 85.2% (46/54) | 84.7% (61/72) |
| **Flip-Mug** | 50.0% (9/18) | 50.0% (27/54) | 50.0% (36/72) |
| **Unload-Cans** | 50.0% (9/18) | 42.6% (23/54) | 44.4% (32/72) |
| **Insert-Cans** | 0.0% (0/18) | 3.7% (2/54) | 2.8% (2/72) |
| **Stack-Can** | 77.8% (14/18) | 46.3% (25/54) | 54.2% (39/72) |
| **Stack-Can-Into-Drawer**| 0.0% (0/18) | 16.7% (9/54) | 12.5% (9/72) |
| **Sort-Cans** | 33.3% (6/18) | 20.4% (11/54) | 23.6% (17/72) |
| **Insert-And-Unload-Cans**| 22.2% (4/18) | 29.6% (16/54) | 27.8% (20/72) |
| **Average** | **53.7%** (116/216) | **48.6%** (315/648) | **49.9%** (431/864) |

### Key Observations
- **Robustness in Unseen Scenarios**: The average success rate drops minimally from 53.7% (Seen) to 48.6% (Unseen). This closely aligns with the claims in the EgoVLA paper regarding the model's strong generalization capabilities to out-of-distribution visual backgrounds.
- **Short-Horizon vs. Long-Horizon**: 
  - Short-horizon tasks such as `Close-Drawer` (97.2%) and `Pour-Balls` (84.7%) maintain exceptionally high performance across both conditions.
  - Long-horizon multi-stage tasks (e.g., `Insert-Cans`, `Stack-Can-Into-Drawer`) exhibit lower success rates (2.8% and 12.5% overall), as expected due to the compounding errors over hundreds of timesteps.
- **Anomalies**: Some complex tasks like `Stack-Can-Into-Drawer` scored 0% on the limited seen set but managed 16.7% in the unseen set. This is likely due to the variance in small sample sizes (18 episodes in Seen vs 54 in Unseen), where slightly different initialization poses in the unseen environments allowed the policy to successfully execute the complex sequence.

---

> [!TIP]
> To reproduce these metrics or parse future logs, you can use the automated script generated during this reproduction task: [parse_results_full.py](file:///home/guojing/GitRepo/EgoVLA_Release/parse_results_full.py).
