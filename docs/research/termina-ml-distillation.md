# Termina Multi-Agent Swarm Attribution: 5-Family Teacher → 100× Distilled Student & OOD Stress Audit

**Code:** `experiments/termina_ml_distillation/` (`run_benchmark.py`, `stress_test.py`)
**Tests:** `tests/test_termina_ml_distillation.py`
**Dataset:** `runs/data/termina/incidents.sqlite` (91,320 real-world records, 154 venues, 7,443 actors, 16,075 edges)

## Overview

We evaluate whether supervised multi-modal ML can accurately attribute real-world AI agent swarm campaigns in the Termina incident corpus (`NONE`, `swarm-retrieval`, `swarm-cohort`, `xinzhai-2026-07`, `other`) without triggering the 100% benign false-positive failure observed in structural graph heuristics ([collusion-detector-false-positives.md](collusion-detector-false-positives.md)), then compress the resulting 1.40M-parameter 5-family ensemble by **>100×** in both complexity and runtime via teacher knowledge distillation — and ruthlessly stress-test both stages under spatial OOD, temporal drift, zero-actor overlap, unseen pure-organic venues, and adaptive evasion attacks.

## Anti-Leakage Protocol

- **Dropped post-hoc analyst columns:** `campaign_basis`, `cluster_id`, `cluster_basis`, `population_id`, `population_basis`, `incident_id`, `content_kind`, `source`, `source_ref`, `collection_id`, `actor.kind`, `venue.default_human`, `phase`.
- **Observable runtime fields only:** `venue_id`, `kind`, `title`, `summary`, raw `actor.name`, `ip16`, `observed_time`, `body_len`, and causal `edge` records.
- **Validation:** 5-fold Stratified GroupKFold (`seed=42`, 11,792 groups) grouped by `(venue_id, title)` for titled pages and `(venue_id, date_day)` for untitled pastes. Zero group overlap across folds; all TF-IDF IDFs, SVD bases, scalers, target encodings, temperatures, and thresholds are fit strictly inside each fold's training split.

## Stage 1 (Teacher) vs Stage 2 (≥100× Distilled Student)

- **Stage 1 Teacher:** 27,065 sparse Char(3–4)+Word(1–2) TF-IDF/one-hot features + 243 dense features (lexical morphology, 5-window temporal bursts `5s–86400s`, entity aggregations, `edge` degrees + bipartite PageRank, 48-dim randomized SVD, nested OOF Bayesian target encodings) feeding 5 base families (`SparseTFIDFLogistic`, 2nd-order Newton `HistGBDT`, `ExtraTreesBagged`, 3-block `ResidualMLP`, and `NystromMultiKernel`) + a blended Level-2 stacker (Meta-Logistic + Meta-HistGBDT + temperature scaling + nested coordinate-ascent thresholds).
- **Stage 2 Champion (`StudentB_DistilledMicroResNet32`):** Zero-regex C-speed O(N) featurization (`101.0 ms` for 91,320 rows: 32 scalars including multi-scale Fourier time and packed-int64 `dt_prev/dt_next` + 4 bounded top-K lookup tables encoded with a group-safe 3-fold inner split), distilled from Stage 1's strictly OOF teacher logits ($T=1.25, \alpha=0.85$) into a 2-layer LeakyReLU Micro-ResNet (`hidden=32`) with algebraic deployment folding (scaler $(\mu, \sigma)$, lookup tables $\text{tbl}_k W_{1,k}$, and temperature $T^*$ folded into weights).

| Model | Macro-F1 (Retain) | Weighted-F1 | Log-Loss | Bin ROC-AUC | Params | E2E (Feat+5F Train) | Model Infer (91k) | Full Infer (91k) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stage 1 Champion Stacker** | **0.9130** (100%) | 0.9223 | 0.2182 | 0.97759 | 1,404,662 | 641.79s | 6,800 ms | 14,820 ms |
| `HardLabel_MicroResNet_NoDistill` | 0.8456 (92.6%) | 0.8693 | 0.3328 | 0.96612 | 5,507 (255×) | 3.87s (166×) | 26.3 ms (258×) | 127.3 ms (116×) |
| `StudentA_DistilledLinear` | 0.8277 (90.7%) | 0.8644 | 0.3466 | 0.95880 | 2,855 (**492×**) | 4.61s (139×) | **14.0 ms (485×)** | **115.0 ms (129×)** |
| `StudentC_DistilledTinyResNet20` | 0.8647 (94.7%) | 0.8856 | 0.2900 | 0.97033 | 4,175 (336×) | **3.42s (188×)** | 19.0 ms (358×) | 120.0 ms (124×) |
| **`StudentB_DistilledMicroResNet32`** | **0.8800 (96.38%)** | **0.8936 (96.88%)** | **0.2727** | **0.97223 (99.45%)** | **5,507 (255×)** | **3.82s (168×)** | **24.4 ms (279×)** | **125.4 ms (118×)** |

- **Distillation lift (paired bootstrap, identical 5,507-param architecture):** `+0.0347` Macro-F1 (95% CI `[+0.0298, +0.0402]`) and `−0.0602` Log-Loss (95% CI `[−0.0627, −0.0577]`).
- **Remaining compression gap vs Teacher:** `−0.0331` Macro-F1 (95% CI `[−0.0388, −0.0267]`), `+0.0546` Log-Loss.

![Stage 1 vs Stage 2 Pareto and Diagnostics](figures/termina_pareto_and_diagnostics.png)

## OOD, Organic False-Positive, & Adaptive Evasion Stress Audit

Every OOD split refits TF-IDF, SVD, scalers, target encodings, Stage 1 Teacher (`0.65 HistGBDT + 0.35 SparseTFIDF`), and Stage 2 Distilled/Hard Students strictly on that split's training data.

1. **Unseen Pure-Organic Venue False-Positive Audit (4 benign venues held out jointly, `n = 16,940` benign rows):**
   - **Stage 1 Teacher:** `0.00%` FPR (`p >= 0.5` and `p >= 0.9`) across all four unseen organic venues (`netzwerkgegengewalt` 5,806, `uncyclopedia` 1,116, `publictestwiki` 3,074, `usemod-org` 6,944).
   - **Stage 2 Distilled Student:** `0.00%` FPR on 3 of 4 venues and `0.10%` (`p >= 0.5`) / `0.00%` (`p >= 0.9`) on `usemod-org` (**0.04% aggregate FPR** across 16,940 unseen benign records).
2. **Leave-One-Venue-Out (LOVO) Spatial OOD exposes a genuine compression–OOD tradeoff:**
   - Stage 1 Teacher generalizes across unseen venues (`fractal` `0.9381`, `paste-linuxiarz` `0.9303`, `probier` `0.8962`, entire 54.6k-row `dse` held out `0.8430`, `vanderbilt` `0.6658` ROC-AUC).
   - Stage 2 Distilled Student degrades on unseen venues (`fractal` `0.8243`, `dse` `0.7186`, `probier` `0.6339`, `vanderbilt` `0.6317` vs Hard-Label `0.5177`, and collapses to `0.2268` on unseen pastebin `paste-linuxiarz`) because unseen venues fall back to bucket `0` in its bounded `ven_kind` lookup table.
3. **Strict Future-Time Temporal Splits:**
   - **Post-disclosure (`>= 2026-09-03`, `n = 745`):** Teacher `0.9237` AUC, Distilled Student `0.8778` AUC.
   - **Mid-campaign forward split (`>= 2026-06-19`, `n = 35,339`, including completely unseen July campaign `xinzhai-2026-07`):** Both degrade (`Teacher 0.6626`, `Distilled 0.4850`, `Hard 0.3647`) because calendar/Fourier time features overfit the June surge window. On zero-shot unseen `xinzhai-2026-07` (`n = 3,574`), Stage 1 Teacher is confidently inverted (`0.0578` AUC, `0.0%` recall) because `paste-ubuntu-cn` was purely `NONE` pre-July, while Distilled Student achieves `0.7460` AUC (`100%` recall at 0.5).
4. **Zero-Actor-Overlap Split (`n = 26,307`, 0% shared actors):** Teacher holds `0.9754` AUC (`0.8550` Macro-F1); Distilled Student drops to `0.7999` AUC (`0.5775` Macro-F1) because the single dominant `xinzhai` actor (`xz_knowledge_p1`, 3,484 rows) falls wholly into test.
5. **Adaptive Evasion Red-Teaming (Held-Out Fold 0, `n = 18,175`):**

| Evasion Attack | Teacher AUC | Teacher TPR@5%FPR | Distilled Student AUC | Distilled Student TPR@5%FPR |
|---|---:|---:|---:|---:|
| `0_Clean_Baseline` | 0.9778 | 87.4% | 0.9672 | 66.9% |
| `C_IP_Scrubbing` (strip `/16`) | 0.9760 | 85.8% | 0.9682 | 67.5% |
| `D_Body_Summary_Mimicry` | 0.9439 | 49.1% | 0.9275 | 44.4% |
| `B_Timing_Jitter_Shift` | 0.9080 | 41.8% | 0.8951 | 46.1% |
| `A_Lexical_Camouflage` (organic titles/handles) | **0.7031** | **12.1%** | **0.6588** | **11.7%** |
| `E_Full_Adaptive_ABCD` (all 4 combined) | **0.5658** | **0.6%** | **0.5612** | **2.9%** |

6. **Corrupted Inputs & Throughput Scaling:** Passes all numerical/probability invariants (`p in [0, 1]`, `sum = 1`, finite) under empty/50k-char/emoji/NUL/`NaN`/`Inf`/negative inputs; standalone 67 KB folded student scores `91,320` rows in `18.37 ms` (`4.97M rec/s`) and `500,000` rows in `156.14 ms` (`3.20M rec/s`) on a single CPU.

![Stress Test Diagnostics](figures/termina_stress_test_diagnostics.png)

## Limitations & Practical Guidance

- **Where Stage 2 shines:** Known-venue high-throughput screening (`0.04%` FPR on unseen organic venues, `118×–279×` faster, `255×` smaller, `96.4%` Macro-F1 retention).
- **Where Stage 1 or active governance is required:** Unseen-venue deployment (LOVO gap) and adaptive adversaries that disguise handles/titles (`Lexical Camouflage` drops both models to ~12% TPR@5%FPR, and full mimicry reduces both to near-random ~0.56 AUC — reinforcing that passive classifiers must be paired with economic/governance mechanisms rather than relied on as standalone gates).

## Reproduction

```bash
# Full Stage 1 -> Stage 2 benchmark (requires local runs/data/termina/incidents.sqlite)
python3 experiments/termina_ml_distillation/run_benchmark.py

# Stage 2 fast iteration reusing saved Stage 1 OOF logits (~12s)
python3 experiments/termina_ml_distillation/run_benchmark.py --stage2-only

# OOD, organic-FP, adaptive evasion, and scaling stress suite
python3 experiments/termina_ml_distillation/stress_test.py

# Offline synthetic unit & contract tests (no dataset required)
python3 -m unittest tests/test_termina_ml_distillation.py
```
