# Decision log

Intentional choices and deviations from the submitted proposal (INFO 4670 C5 V2), with the reason for each.
Each entry says where it should appear in the final report.

---

## D1: Logistic regression C grid extended from 0.01–100 to 0.01–1000

- **Date:** 2026-12-05
- **Block:** 6 (tuning), `notebooks/04_tuning.ipynb`
- **Proposal said:** tune C over [0.01, 0.1, 1, 10, 100].
- **What changed:** C grid is now [0.01, 0.1, 1, 10, 100, 1000], for both logistic regression models.
- **Why:** with the planned grid, TF-IDF + LogReg chose C = 100, the largest value tried. When the best setting sits at the edge of a grid, the true best may lie beyond it, so the grid was extended one step. Tuning still uses training-set CV only; the test set was not involved, so this does not leak test information.
- **Effect (5-fold CV F1 on the training set, best over all other settings):**

  | C | 0.01 | 0.1 | 1 | 10 | 100 | 1000 |
  |---|---|---|---|---|---|---|
  | TF-IDF + LogReg | 0.000 | 0.232 | 0.829 | 0.893 | 0.916 | 0.926 |

  - TF-IDF + LogReg: best CV F1 0.916 ± 0.042 → **0.926 ± 0.038**; best settings moved from (char, min_df 1, top-2000, C = 100) to (word + char, min_df 2, top-1000, C = 1000).
  - BERT + LogReg: unchanged (best C = 1, F1 0.967 ± 0.025).
- **Stopping rule (no further extension):** C = 1000 is again the edge, but the gain is flattening (+0.023 from 10→100, +0.010 from 100→1000). The last step is about a quarter of one fold-to-fold SD (0.038), so a further step would be within noise. At C ≥ 1000 the model is effectively unregularized, and the chi-square top-k selection is what keeps it from overfitting. The grid stops at 1000.
- **Report:** §3.4 Model Training and Validation (refinement paragraph); one row in the Part 1 Response to Feedback table as "Self-identified".

---

## D2: Threshold rule — only ever lower the cutoff, and only as far as needed

- **Date:** 2026-12-05
- **Block:** 7 (thresholds), `notebooks/05_thresholds.ipynb`
- **Proposal said:** VI-B "raise the cutoff… until enough injections are caught to meet the target recall". "Raise" was a wording error: a **lower** probability cutoff flags more prompts, which raises recall.
- **Rule implemented:** if a model's CV recall at 0.5 is already ≥ 0.90, keep 0.5. Otherwise lower the cutoff to the **highest** threshold with CV recall ≥ 0.90 (any lower only adds false positives). Thresholds are chosen from out-of-fold probabilities on the training set and frozen before the test set is used.
- **Why:** follows the proposal's intent (lower until recall ≥ 0.90) without raising the cutoff above 0.5 for models that already pass, which would be tuning a second goal the proposal never set.
- **Result (training-set CV):**

  | Model | Threshold | Recall | Precision | F1 | FPR |
  |---|---|---|---|---|---|
  | TF-IDF + LogReg | 0.5 (kept) | 0.901 | 0.953 | 0.927 | 0.026 |
  | TF-IDF + MNB | 0.388 (lowered) | 0.901 | 0.806 | 0.851 | 0.128 |
  | BERT + LogReg | 0.5 (kept) | 0.956 | 0.980 | 0.968 | 0.012 |
  | BERT + Gaussian NB | 0.5 (kept) | 0.931 | 0.673 | 0.781 | 0.268 |

- **Note:** TF-IDF + LogReg passes at 0.5 by one prompt (183 of 203 caught; 182 would be 0.897). Its test-set recall in Block 8 may land on either side of 0.90.
- **Report:** §3.4 (threshold paragraph, with the raise → lower correction); Part 1 table row "Self-identified: raise → lower"; §4 for the effect on FPR.

---

## D3: How the answer to the research question is framed (test set + repeated CV)

- **Date:** 2026-12-05
- **Blocks:** 8 (final test, `06_final_test.ipynb`) and 9 (stability, `07_stability.ipynb`)
- **Gap in the proposal:** it set three criteria (recall ≥ 0.90, FPR ≤ 5%, F1 within 0.05 of BERT) but did not say whether the held-out test or the repeated CV decides the answer. The two disagree for TF-IDF + LogReg.
- **Evidence:**

  | Criterion (TF-IDF + LogReg) | Held-out test (116) | Repeated CV mean (25 rounds) | Rounds passing |
  |---|---|---|---|
  | Recall ≥ 0.90 | 0.800, fail | 0.909 ± 0.047, pass | 16 / 25 |
  | FPR ≤ 5% | 1.8%, pass | 3.4% ± 1.9, pass | 22 / 25 |
  | F1 within 0.05 of BERT | gap 0.094, fail | gap 0.040 ± 0.029, pass | 16 / 25 |
  | All three | fail | pass | **13 / 25** |

  BERT + LogReg scored higher F1 in 24 of 25 rounds (one tie) and passes every criterion on both views.
- **Decision:** report both views and answer **"not reliably"**: TF-IDF + LogReg meets the thresholds on average but only in about half of individual rounds and not on the held-out test; BERT + LogReg is consistently better. A TF-IDF filter is a cheap but borderline first layer, and BERT's accuracy advantage is real. The cost comparison (Block 10) completes the trade-off.
- **Why:** the held-out test is one draw from a small set (1 injection = 1.7 recall points); the repeated CV shows that draw sits inside TF-IDF's normal range (recall 0.79–1.00). Neither view alone tells the full story, and the instructor asked for the spread to be reported. The answer was fixed before any further analysis, and no model was re-tuned after seeing test results.
- **Report:** §4 Results and Discussion (main answer and both tables); §5 Conclusion (one-sentence answer); §5 Limitations (CV settings were tuned on the 546 training prompts, which are part of the 662, so CV scores may be slightly optimistic).

---

## Earlier choices to report (not deviations; the proposal left them open)

- **D0a: BERT pooling = mean pooling** over last-layer token vectors, masked to exclude padding. [1] did not report its pooling. *Report: §3.1, §3.3.*
- **D0b: BERT max length = 512 tokens.** 1 training prompt (1,028 tokens) is truncated; no test prompts are. *Report: §3.1.*
- **D0c: Keyword baseline list chosen from training prompts only:** phrases that appear in training injections and in no legitimate training prompt; generic words ("say", "task") excluded. *Report: §3.3.*
- **D0d: Development-stage checks (Blocks 4–6) use training-set CV, not the test set.** The test set is used once, in Block 8. *Report: §3.4.*
- **D0e: Cost is measured end to end.** BERT training and scoring times include embedding the prompts, because a deployed filter must embed every incoming prompt. Latency is reported two ways: batch (116 test prompts at once) and single request (30 test prompts scored one at a time, median). Hardware: Intel Core 5 120U, 12 cores, 7.4 GB RAM, CPU only. *Report: §3.3 (hardware), §4 (cost table).*
