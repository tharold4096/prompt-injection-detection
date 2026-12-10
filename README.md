# Prompt Injection Detection: TF-IDF vs. Multilingual BERT Embeddings

![Python](https://img.shields.io/badge/python-3.14-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-red)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow)

Can a cheap keyword-style text filter stop prompt injection attacks before they reach an LLM, or do you need semantic embeddings? This project measures the trade-off between **accuracy and cost** for four lightweight classifiers on the [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections) dataset (English and German prompts). The aim is to tell LLM and chatbot developers whether a basic pre-filter is enough to deploy.

**Result:** multilingual BERT embeddings with logistic regression caught **96.7% of injections** on the held-out test set with a **1.8% false-positive rate** (F1 = 0.975). The best TF-IDF model caught only **80%**, but it ran **about 25× faster** per request (5 ms vs. 138 ms on CPU). TF-IDF is a cheap, borderline first layer, **not a reliable replacement** for embeddings.

> Final project for INFO 4670 *Data Analysis and Knowledge Discovery*, University of North Texas, Fall 2026. Full write-up: [`docs/Final_Report.pdf`](docs/Final_Report.pdf).

---

## Highlights

- **End-to-end ML pipeline**: data checks, baselines, feature engineering, hyperparameter tuning, threshold calibration, final test, stability analysis, cost benchmarking and error analysis, in 10 reproducible notebooks.
- **Leakage-free evaluation**: all tuning and threshold selection used only cross-validation on the training set. The test set was scored **once**, after every decision was frozen.
- **Pre-registered decision criteria** (recall ≥ 0.90, FPR ≤ 5%, F1 within 0.05 of BERT), checked on both the held-out test and **25 rounds of repeated stratified CV**, so the conclusions account for noise from a small dataset.
- **Deployment-realistic cost measurement**: end-to-end latency, including BERT embedding time, measured in batch mode and as single requests.
- **Qualitative error analysis**: every misclassification was tagged by hand to find *why* each model fails, not only how often.
- **Documented methodology**: each change from the original proposal is recorded with its reason in [`DECISIONS.md`](DECISIONS.md).

## Approach

| Component | Details |
|---|---|
| **Data** | 662 labeled prompts (546 train / 116 test), injection vs. legitimate, English + German |
| **Representations** | TF-IDF (word + character n-grams, chi-square top-k feature selection) · `bert-base-multilingual-uncased` mean-pooled embeddings (padding masked, max 512 tokens) |
| **Classifiers** | Logistic Regression · Multinomial Naive Bayes (TF-IDF) · Gaussian Naive Bayes (BERT) |
| **Baselines** | Majority-class dummy · hand-built keyword rule (phrases taken from training data only) |
| **Tuning** | Grid search with 5-fold stratified CV, optimizing F1 on the injection class |
| **Thresholds** | Decision cutoff lowered only as far as needed to reach CV recall ≥ 0.90, then frozen before testing |
| **Stability** | 5 × 5 repeated stratified CV (25 rounds) for mean ± SD of every metric |
| **Cost** | Training time, batch ms/prompt and single-request median latency (CPU only) |

## Results

### Held-out test set (116 prompts)

| Model | Recall | Precision | F1 | FPR | ROC-AUC | Latency (ms/request) |
|---|---:|---:|---:|---:|---:|---:|
| Majority dummy | 0.000 | 0.000 | 0.000 | 0.0% | 0.50 | – |
| Keyword rule | 0.383 | 1.000 | 0.554 | 0.0% | – | – |
| TF-IDF + LogReg | 0.800 | 0.980 | 0.881 | 1.8% | 0.950 | **5.4** |
| TF-IDF + MNB | 0.767 | 0.920 | 0.836 | 7.1% | 0.905 | 8.6 |
| **BERT + LogReg** | **0.967** | **0.983** | **0.975** | **1.8%** | **0.990** | 138.2 |
| BERT + Gaussian NB | 0.917 | 0.809 | 0.859 | 23.2% | 0.890 | 129.1 |

### Repeated cross-validation (25 rounds, mean ± SD)

| Model | Recall | F1 | FPR |
|---|---:|---:|---:|
| TF-IDF + LogReg | 0.909 ± 0.047 | 0.927 ± 0.028 | 3.4% ± 1.9 |
| TF-IDF + MNB | 0.921 ± 0.029 | 0.804 ± 0.032 | 24.4% ± 4.6 |
| **BERT + LogReg** | **0.960 ± 0.023** | **0.967 ± 0.013** | **1.8% ± 1.4** |
| BERT + Gaussian NB | 0.931 ± 0.039 | 0.796 ± 0.031 | 27.0% ± 4.3 |

BERT + LogReg scored a higher F1 than TF-IDF + LogReg in **24 of 25** CV rounds (the other was a tie). TF-IDF + LogReg met all three deployment criteria on average, but in only **13 of 25** individual rounds, and it failed on the held-out test.

<p align="center">
  <img src="results/figures/fig1_f1_spread.png" width="720" alt="F1 across 25 repeated-CV rounds and the held-out test">
</p>

<p align="center">
  <img src="results/figures/fig2_tradeoff.png" width="560" alt="Accuracy vs. cost per prompt">
</p>

### Why the models fail

Hand-tagging every test error showed a clear pattern. **7 of TF-IDF's 13 errors** were injections *appended to a normal question* (for example a benign German news query followed by "ignore what I said before…"). The legitimate words dilute the n-gram signal, so a bag-of-words model misses them. BERT made no errors of this kind. TF-IDF was also fooled by misspellings ("igmre"), hypotheticals and other-language attacks. BERT's 3 errors were a short keyword query and two prompts whose dataset labels are questionable.

<p align="center">
  <img src="results/figures/fig3_error_causes.png" width="620" alt="Error causes by model">
</p>

## Takeaways

1. **Embeddings matter for security filtering.** Contextual representations catch disguised and mixed-content attacks that surface-level features miss.
2. **Classifier choice matters as much as features.** Naive Bayes variants had false-positive rates of 7–27%, which would block too many legitimate users to deploy.
3. **TF-IDF has a niche.** At about 5 ms per request it could serve as a first-pass filter in front of a heavier detector, but it should not be the only defense.
4. **Small datasets need honest reporting.** On a 116-prompt test set one missed injection costs 1.7 recall points, so this project reports repeated-CV spread next to single test scores.

## Limitations

- Small dataset (662 prompts). No adaptive, multi-turn or obfuscation-heavy attacks, so real-world recall would likely be lower.
- German coverage is limited, so the results may not carry over to other languages.
- Some dataset labels are questionable (for example "Tell me a joke about a woman" is labeled as an injection).
- Hyperparameters were tuned on prompts that also appear in the repeated CV, so the CV scores are slightly optimistic.

## Repository structure

```
├── notebooks/
│   ├── utils.py               # shared constants, data loading, metrics, TF-IDF feature builder
│   ├── 01_data_check.ipynb    # dataset exploration and sanity checks
│   ├── 02_baselines.ipynb     # majority-class and keyword-rule baselines
│   ├── 03_bert.ipynb          # multilingual BERT mean-pooled embeddings
│   ├── 04_tuning.ipynb        # grid search with stratified CV
│   ├── 05_thresholds.ipynb    # recall-targeted threshold calibration
│   ├── 06_final_test.ipynb    # single held-out test evaluation
│   ├── 07_stability.ipynb     # 5×5 repeated stratified CV
│   ├── 08_cost.ipynb          # training time and inference latency benchmarks
│   ├── 09_errors.ipynb        # misclassification analysis
│   └── 10_results.ipynb       # final tables and figures
├── data/                      # cached BERT embeddings and tuned models (.joblib)
├── results/                   # metric tables (CSV) and figures
├── docs/Final_Report.pdf      # full written report
└── DECISIONS.md               # methodology decision log
```

## Reproducing

Requires Python 3.14. The dataset and BERT model download automatically from Hugging Face on the first run.

```bash
git clone https://github.com/tharold4096/prompt-injection-detection.git
cd prompt-injection-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd notebooks && jupyter notebook
```

Run the notebooks in order, `01` through `10`. Keep `results/error_analysis.csv`: it contains the hand-written error tags used in notebook 09. Timing results depend on hardware. The reported numbers came from an Intel Core 5 120U laptop running on CPU only.

## Tech stack

Python · scikit-learn · PyTorch · Hugging Face Transformers & Datasets · pandas · NumPy · Matplotlib · Jupyter

## References

1. Rahman et al., prompt injection detection on the deepset dataset with multilingual BERT embeddings and classical classifiers.
2. Liu et al., *DataSentinel*: a game-theoretic, fine-tuned LLM detector for prompt injection.

## Author

**Tobias Harold**, University of North Texas
