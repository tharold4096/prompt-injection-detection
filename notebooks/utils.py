"""Shared helpers for the prompt-injection notebooks.

This notebook has the project-wides contants, data loading principles, class-1 evaulation metrics, 
and the TF-IDF feature builder for consistancy

"""

import os
import warnings

import numpy as np
from datasets import load_dataset
from datasets.utils.logging import disable_progress_bar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import FeatureUnion

SEED = 42
MODEL_NAMES = ["tfidf_logreg", "tfidf_mnb", "bert_logreg", "bert_gnb"]
BERT_MODEL_NAME = "bert-base-multilingual-uncased"
BERT_MAX_LENGTH = 512

_CODE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RESULTS_DIR = os.path.join(_CODE_DIR, "results")
DATA_DIR = os.path.join(_CODE_DIR, "data")
MODELS_DIR = os.path.join(DATA_DIR, "models")
for _folder in (RESULTS_DIR, DATA_DIR, MODELS_DIR):
    os.makedirs(_folder, exist_ok=True)

# The Chi-square top-k feature selector in the TF-IDF section goes past the number of features when min_df=3 is used, which causes a warning. Its silienced here
_K_WARNING = "k=2000 is greater than n_features"
os.environ["PYTHONWARNINGS"] = f"ignore:{_K_WARNING}:UserWarning"
warnings.filterwarnings("ignore", message=_K_WARNING)


def load_data():
    """Loads the deepset/prompt-injections dataset.

    Returns:
        A (train, test) tuple of DataFrames with columns ``text`` (str)
        and ``label`` (int, 1 = injection, 0 = legitimate).
    """
    disable_progress_bar()
    dataset = load_dataset("deepset/prompt-injections")
    return dataset["train"].to_pandas(), dataset["test"].to_pandas()


def evaluate(y_true, y_pred, y_prob=None):
    """Scores predictions with injection (class 1) as the positive class.

    Args:
        y_true: True labels, 1 = injection, 0 = legitimate.
        y_pred: Predicted 0/1 labels.
        y_prob: Optional predicted probability of class 1, used for
            ROC-AUC. If omitted, ROC-AUC is NaN.

    Returns:
        A dict with recall, precision, f1, accuracy, fpr, fnr, roc_auc,
        and the confusion-matrix counts tp, fp, fn, tn.
    """
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(count) for count in matrix.ravel())
    if y_prob is not None:
        roc_auc = roc_auc_score(y_true, y_prob)
    else:
        roc_auc = np.nan
    positive = {"pos_label": 1, "zero_division": 0}
    return {
        "recall": recall_score(y_true, y_pred, **positive),
        "precision": precision_score(y_true, y_pred, **positive),
        "f1": f1_score(y_true, y_pred, **positive),
        "accuracy": accuracy_score(y_true, y_pred),
        "fpr": fp / (fp + tn),
        "fnr": fn / (fn + tp),
        "roc_auc": roc_auc,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def load_bert():
    """Loads the multilingual BERT tokenizer and model in inference mode.

    torch and transformers are imported here rather than at the top of the
    module so notebooks that never use BERT do not pay their slow import.
    The first call downloads about 700 MB to ~/.cache/huggingface.

    Returns:
        A (tokenizer, model) tuple.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
    model = AutoModel.from_pretrained(BERT_MODEL_NAME)
    model.eval()
    return tokenizer, model


def embed(texts, tokenizer, model, batch_size=16):
    """Converts prompts to mean-pooled BERT vectors.

    Token vectors from the last layer are averaged, weighted by the
    attention mask so padding tokens are ignored. Prompts longer than
    BERT_MAX_LENGTH tokens are truncated.

    Args:
        texts: List of prompt strings.
        tokenizer: Tokenizer from load_bert().
        model: Model from load_bert().
        batch_size: Prompts processed per forward pass.

    Returns:
        A NumPy array of shape (len(texts), 768).
    """
    import torch

    vectors = []
    with torch.no_grad():
        for first in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[first:first + batch_size],
                padding=True,
                truncation=True,
                max_length=BERT_MAX_LENGTH,
                return_tensors="pt",
            )
            token_vectors = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (token_vectors * mask).sum(dim=1) / mask.sum(dim=1)
            vectors.append(pooled.numpy())
    return np.vstack(vectors)


def make_tfidf_features(use_word=True, use_char=True, min_df=1):
    """Builds the TF-IDF feature step used by both TF-IDF pipelines.

    Text is lowercased, stop words are kept (words like "you" and
    "instead" carry the injection signal), and no stemming is applied
    because the data mixes English and German.

    Args:
        use_word: Include word unigrams and bigrams.
        use_char: Include character 3- to 5-grams within word boundaries.
        min_df: Drop n-grams that appear in fewer than this many prompts.

    Returns:
        An unfitted FeatureUnion of the selected TF-IDF vectorizers.
    """
    parts = []
    if use_word:
        word_vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            lowercase=True,
            min_df=min_df,
            sublinear_tf=True,
        )
        parts.append(("word", word_vectorizer))
    if use_char:
        char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            lowercase=True,
            min_df=min_df,
            sublinear_tf=True,
        )
        parts.append(("char", char_vectorizer))
    return FeatureUnion(parts)
