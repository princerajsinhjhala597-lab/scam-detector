"""Pure NumPy/pandas training pipeline for the Scam Message Detector.

No scikit-learn, SciPy, TensorFlow, PyTorch, or Keras is used anywhere in this file.
Every step—encoding audit, deduplication, stratified splitting, TF-IDF vectorization,
Naive Bayes baseline, 2-hidden-layer Neural Network (Adam + Dropout + L2 + early stopping),
metrics, ROC/PR curves, and local gradient attribution—is implemented from scratch in NumPy/pandas.
"""

from __future__ import annotations

import html
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SEED = 42
DATA_PATH = Path("spam.csv")
ARTIFACTS_DIR = Path("artifacts")
OUTPUT_TXT_PATH = Path("output.txt")

# Minimal English stopwords that carry very little spam/ham signal.
# Intentionally keeps pronouns/urgency/action words such as "you", "your", "now", "free", "call", "win".
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "did", "do", "does", "doing", "for", "from", "had", "has", "have", "having",
    "he", "her", "hers", "him", "his", "if", "in", "into", "is", "it", "its",
    "of", "on", "or", "our", "ours", "she", "so", "than", "that", "the", "their",
    "theirs", "them", "then", "there", "these", "they", "this", "those", "to",
    "too", "very", "was", "were", "what", "when", "where", "which", "while",
    "who", "whom", "why", "with", "would",
}

MOJIBAKE_MAP = {
    "å£": "£",
    "åÕ": "'",
    "\x89Û÷": "'",
    "\x89Ûª": "'",
    "\x89ÛÒ": "-",
    "åÓ": '"',
    "åÔ": '"',
    "åÒ": '"',
}

# Pre-compiled patterns for high-signal scam markers before standard tokenization.
RE_URL = re.compile(
    r"(?:https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:com|co\.uk|uk|net|org|biz|info|xyz|click|top|vip|cc|me|io|ly|tk|ml|ga|cf)(?:/\S*)?)",
    re.IGNORECASE,
)
RE_EMAIL = re.compile(r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b", re.IGNORECASE)
RE_MONEY = re.compile(
    r"(?:[£$€]\s*\d+(?:[.,]\d+)?|\b\d+(?:[.,]\d+)?\s*(?:pounds?|gbp|usd|eur|inr|rs\.?|dollars?|cash|prize|p/min|ppm|p/day|p/msg)\b|\b\d+p\b)",
    re.IGNORECASE,
)
RE_PHONE = re.compile(r"(?:\+?\d[\d\s\-]{7,}\d|\b0[789]\d{8,10}\b)")
RE_SHORTCODE = re.compile(r"\b\d{4,6}\b")
RE_NUM = re.compile(r"\b\d+(?:[.,]\d+)?\b")
RE_EXCLAIM = re.compile(r"!{2,}")
RE_WORD = re.compile(r"[a-z]+")
RE_WHITESPACE = re.compile(r"\s+")

MARKER_LABELS = {
    "urltoken": "[URL]",
    "emailtoken": "[EMAIL]",
    "moneytoken": "[MONEY]",
    "phonetoken": "[PHONE]",
    "shortcodetoken": "[SHORTCODE]",
    "exclaimtoken": "[MULTI_!]",
    "numtoken": "[NUMBER]",
}


def clean_text(text: str) -> str:
    """Normalize mojibake, HTML entities, and whitespace for a single message."""
    if not isinstance(text, str):
        text = "" if text is None or (isinstance(text, float) and math.isnan(text)) else str(text)
    for bad, good in MOJIBAKE_MAP.items():
        text = text.replace(bad, good)
    text = html.unescape(text)
    text = RE_WHITESPACE.sub(" ", text).strip()
    return text


def tokenize(text: str, ngram_range: Tuple[int, int] = (1, 2)) -> List[str]:
    """Convert raw text into unigram + bigram tokens with semantic scam markers."""
    s = clean_text(text)
    # Preserve semantic cues before stripping punctuation/digits.
    s = RE_URL.sub(" urltoken ", s)
    s = RE_EMAIL.sub(" emailtoken ", s)
    s = RE_MONEY.sub(" moneytoken ", s)
    s = RE_PHONE.sub(" phonetoken ", s)
    s = RE_EXCLAIM.sub(" exclaimtoken ", s)
    s = RE_SHORTCODE.sub(" shortcodetoken ", s)
    s = RE_NUM.sub(" numtoken ", s)
    s = s.lower()

    words = [w for w in RE_WORD.findall(s) if len(w) >= 2 and w not in STOPWORDS]
    tokens: List[str] = []
    min_n, max_n = ngram_range
    if min_n <= 1:
        tokens.extend(words)
    for n in range(max(2, min_n), max_n + 1):
        if len(words) >= n:
            for i in range(len(words) - n + 1):
                tokens.append(f"{words[i]}_{words[i + 1]}")
    return tokens


def pretty_token(token: str) -> str:
    """Format an internal TF-IDF token for human-readable display."""
    if "_" in token:
        a, b = token.split("_", 1)
        return f"{MARKER_LABELS.get(a, a)} {MARKER_LABELS.get(b, b)}"
    return MARKER_LABELS.get(token, token)


def detect_encoding(path: Path) -> Tuple[str, Dict[str, str]]:
    """Test common CSV encodings strictly and return the chosen encoding and audit log."""
    raw = path.read_bytes()
    results: Dict[str, str] = {}
    chosen = None
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            raw.decode(enc)
            results[enc] = "OK"
            if chosen is None:
                chosen = enc
        except UnicodeDecodeError as exc:
            results[enc] = f"FAIL ({exc.reason} at byte {exc.start})"
    # Prefer latin-1 when utf-8 fails because classic SMS Spam Collection CSV uses ISO-8859-1 bytes.
    if results.get("utf-8", "").startswith("FAIL") and results.get("latin-1") == "OK":
        chosen = "latin-1"
    if chosen is None:
        raise RuntimeError(f"Could not decode {path} with any supported encoding.")
    return chosen, results


def load_and_clean_dataset(path: Path) -> Tuple[pd.DataFrame, Dict]:
    """Load spam.csv, inspect encoding/columns, merge overflow columns, and remove duplicates."""
    encoding, encoding_audit = detect_encoding(path)
    raw_df = pd.read_csv(path, encoding=encoding)
    raw_shape = list(raw_df.shape)
    raw_columns = list(raw_df.columns)
    non_null_per_col = {col: int(raw_df[col].notna().sum()) for col in raw_columns}

    if "v1" not in raw_df.columns or "v2" not in raw_df.columns:
        raise ValueError(f"Expected columns 'v1' and 'v2', found: {raw_columns}")

    overflow_cols = [c for c in raw_df.columns if c not in ("v1", "v2")]
    overflow_rows = int(raw_df[overflow_cols].notna().any(axis=1).sum()) if overflow_cols else 0

    text_cols = [c for c in raw_df.columns if c != "v1"]
    merged_texts = raw_df.apply(
        lambda row: ", ".join(
            str(row[c]) for c in text_cols if pd.notna(row[c]) and str(row[c]).strip() != ""
        ),
        axis=1,
    )

    raw_labels = raw_df["v1"].astype(str).str.strip().str.lower()
    raw_class_counts = {k: int(v) for k, v in raw_labels.value_counts().to_dict().items()}
    exact_raw_dups = int(raw_df.duplicated(subset=["v1", "v2"]).sum())

    mojibake_pound_rows = int(merged_texts.str.contains("å£", regex=False, na=False).sum())
    html_entity_rows = int(merged_texts.str.contains(r"&(?:amp|lt|gt|quot);", regex=True, na=False).sum())

    cleaned_texts = merged_texts.map(clean_text)
    df = pd.DataFrame({"label": raw_labels, "text": cleaned_texts})

    # Filter any unexpected labels or empty messages.
    valid_mask = df["label"].isin(["ham", "spam"]) & (df["text"].str.len() > 0)
    dropped_invalid = int((~valid_mask).sum())
    df = df[valid_mask].copy()

    # Check label conflicts before deduplication.
    df["_dedup_key"] = df["text"].str.lower()
    conflicting_labels = int((df.groupby("_dedup_key")["label"].nunique() > 1).sum())

    # Remove duplicates (preserving first occurrence).
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["_dedup_key"], keep="first").drop(columns=["_dedup_key"]).reset_index(drop=True)
    duplicates_removed_total = before_dedup - len(df)
    extra_norm_dups = duplicates_removed_total - exact_raw_dups

    df["y"] = (df["label"] == "spam").astype(np.int64)
    clean_class_counts = {k: int(v) for k, v in df["label"].value_counts().to_dict().items()}

    # Text length statistics on cleaned dataset.
    char_lens = df["text"].str.len()
    word_lens = df["text"].str.split().str.len()

    audit = {
        "file_path": str(path),
        "file_size_bytes": int(path.stat().st_size),
        "chosen_encoding": encoding,
        "encoding_audit": encoding_audit,
        "raw_shape": raw_shape,
        "raw_columns": raw_columns,
        "non_null_per_col": non_null_per_col,
        "overflow_rows_reconstructed": overflow_rows,
        "mojibake_pound_rows_fixed": mojibake_pound_rows,
        "html_entity_rows_unescaped": html_entity_rows,
        "dropped_invalid_rows": dropped_invalid,
        "exact_raw_duplicates": exact_raw_dups,
        "extra_whitespace_or_case_duplicates": extra_norm_dups,
        "duplicates_removed_total": duplicates_removed_total,
        "conflicting_label_messages": conflicting_labels,
        "raw_class_counts": raw_class_counts,
        "clean_rows": int(len(df)),
        "clean_class_counts": clean_class_counts,
        "spam_rate_pct": round(100.0 * float(df["y"].mean()), 2),
        "avg_chars_ham": round(float(char_lens[df["y"] == 0].mean()), 1),
        "avg_chars_spam": round(float(char_lens[df["y"] == 1].mean()), 1),
        "avg_words_ham": round(float(word_lens[df["y"] == 0].mean()), 1),
        "avg_words_spam": round(float(word_lens[df["y"] == 1].mean()), 1),
    }
    return df, audit


def stratified_split(
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy stratified train / validation / test split returning index arrays."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    for cls in np.unique(y):
        cls_indices = np.where(y == cls)[0].copy()
        rng.shuffle(cls_indices)
        n = len(cls_indices)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        train_idx.append(cls_indices[:n_train])
        val_idx.append(cls_indices[n_train : n_train + n_val])
        test_idx.append(cls_indices[n_train + n_val :])

    train_arr = np.concatenate(train_idx)
    val_arr = np.concatenate(val_idx)
    test_arr = np.concatenate(test_idx)
    rng.shuffle(train_arr)
    rng.shuffle(val_arr)
    rng.shuffle(test_arr)
    return train_arr, val_arr, test_arr


class TfidfVectorizerNP:
    """Pure-NumPy TF-IDF vectorizer with sublinear TF, smooth IDF, and L2 row normalization."""

    def __init__(
        self,
        max_features: int = 4000,
        min_df: int = 2,
        ngram_range: Tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
    ) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = np.empty(0, dtype=np.float32)

    def fit(self, texts: List[str]) -> "TfidfVectorizerNP":
        """Fit vocabulary and IDF strictly on training texts."""
        n_docs = len(texts)
        df_counter: Counter[str] = Counter()
        for text in texts:
            unique_tokens = set(tokenize(text, self.ngram_range))
            df_counter.update(unique_tokens)

        # Keep tokens meeting min_df, sorted by document frequency desc (tie-break alpha for determinism).
        filtered = [(tok, df) for tok, df in df_counter.items() if df >= self.min_df]
        filtered.sort(key=lambda item: (-item[1], item[0]))
        selected = filtered[: self.max_features]

        self.vocab = {tok: idx for idx, (tok, _) in enumerate(selected)}
        df_arr = np.array([df for _, df in selected], dtype=np.float64)
        self.idf = (np.log((1.0 + n_docs) / (1.0 + df_arr)) + 1.0).astype(np.float32)
        return self

    def transform_counts(self, texts: List[str]) -> np.ndarray:
        """Return raw term-count matrix (used for Multinomial Naive Bayes baseline)."""
        mat = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text, self.ngram_range))
            for tok, cnt in counts.items():
                idx = self.vocab.get(tok)
                if idx is not None:
                    mat[i, idx] = float(cnt)
        return mat

    def transform(self, texts: List[str]) -> np.ndarray:
        """Transform texts into L2-normalized TF-IDF matrix using fitted vocab and IDF."""
        counts = self.transform_counts(texts)
        if self.sublinear_tf:
            tf = np.where(counts > 0.0, 1.0 + np.log(np.maximum(counts, 1e-12)), 0.0).astype(np.float32)
        else:
            tf = counts
        tfidf = tf * self.idf[np.newaxis, :]
        norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return (tfidf / norms).astype(np.float32)

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        return self.fit(texts).transform(texts)

    def inverse_vocab(self) -> List[str]:
        inv = [""] * len(self.vocab)
        for tok, idx in self.vocab.items():
            inv[idx] = tok
        return inv

    def save(self, path: Path) -> None:
        payload = {
            "max_features": self.max_features,
            "min_df": self.min_df,
            "ngram_range": list(self.ngram_range),
            "sublinear_tf": self.sublinear_tf,
            "vocab": self.vocab,
            "idf": self.idf.tolist(),
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TfidfVectorizerNP":
        payload = json.loads(path.read_text(encoding="utf-8"))
        vec = cls(
            max_features=payload["max_features"],
            min_df=payload["min_df"],
            ngram_range=tuple(payload["ngram_range"]),
            sublinear_tf=payload["sublinear_tf"],
        )
        vec.vocab = {str(k): int(v) for k, v in payload["vocab"].items()}
        vec.idf = np.array(payload["idf"], dtype=np.float32)
        return vec


class MultinomialNBNP:
    """Pure-NumPy Multinomial Naive Bayes baseline with Laplace/Lidstone smoothing."""

    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha
        self.log_prior_: np.ndarray = np.empty(0, dtype=np.float64)
        self.log_likelihood_: np.ndarray = np.empty(0, dtype=np.float64)

    def fit(self, X_counts: np.ndarray, y: np.ndarray) -> "MultinomialNBNP":
        n_samples, n_features = X_counts.shape
        self.log_prior_ = np.zeros(2, dtype=np.float64)
        self.log_likelihood_ = np.zeros((2, n_features), dtype=np.float64)
        for cls in (0, 1):
            mask = y == cls
            cls_counts = X_counts[mask].sum(axis=0).astype(np.float64)
            self.log_prior_[cls] = math.log(max(mask.sum(), 1) / n_samples)
            denom = cls_counts.sum() + self.alpha * n_features
            self.log_likelihood_[cls] = np.log((cls_counts + self.alpha) / denom)
        return self

    def predict_proba(self, X_counts: np.ndarray) -> np.ndarray:
        """Return probability of class 1 (spam)."""
        log_joint = X_counts.astype(np.float64) @ self.log_likelihood_.T + self.log_prior_[np.newaxis, :]
        log_joint -= log_joint.max(axis=1, keepdims=True)
        exp_scores = np.exp(log_joint)
        probs = exp_scores[:, 1] / np.maximum(exp_scores.sum(axis=1), 1e-12)
        return probs.astype(np.float32)

    def log_odds_ratio(self) -> np.ndarray:
        """Positive = strongly associated with spam; negative = strongly associated with ham."""
        return self.log_likelihood_[1] - self.log_likelihood_[0]


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def binary_cross_entropy(y_true: np.ndarray, y_prob: np.ndarray, pos_weight: float = 1.0) -> float:
    eps = 1e-7
    p = np.clip(y_prob, eps, 1.0 - eps)
    loss = -(pos_weight * y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))
    return float(np.mean(loss))


def confusion_matrix_np(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    y_t = y_true.astype(np.int64)
    y_p = y_pred.astype(np.int64)
    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))
    tn = int(np.sum((y_t == 0) & (y_p == 0)))
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict:
    y_pred = (y_prob >= threshold).astype(np.int64)
    cm = confusion_matrix_np(y_true, y_pred)
    tp, fp, fn, tn = cm["tp"], cm["fp"], cm["fn"], cm["tn"]
    total = tp + fp + fn + tn

    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (tn + fp) if (tn + fp) else 0.0

    roc_auc, _, _ = compute_roc_curve(y_true, y_prob)
    pr_auc, _, _ = compute_pr_curve(y_true, y_prob)
    loss = binary_cross_entropy(y_true.astype(np.float64), y_prob.astype(np.float64))

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "specificity": round(float(specificity), 4),
        "fpr": round(float(fpr), 4),
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "log_loss": round(float(loss), 4),
        "confusion_matrix": cm,
        "support_spam": int(np.sum(y_true == 1)),
        "support_ham": int(np.sum(y_true == 0)),
    }


def compute_roc_curve(y_true: np.ndarray, y_prob: np.ndarray, max_points: int = 120) -> Tuple[float, List[float], List[float]]:
    """Exact tie-safe ROC-AUC and downsampled curve points using pure NumPy."""
    y_t = y_true.astype(np.int64)
    pos = max(int(np.sum(y_t == 1)), 1)
    neg = max(int(np.sum(y_t == 0)), 1)
    order = np.argsort(-y_prob, kind="mergesort")
    p_sorted = y_prob[order]
    y_sorted = y_t[order]

    # Only emit points at distinct score boundaries so tied scores (e.g. constant baseline) yield exact AUC=0.5.
    distinct_idx = np.where(np.diff(p_sorted))[0]
    threshold_idx = np.r_[distinct_idx, len(y_sorted) - 1]
    tp_cum = np.cumsum(y_sorted == 1)[threshold_idx]
    fp_cum = np.cumsum(y_sorted == 0)[threshold_idx]
    tpr = np.concatenate(([0.0], tp_cum / pos))
    fpr = np.concatenate(([0.0], fp_cum / neg))
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))

    # Downsample for compact JSON while preserving endpoints.
    if len(fpr) > max_points:
        idx = np.unique(np.linspace(0, len(fpr) - 1, max_points).astype(int))
        fpr_ds = fpr[idx].tolist()
        tpr_ds = tpr[idx].tolist()
    else:
        fpr_ds = fpr.tolist()
        tpr_ds = tpr.tolist()
    return auc, [round(v, 5) for v in fpr_ds], [round(v, 5) for v in tpr_ds]


def compute_pr_curve(y_true: np.ndarray, y_prob: np.ndarray, max_points: int = 120) -> Tuple[float, List[float], List[float]]:
    """Tie-safe average precision (PR-AUC) and downsampled precision-recall curve using pure NumPy."""
    y_t = y_true.astype(np.int64)
    pos = max(int(np.sum(y_t == 1)), 1)
    order = np.argsort(-y_prob, kind="mergesort")
    p_sorted = y_prob[order]
    y_sorted = y_t[order]

    distinct_idx = np.where(np.diff(p_sorted))[0]
    threshold_idx = np.r_[distinct_idx, len(y_sorted) - 1]
    tp_cum = np.cumsum(y_sorted == 1)[threshold_idx]
    fp_cum = np.cumsum(y_sorted == 0)[threshold_idx]
    recall = np.concatenate(([0.0], tp_cum / pos))
    precision = np.concatenate(([1.0], tp_cum / np.maximum(tp_cum + fp_cum, 1)))
    # Step-wise average precision matches standard AP definition.
    ap = float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))

    if len(recall) > max_points:
        idx = np.unique(np.linspace(0, len(recall) - 1, max_points).astype(int))
        rec_ds = recall[idx].tolist()
        prec_ds = precision[idx].tolist()
    else:
        rec_ds = recall.tolist()
        prec_ds = precision.tolist()
    return ap, [round(v, 5) for v in rec_ds], [round(v, 5) for v in prec_ds]


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Find threshold in [0.10, 0.90] maximizing F1 score (ties broken toward balanced 0.50)."""
    best_t = 0.50
    best_f1 = -1.0
    for t in np.linspace(0.10, 0.90, 81):
        preds = (y_prob >= t).astype(np.int64)
        tp = int(np.sum((y_true == 1) & (preds == 1)))
        fp = int(np.sum((y_true == 0) & (preds == 1)))
        fn = int(np.sum((y_true == 1) & (preds == 0)))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        if f1 > best_f1 or (abs(f1 - best_f1) < 1e-6 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_f1 = f1
            best_t = float(t)
    return round(best_t, 2), round(best_f1, 4)


def compute_threshold_sweep(y_true: np.ndarray, y_prob: np.ndarray) -> List[Dict]:
    """Precompute metrics across thresholds for the interactive Streamlit Threshold Explorer."""
    rows = []
    for t in np.linspace(0.05, 0.95, 91):
        y_pred = (y_prob >= t).astype(np.int64)
        cm = confusion_matrix_np(y_true, y_pred)
        tp, fp, fn, tn = cm["tp"], cm["fp"], cm["fn"], cm["tn"]
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        acc = (tp + tn) / max(tp + fp + fn + tn, 1)
        rows.append({
            "threshold": round(float(t), 2),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "accuracy": round(float(acc), 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        })
    return rows


class TwoLayerMLP:
    """Two-hidden-layer neural network implemented purely in NumPy.

    Architecture: Input(D) -> Dense(h1) -> ReLU -> Dropout -> Dense(h2) -> ReLU -> Dropout -> Dense(1) -> Sigmoid
    Trained with Adam optimizer, L2 weight decay, mini-batches, and early stopping on validation loss.
    """

    def __init__(
        self,
        input_dim: int,
        hidden1: int = 128,
        hidden2: int = 64,
        dropout1: float = 0.35,
        dropout2: float = 0.25,
        lr: float = 1.5e-3,
        l2_lambda: float = 2e-4,
        pos_weight: float = 1.0,
        seed: int = SEED,
    ) -> None:
        self.input_dim = input_dim
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.dropout1 = dropout1
        self.dropout2 = dropout2
        self.lr = lr
        self.l2_lambda = l2_lambda
        self.pos_weight = pos_weight

        rng = np.random.default_rng(seed)
        # He initialization for ReLU layers, Xavier for sigmoid output.
        self.params = {
            "W1": (rng.standard_normal((input_dim, hidden1)) * math.sqrt(2.0 / input_dim)).astype(np.float32),
            "b1": np.zeros((1, hidden1), dtype=np.float32),
            "W2": (rng.standard_normal((hidden1, hidden2)) * math.sqrt(2.0 / hidden1)).astype(np.float32),
            "b2": np.zeros((1, hidden2), dtype=np.float32),
            "W3": (rng.standard_normal((hidden2, 1)) * math.sqrt(1.0 / hidden2)).astype(np.float32),
            "b3": np.zeros((1, 1), dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0
        self.rng = rng

    def parameter_count(self) -> int:
        return int(sum(arr.size for arr in self.params.values()))

    def forward(self, X: np.ndarray, training: bool = False) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        z1 = X @ self.params["W1"] + self.params["b1"]
        a1 = np.maximum(0.0, z1)
        if training and self.dropout1 > 0.0:
            keep1 = 1.0 - self.dropout1
            mask1 = (self.rng.random(a1.shape) < keep1).astype(np.float32) / keep1
            a1 = a1 * mask1
        else:
            mask1 = np.ones_like(a1)

        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2 = np.maximum(0.0, z2)
        if training and self.dropout2 > 0.0:
            keep2 = 1.0 - self.dropout2
            mask2 = (self.rng.random(a2.shape) < keep2).astype(np.float32) / keep2
            a2 = a2 * mask2
        else:
            mask2 = np.ones_like(a2)

        z3 = a2 @ self.params["W3"] + self.params["b3"]
        probs = sigmoid(z3).astype(np.float32)
        cache = {"X": X, "z1": z1, "a1": a1, "mask1": mask1, "z2": z2, "a2": a2, "mask2": mask2, "z3": z3, "p": probs}
        return probs, cache

    def backward_and_step(self, cache: Dict[str, np.ndarray], y_batch: np.ndarray) -> None:
        m = float(len(y_batch))
        y_col = y_batch.reshape(-1, 1).astype(np.float32)
        p = cache["p"]

        # Gradient of weighted binary cross-entropy w.r.t. output logit z3.
        if self.pos_weight == 1.0:
            dz3 = (p - y_col) / m
        else:
            dz3 = ((p - y_col) * np.where(y_col == 1.0, self.pos_weight, 1.0)) / m

        dW3 = cache["a2"].T @ dz3 + self.l2_lambda * self.params["W3"]
        db3 = np.sum(dz3, axis=0, keepdims=True)

        da2 = dz3 @ self.params["W3"].T
        da2 = da2 * cache["mask2"]
        dz2 = da2 * (cache["z2"] > 0.0).astype(np.float32)
        dW2 = cache["a1"].T @ dz2 + self.l2_lambda * self.params["W2"]
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ self.params["W2"].T
        da1 = da1 * cache["mask1"]
        dz1 = da1 * (cache["z1"] > 0.0).astype(np.float32)
        dW1 = cache["X"].T @ dz1 + self.l2_lambda * self.params["W1"]
        db1 = np.sum(dz1, axis=0, keepdims=True)

        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}

        # Adam update.
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        bias_corr1 = 1.0 - beta1 ** self.t
        bias_corr2 = 1.0 - beta2 ** self.t
        for k, grad in grads.items():
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * grad
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (grad * grad)
            m_hat = self.m[k] / bias_corr1
            v_hat = self.v[k] / bias_corr2
            self.params[k] -= (self.lr * m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs, _ = self.forward(X, training=False)
        return probs.ravel()

    def local_attributions(self, x_vec: np.ndarray) -> Tuple[float, np.ndarray]:
        """Exact input × gradient attribution w.r.t. the pre-sigmoid spam logit."""
        x = x_vec.reshape(1, -1).astype(np.float32)
        probs, cache = self.forward(x, training=False)
        # d(z3)/d(a2) = W3^T
        dz2 = (self.params["W3"].T) * (cache["z2"] > 0.0).astype(np.float32)
        da1 = dz2 @ self.params["W2"].T
        dz1 = da1 * (cache["z1"] > 0.0).astype(np.float32)
        grad_x = (dz1 @ self.params["W1"].T).ravel()
        return float(probs.ravel()[0]), (x.ravel() * grad_x)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 35,
        batch_size: int = 64,
        patience: int = 6,
    ) -> Tuple[List[Dict], int]:
        n_train = len(y_train)
        history: List[Dict] = []
        best_val_loss = float("inf")
        best_epoch = 0
        best_params = {k: v.copy() for k, v in self.params.items()}
        no_improve = 0

        for epoch in range(1, epochs + 1):
            perm = self.rng.permutation(n_train)
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                _, cache = self.forward(X_train[idx], training=True)
                self.backward_and_step(cache, y_train[idx])

            train_probs = self.predict_proba(X_train)
            val_probs = self.predict_proba(X_val)

            train_loss = binary_cross_entropy(y_train, train_probs, pos_weight=self.pos_weight)
            val_loss = binary_cross_entropy(y_val, val_probs, pos_weight=self.pos_weight)

            # Track accuracy, precision, recall, F1 at 0.50 during training.
            val_pred = (val_probs >= 0.50).astype(np.int64)
            cm = confusion_matrix_np(y_val, val_pred)
            tp, fp, fn, tn = cm["tp"], cm["fp"], cm["fn"], cm["tn"]
            val_acc = (tp + tn) / max(tp + fp + fn + tn, 1)
            val_prec = tp / (tp + fp) if (tp + fp) else 0.0
            val_rec = tp / (tp + fn) if (tp + fn) else 0.0
            val_f1 = (2.0 * val_prec * val_rec / (val_prec + val_rec)) if (val_prec + val_rec) else 0.0

            train_pred = (train_probs >= 0.50).astype(np.int64)
            t_acc = float(np.mean(train_pred == y_train))

            history.append({
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "train_acc": round(t_acc, 4),
                "val_acc": round(val_acc, 4),
                "val_precision": round(val_prec, 4),
                "val_recall": round(val_rec, 4),
                "val_f1": round(val_f1, 4),
            })

            print(
                f"  Epoch {epoch:02d}/{epochs} | "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
                f"val_acc={val_acc:.4f} val_P={val_prec:.4f} val_R={val_rec:.4f} val_F1={val_f1:.4f}"
            )

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_epoch = epoch
                best_params = {k: v.copy() for k, v in self.params.items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"  Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}, val_loss={best_val_loss:.4f})")
                    break

        self.params = best_params
        return history, best_epoch

    def save(self, path: Path, metadata: Dict | None = None) -> None:
        arrays = dict(self.params)
        if metadata:
            arrays["meta_json"] = np.array([json.dumps(metadata)])
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> "TwoLayerMLP":
        data = np.load(path, allow_pickle=False)
        W1 = data["W1"]
        W2 = data["W2"]
        model = cls(input_dim=W1.shape[0], hidden1=W1.shape[1], hidden2=W2.shape[1])
        for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
            model.params[k] = data[k].astype(np.float32)
        return model


def format_report(metrics_bundle: Dict) -> str:
    """Create a clean, comprehensive plain-text report for output.txt."""
    audit = metrics_bundle["dataset_audit"]
    splits = metrics_bundle["splits"]
    nn_cfg = metrics_bundle["nn_config"]
    models = metrics_bundle["models"]
    lines = [
        "=" * 78,
        "SCAM MESSAGE DETECTOR — PURE NUMPY/PANDAS TRAINING & EVALUATION REPORT",
        "=" * 78,
        f"Timestamp          : {metrics_bundle['trained_at']}",
        f"Training Time (s)  : {metrics_bundle['training_seconds']:.2f}",
        f"Modelling Stack    : NumPy {np.__version__}, pandas {pd.__version__} (NO scikit-learn / TensorFlow)",
        "",
        "1. DATASET & ENCODING AUDIT",
        "-" * 78,
        f"File               : {audit['file_path']} ({audit['file_size_bytes']:,} bytes)",
        f"Encoding Tests     : " + ", ".join(f"{k}={v}" for k, v in audit["encoding_audit"].items()),
        f"Chosen Encoding    : {audit['chosen_encoding']}",
        f"Raw Shape          : {audit['raw_shape'][0]:,} rows x {audit['raw_shape'][1]} cols {audit['raw_columns']}",
        f"Non-null per Col   : {audit['non_null_per_col']}",
        f"Overflow Merged    : {audit['overflow_rows_reconstructed']} rows reconstructed from Unnamed: 2/3/4",
        f"Text Fixes         : {audit['mojibake_pound_rows_fixed']} rows mojibake 'å£' -> '£', "
        f"{audit['html_entity_rows_unescaped']} rows HTML entities unescaped",
        f"Duplicates Removed : {audit['duplicates_removed_total']} total "
        f"({audit['exact_raw_duplicates']} exact raw + {audit['extra_whitespace_or_case_duplicates']} whitespace/case)",
        f"Label Conflicts    : {audit['conflicting_label_messages']}",
        f"Clean Dataset      : {audit['clean_rows']:,} unique messages "
        f"(ham={audit['clean_class_counts'].get('ham', 0):,}, "
        f"spam={audit['clean_class_counts'].get('spam', 0):,}, "
        f"spam rate={audit['spam_rate_pct']}%)",
        f"Avg Length (chars) : ham={audit['avg_chars_ham']}, spam={audit['avg_chars_spam']}",
        f"Avg Length (words) : ham={audit['avg_words_ham']}, spam={audit['avg_words_spam']}",
        "",
        "2. STRATIFIED SPLIT & TF-IDF VECTORIZER (FIT ON TRAIN ONLY)",
        "-" * 78,
        f"Train Split        : {splits['train']['total']:,} rows (ham={splits['train']['ham']:,}, spam={splits['train']['spam']:,}, {splits['train']['spam_pct']}% spam)",
        f"Validation Split   : {splits['val']['total']:,} rows (ham={splits['val']['ham']:,}, spam={splits['val']['spam']:,}, {splits['val']['spam_pct']}% spam)",
        f"Test Split         : {splits['test']['total']:,} rows (ham={splits['test']['ham']:,}, spam={splits['test']['spam']:,}, {splits['test']['spam_pct']}% spam)",
        f"Vocabulary Size    : {metrics_bundle['tfidf_config']['vocab_size']:,} terms "
        f"(ngram_range={tuple(metrics_bundle['tfidf_config']['ngram_range'])}, "
        f"min_df={metrics_bundle['tfidf_config']['min_df']}, sublinear_tf={metrics_bundle['tfidf_config']['sublinear_tf']})",
        "Leakage Check      : Vocab & IDF fit strictly on Train. Hyperparameters & threshold tuned on Validation only.",
        "",
        "3. NEURAL NETWORK ARCHITECTURE & TRAINING",
        "-" * 78,
        f"Architecture       : Input({nn_cfg['input_dim']}) -> Dense({nn_cfg['hidden1']}, ReLU, Dropout {nn_cfg['dropout1']}) "
        f"-> Dense({nn_cfg['hidden2']}, ReLU, Dropout {nn_cfg['dropout2']}) -> Dense(1, Sigmoid)",
        f"Parameters         : {nn_cfg['parameter_count']:,}",
        f"Optimizer          : Adam (lr={nn_cfg['lr']}, L2={nn_cfg['l2_lambda']}, batch_size={nn_cfg['batch_size']})",
        f"Best Epoch         : {nn_cfg['best_epoch']} / {nn_cfg['epochs_run']} (early stopping patience={nn_cfg['patience']})",
        f"Selected Threshold : {nn_cfg['best_threshold']:.2f} (tuned on Validation F1 = {nn_cfg['best_val_f1']:.4f})",
        "",
        "4. HELD-OUT TEST SET COMPARISON",
        "-" * 78,
        f"{'Model':<32} {'Thresh':>6} {'Acc':>7} {'Prec':>7} {'Recall':>7} {'F1':>7} {'ROC-AUC':>8} {'PR-AUC':>8} {'TP/FP/FN/TN':>16}",
        "-" * 106,
    ]
    for name, m in [
        ("Majority Baseline (always ham)", models["majority"]["test"]),
        (f"Multinomial NB (alpha={metrics_bundle['nb_config']['best_alpha']})", models["naive_bayes"]["test"]),
        ("2-Layer NN (threshold=0.50)", models["neural_net"]["test_at_05"]),
        (f"2-Layer NN (val-tuned t={nn_cfg['best_threshold']:.2f})", models["neural_net"]["test"]),
    ]:
        cm = m["confusion_matrix"]
        cm_str = f"{cm['tp']}/{cm['fp']}/{cm['fn']}/{cm['tn']}"
        lines.append(
            f"{name:<32} {m['threshold']:>6.2f} {m['accuracy']:>7.4f} {m['precision']:>7.4f} "
            f"{m['recall']:>7.4f} {m['f1']:>7.4f} {m['roc_auc']:>8.4f} {m['pr_auc']:>8.4f} {cm_str:>16}"
        )

    lines.extend([
        "",
        "5. TOP SPAM-ASSOCIATED TF-IDF TERMS (TRAIN SET LOG-ODDS)",
        "-" * 78,
        ", ".join(f"{t['display']} ({t['score']:.2f})" for t in metrics_bundle["top_spam_terms"][:18]),
        "",
        "6. TOP HAM-ASSOCIATED TF-IDF TERMS (TRAIN SET LOG-ODDS)",
        "-" * 78,
        ", ".join(f"{t['display']} ({t['score']:.2f})" for t in metrics_bundle["top_ham_terms"][:18]),
        "",
        "7. TEST SET ERROR ANALYSIS (2-LAYER NN, VAL-TUNED THRESHOLD)",
        "-" * 78,
        f"False Positives ({len(metrics_bundle['errors']['false_positives'])} shown):",
    ])
    for err in metrics_bundle["errors"]["false_positives"]:
        lines.append(f"  [p={err['prob']:.3f}] {err['text']}")
    lines.append(f"False Negatives ({len(metrics_bundle['errors']['false_negatives'])} shown):")
    for err in metrics_bundle["errors"]["false_negatives"]:
        lines.append(f"  [p={err['prob']:.3f}] {err['text']}")
    lines.append("=" * 78)
    return "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1) Loading and cleaning spam.csv...")
    df, audit = load_and_clean_dataset(DATA_PATH)
    print(f"   Encoding chosen: {audit['chosen_encoding']}")
    print(f"   Raw rows: {audit['raw_shape'][0]:,} | Duplicates removed: {audit['duplicates_removed_total']} | Clean rows: {audit['clean_rows']:,}")
    print(f"   Overflow rows reconstructed: {audit['overflow_rows_reconstructed']} | Spam rate: {audit['spam_rate_pct']}%")

    texts = df["text"].tolist()
    y = df["y"].to_numpy(dtype=np.int64)

    print("2) Creating stratified 70/15/15 train/val/test split...")
    train_idx, val_idx, test_idx = stratified_split(y, train_ratio=0.70, val_ratio=0.15, seed=SEED)
    X_train_txt = [texts[i] for i in train_idx]
    X_val_txt = [texts[i] for i in val_idx]
    X_test_txt = [texts[i] for i in test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    splits_info = {}
    for split_name, arr in (("train", y_train), ("val", y_val), ("test", y_test)):
        n_spam = int(np.sum(arr == 1))
        n_ham = int(np.sum(arr == 0))
        splits_info[split_name] = {
            "total": int(len(arr)),
            "ham": n_ham,
            "spam": n_spam,
            "spam_pct": round(100.0 * n_spam / max(len(arr), 1), 2),
        }
        print(f"   {split_name:<5}: {len(arr):,} rows (ham={n_ham:,}, spam={n_spam:,})")

    print("3) Fitting TF-IDF vectorizer strictly on training data...")
    vectorizer = TfidfVectorizerNP(max_features=4000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    X_train_tfidf = vectorizer.fit_transform(X_train_txt)
    X_val_tfidf = vectorizer.transform(X_val_txt)
    X_test_tfidf = vectorizer.transform(X_test_txt)

    X_train_cnt = vectorizer.transform_counts(X_train_txt)
    X_val_cnt = vectorizer.transform_counts(X_val_txt)
    X_test_cnt = vectorizer.transform_counts(X_test_txt)
    print(f"   Vocabulary size: {len(vectorizer.vocab):,} | TF-IDF train shape: {X_train_tfidf.shape}")

    print("4) Evaluating Majority-Class Baseline...")
    maj_test_probs = np.zeros(len(y_test), dtype=np.float32)
    maj_test_metrics = compute_classification_metrics(y_test, maj_test_probs, threshold=0.50)

    print("5) Training & tuning Multinomial Naive Bayes Baseline (on train counts, tuned on val)...")
    best_alpha = 1.0
    best_nb_val_f1 = -1.0
    best_nb_model = None
    alpha_search = []
    for alpha in (0.1, 0.25, 0.5, 1.0):
        nb = MultinomialNBNP(alpha=alpha).fit(X_train_cnt, y_train)
        vp = nb.predict_proba(X_val_cnt)
        vm = compute_classification_metrics(y_val, vp, threshold=0.50)
        alpha_search.append({"alpha": alpha, "val_precision": vm["precision"], "val_recall": vm["recall"], "val_f1": vm["f1"]})
        if vm["f1"] > best_nb_val_f1:
            best_nb_val_f1 = vm["f1"]
            best_alpha = alpha
            best_nb_model = nb
    assert best_nb_model is not None
    nb_val_probs = best_nb_model.predict_proba(X_val_cnt)
    nb_test_probs = best_nb_model.predict_proba(X_test_cnt)
    nb_val_metrics = compute_classification_metrics(y_val, nb_val_probs, threshold=0.50)
    nb_test_metrics = compute_classification_metrics(y_test, nb_test_probs, threshold=0.50)
    _, nb_roc_fpr, nb_roc_tpr = compute_roc_curve(y_test, nb_test_probs)
    _, nb_pr_rec, nb_pr_prec = compute_pr_curve(y_test, nb_test_probs)
    print(f"   Best NB alpha={best_alpha} | test P={nb_test_metrics['precision']:.4f} R={nb_test_metrics['recall']:.4f} F1={nb_test_metrics['f1']:.4f}")

    print("6) Training 2-Hidden-Layer Neural Network (pure NumPy, Adam, Dropout, L2, early stopping)...")
    mlp = TwoLayerMLP(
        input_dim=X_train_tfidf.shape[1],
        hidden1=128,
        hidden2=64,
        dropout1=0.35,
        dropout2=0.25,
        lr=7e-4,
        l2_lambda=4e-4,
        pos_weight=1.0,
        seed=SEED,
    )
    history, best_epoch = mlp.fit(
        X_train_tfidf, y_train, X_val_tfidf, y_val, epochs=35, batch_size=64, patience=7
    )

    nn_val_probs = mlp.predict_proba(X_val_tfidf)
    nn_test_probs = mlp.predict_proba(X_test_tfidf)

    best_threshold, best_val_f1 = find_best_threshold(y_val, nn_val_probs)
    nn_val_metrics = compute_classification_metrics(y_val, nn_val_probs, threshold=best_threshold)
    nn_test_at_05 = compute_classification_metrics(y_test, nn_test_probs, threshold=0.50)
    nn_test_metrics = compute_classification_metrics(y_test, nn_test_probs, threshold=best_threshold)
    _, nn_roc_fpr, nn_roc_tpr = compute_roc_curve(y_test, nn_test_probs)
    _, nn_pr_rec, nn_pr_prec = compute_pr_curve(y_test, nn_test_probs)
    threshold_sweep_test = compute_threshold_sweep(y_test, nn_test_probs)

    print(
        f"   2-Layer NN (t=0.50) test  : P={nn_test_at_05['precision']:.4f} "
        f"R={nn_test_at_05['recall']:.4f} F1={nn_test_at_05['f1']:.4f} ROC-AUC={nn_test_at_05['roc_auc']:.4f}"
    )
    print(
        f"   2-Layer NN (t={best_threshold:.2f}) test  : P={nn_test_metrics['precision']:.4f} "
        f"R={nn_test_metrics['recall']:.4f} F1={nn_test_metrics['f1']:.4f} ROC-AUC={nn_test_metrics['roc_auc']:.4f}"
    )

    # Top spam & ham terms from NB log-odds on training set.
    inv_vocab = vectorizer.inverse_vocab()
    log_odds = best_nb_model.log_odds_ratio()
    top_spam_idx = np.argsort(-log_odds)[:25]
    top_ham_idx = np.argsort(log_odds)[:25]
    top_spam_terms = [
        {"token": inv_vocab[i], "display": pretty_token(inv_vocab[i]), "score": round(float(log_odds[i]), 3)}
        for i in top_spam_idx
    ]
    top_ham_terms = [
        {"token": inv_vocab[i], "display": pretty_token(inv_vocab[i]), "score": round(float(log_odds[i]), 3)}
        for i in top_ham_idx
    ]

    # Real held-out test-set error analysis.
    nn_test_pred = (nn_test_probs >= best_threshold).astype(np.int64)
    fp_list, fn_list = [], []
    for i in range(len(y_test)):
        if y_test[i] == 0 and nn_test_pred[i] == 1:
            fp_list.append({"text": X_test_txt[i], "prob": round(float(nn_test_probs[i]), 4)})
        elif y_test[i] == 1 and nn_test_pred[i] == 0:
            fn_list.append({"text": X_test_txt[i], "prob": round(float(nn_test_probs[i]), 4)})
    fp_list.sort(key=lambda d: -d["prob"])
    fn_list.sort(key=lambda d: d["prob"])

    elapsed = time.perf_counter() - t0

    # Save artifacts.
    vectorizer.save(ARTIFACTS_DIR / "vectorizer.json")
    mlp.save(
        ARTIFACTS_DIR / "model.npz",
        metadata={"best_threshold": best_threshold, "best_epoch": best_epoch, "vocab_size": len(vectorizer.vocab)},
    )
    np.savez_compressed(
        ARTIFACTS_DIR / "nb_baseline.npz",
        log_prior=best_nb_model.log_prior_,
        log_likelihood=best_nb_model.log_likelihood_,
        alpha=np.array([best_alpha], dtype=np.float32),
    )

    # Save a small, realistic sample CSV for the Batch CSV Scanner page (using held-out test set rows).
    sample_indices = list(np.where(y_test == 1)[0][:6]) + list(np.where(y_test == 0)[0][:9])
    sample_df = pd.DataFrame({
        "message": [X_test_txt[i] for i in sample_indices],
        "expected_label": ["spam" if y_test[i] == 1 else "ham" for i in sample_indices],
    }).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    sample_df.to_csv(ARTIFACTS_DIR / "sample_batch.csv", index=False, encoding="utf-8")

    metrics_bundle = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "training_seconds": round(elapsed, 2),
        "seed": SEED,
        "dataset_audit": audit,
        "splits": splits_info,
        "tfidf_config": {
            "vocab_size": len(vectorizer.vocab),
            "max_features": vectorizer.max_features,
            "min_df": vectorizer.min_df,
            "ngram_range": list(vectorizer.ngram_range),
            "sublinear_tf": vectorizer.sublinear_tf,
        },
        "nb_config": {
            "best_alpha": best_alpha,
            "alpha_search": alpha_search,
        },
        "nn_config": {
            "input_dim": mlp.input_dim,
            "hidden1": mlp.hidden1,
            "hidden2": mlp.hidden2,
            "dropout1": mlp.dropout1,
            "dropout2": mlp.dropout2,
            "lr": mlp.lr,
            "l2_lambda": mlp.l2_lambda,
            "pos_weight": mlp.pos_weight,
            "batch_size": 64,
            "patience": 7,
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "best_threshold": best_threshold,
            "best_val_f1": best_val_f1,
            "parameter_count": mlp.parameter_count(),
        },
        "training_history": history,
        "models": {
            "majority": {
                "test": maj_test_metrics,
            },
            "naive_bayes": {
                "val": nb_val_metrics,
                "test": nb_test_metrics,
                "roc_curve": {"fpr": nb_roc_fpr, "tpr": nb_roc_tpr},
                "pr_curve": {"recall": nb_pr_rec, "precision": nb_pr_prec},
            },
            "neural_net": {
                "val": nn_val_metrics,
                "test_at_05": nn_test_at_05,
                "test": nn_test_metrics,
                "roc_curve": {"fpr": nn_roc_fpr, "tpr": nn_roc_tpr},
                "pr_curve": {"recall": nn_pr_rec, "precision": nn_pr_prec},
                "threshold_sweep_test": threshold_sweep_test,
            },
        },
        "top_spam_terms": top_spam_terms,
        "top_ham_terms": top_ham_terms,
        "errors": {
            "false_positives": fp_list[:10],
            "false_negatives": fn_list[:10],
        },
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics_bundle, indent=2), encoding="utf-8")

    report = format_report(metrics_bundle)
    OUTPUT_TXT_PATH.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved artifacts to {ARTIFACTS_DIR.resolve()} and report to {OUTPUT_TXT_PATH.resolve()}")


if __name__ == "__main__":
    main()
