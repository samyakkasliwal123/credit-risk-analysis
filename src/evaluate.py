"""Model evaluation metrics and validation plots."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from sklearn.linear_model import LogisticRegression

from src.eda import BLUE, ORANGE, AQUA, GRAY, set_style

MODEL_COLORS = {"Logistic Regression": BLUE, "Decision Tree": GRAY,
                "Random Forest": AQUA, "XGBoost": ORANGE}


def ks_statistic(y_true, y_prob) -> float:
    """Kolmogorov-Smirnov: max distance between the score CDFs of defaulters and
    non-defaulters, equal to max(TPR - FPR) over all thresholds."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    edges = np.quantile(y_prob, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, y_prob, side="right") - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y_prob[m].mean() - y_true[m].mean())
    return float(ece)


def bootstrap_auc(y_true, probs: dict, n: int = 500, seed: int = 42) -> dict:
    """95% bootstrap intervals for each model's ROC-AUC and for the paired
    difference of each model vs the first (baseline) model."""
    y = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    names = list(probs)
    draws = {k: [] for k in names}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        for k in names:
            draws[k].append(roc_auc_score(y[idx], np.asarray(probs[k])[idx]))
    out = {}
    base = np.array(draws[names[0]])
    for k in names:
        d = np.array(draws[k])
        out[k] = {"auc_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                  f"diff_vs_{names[0]}_ci95": [float(np.percentile(d - base, 2.5)),
                                               float(np.percentile(d - base, 97.5))]}
    return out


def best_f1_threshold(y_true, y_prob) -> float:
    p, r, t = precision_recall_curve(y_true, y_prob)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[np.nanargmax(f1[:-1])])


def classification_metrics(y_true, y_prob, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "ks": ks_statistic(y_true, y_prob),
        "gini": 2 * roc_auc_score(y_true, y_prob) - 1,
        "brier": brier_score_loss(y_true, y_prob),
        "ece": expected_calibration_error(y_true, y_prob),
        "flagged_share": float(y_pred.mean()),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def plot_roc(curves: dict, y_true, path):
    set_style()
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, prob in curves.items():
        fpr, tpr, _ = roc_curve(y_true, prob)
        ax.plot(fpr, tpr, lw=2, color=MODEL_COLORS.get(name, BLUE),
                label=f"{name} (AUC {roc_auc_score(y_true, prob):.3f})")
    ax.plot([0, 1], [0, 1], color="#cccccc", ls="--", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves - out-of-time test set (2011 H2)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(path); plt.close(fig)


def plot_pr(curves: dict, y_true, path):
    set_style()
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, prob in curves.items():
        p, r, _ = precision_recall_curve(y_true, prob)
        ax.plot(r, p, lw=2, color=MODEL_COLORS.get(name, BLUE),
                label=f"{name} (AP {average_precision_score(y_true, prob):.3f})")
    ax.axhline(np.mean(y_true), color="#cccccc", ls="--", lw=1, label="No-skill (base rate)")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-recall - test set")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path); plt.close(fig)


def plot_calibration(curves: dict, y_true, path):
    set_style()
    fig, ax = plt.subplots(figsize=(5.5, 5))
    lim = 0.0
    for name, prob in curves.items():
        frac, mean = calibration_curve(y_true, prob, n_bins=10, strategy="quantile")
        lim = max(lim, float(mean.max()), float(frac.max()))
        ax.plot(mean, frac, marker="o", ms=6, lw=2, color=MODEL_COLORS.get(name, BLUE), label=name)
    lim = round(lim + 0.05, 2)
    ax.plot([0, lim], [0, lim], color="#cccccc", ls="--", lw=1, label="Perfect calibration")
    ax.set_xlabel("Mean predicted PD"); ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration (reliability) - test set")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path); plt.close(fig)


def plot_confusion(m: dict, title: str, path):
    set_style()
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j] / cm.sum():.1%})", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "#191919", fontsize=10)
    ax.set_xticks([0, 1], ["Pred: repay", "Pred: default"])
    ax.set_yticks([0, 1], ["Actual: repaid", "Actual: default"])
    ax.grid(False); ax.set_title(title, fontsize=10)
    fig.savefig(path); plt.close(fig)


def plot_feature_importance(imp: pd.Series, title: str, path, top: int = 15):
    set_style()
    imp = imp.sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh(imp.index, imp.values, color=BLUE, height=0.6)
    ax.set_xlabel("Mean |SHAP value| (log-odds)"); ax.set_title(title)
    fig.savefig(path); plt.close(fig)


def band_table(y_true, prob, bands) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y_true), "band": np.asarray(bands), "pd": np.asarray(prob)})
    t = df.groupby("band").agg(loans=("y", "size"), defaults=("y", "sum"),
                               observed_default_rate=("y", "mean"), mean_predicted_pd=("pd", "mean"))
    t["share_of_loans"] = t["loans"] / t["loans"].sum()
    t["share_of_defaults"] = t["defaults"] / t["defaults"].sum()
    order = [b for b in ["Low Risk", "Medium Risk", "High Risk"] if b in t.index]
    return t.loc[order]


class PlattCalibrator:
    """Logistic recalibration of a model's raw score, fit on the validation window."""

    def fit(self, raw_prob, y):
        z = self._logit(raw_prob).reshape(-1, 1)
        self.lr_ = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
        return self

    def transform(self, raw_prob):
        return self.lr_.predict_proba(self._logit(raw_prob).reshape(-1, 1))[:, 1]

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
