"""Train, tune, calibrate and compare default-prediction models with out-of-time validation.

Run:  python -m src.train
Outputs: models/*.joblib, reports/metrics.json, reports/model_comparison.csv,
         reports/tuning_results.csv, reports/figures/*.png
"""
from __future__ import annotations

import itertools
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import evaluate as ev
from src.evaluate import PlattCalibrator
from src.config import (CLEAN_FILE, DATA_PROCESSED, FIGURES_DIR, MODELS_DIR, RANDOM_STATE,
                        REPORTS_DIR, TARGET)
from src.data_loader import load_raw
from src.explainability import contributions, global_importance, make_explainer
from src.feature_engineering import add_features, build_preprocessor, feature_lists
from src.preprocessing import assert_no_leakage, clean, temporal_split

# ---------------------------------------------------------------------------
# Search spaces. Kept deliberately small: the validation set is a single
# out-of-time window, and a large grid would overfit it.
# ---------------------------------------------------------------------------
SEARCH = {
    "Logistic Regression": (
        lambda p: LogisticRegression(max_iter=3000, solver="lbfgs", **p),
        {"C": [0.01, 0.1, 1.0], "class_weight": [None, "balanced"]},
    ),
    "Decision Tree": (
        lambda p: DecisionTreeClassifier(random_state=RANDOM_STATE, **p),
        {"max_depth": [4, 6, 8], "min_samples_leaf": [50, 200], "class_weight": [None, "balanced"]},
    ),
    "Random Forest": (
        lambda p: RandomForestClassifier(n_estimators=400, max_features="sqrt", n_jobs=-1,
                                         random_state=RANDOM_STATE, **p),
        {"max_depth": [8, 12], "min_samples_leaf": [20, 50], "class_weight": [None, "balanced_subsample"]},
    ),
    "XGBoost": (
        lambda p: XGBClassifier(learning_rate=0.03, subsample=0.8, colsample_bytree=0.7,
                                reg_lambda=5.0, eval_metric="logloss", n_jobs=4, tree_method="hist",
                                random_state=RANDOM_STATE, **p),
        {"max_depth": [2, 3, 4], "n_estimators": [300, 600], "min_child_weight": [5, 20],
         "scale_pos_weight": [1.0, 3.0]},
    ),
}
SIMPLICITY_ORDER = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]
PARSIMONY_MARGIN = 0.005  # prefer a simpler model if within this validation ROC-AUC


def _grid(space):
    keys = list(space)
    for vals in itertools.product(*[space[k] for k in keys]):
        yield dict(zip(keys, vals))


def prepare_data():
    raw = load_raw()
    df = add_features(clean(raw))
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CLEAN_FILE, index=False)
    return df


def portfolio_economics(train: pd.DataFrame) -> dict:
    """Average lifetime return on repaid loans (G) and loss on charged-off loans (L),
    from training-period cash flows. Break-even PD p* solves p*.L = (1-p*).G."""
    ret = train["post_total_pymnt"] / train["post_funded_amnt"] - 1
    gain = float(ret[train[TARGET] == 0].mean())
    loss = float(-ret[train[TARGET] == 1].mean())
    return {"avg_return_repaid": gain, "avg_loss_given_default": loss,
            "breakeven_pd": gain / (gain + loss)}


def fit_family(name, Xtr, ytr, Xva, yva, include_lc_pricing=True, log=None):
    make, space = SEARCH[name]
    best = None
    for params in _grid(space):
        t0 = time.time()
        pipe = Pipeline([("pre", build_preprocessor(include_lc_pricing)), ("model", make(params))])
        pipe.fit(Xtr, ytr)
        pv = pipe.predict_proba(Xva)[:, 1]
        auc, ap = roc_auc_score(yva, pv), average_precision_score(yva, pv)
        if log is not None:
            log.append({"model": name, "lc_pricing": include_lc_pricing, "params": json.dumps(params),
                        "val_roc_auc": round(auc, 4), "val_pr_auc": round(ap, 4),
                        "fit_seconds": round(time.time() - t0, 1)})
        if best is None or auc > best["val_roc_auc"]:
            best = {"pipeline": pipe, "params": params, "val_roc_auc": auc, "val_pr_auc": ap}
    return best


def main():
    np.random.seed(RANDOM_STATE)
    MODELS_DIR.mkdir(exist_ok=True); FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = prepare_data()
    train, valid, test = temporal_split(df)
    num, cat = feature_lists(True)
    features = num + cat
    assert_no_leakage(features)
    raw_inputs = sorted(set(features) | {"issue_d", "earliest_cr_line", "mths_since_last_delinq",
                                         "mths_since_last_record"})
    ytr, yva, yte = train[TARGET].values, valid[TARGET].values, test[TARGET].values
    split_info = {k: {"loans": int(len(d)), "default_rate": round(float(d[TARGET].mean()), 4),
                      "from": str(d["issue_d"].min().date()), "to": str(d["issue_d"].max().date())}
                  for k, d in [("train", train), ("validation", valid), ("test", test)]}
    print("split:", split_info)

    log, results, test_probs = [], {}, {}
    for name in SIMPLICITY_ORDER:
        t0 = time.time()
        best = fit_family(name, train, ytr, valid, yva, log=log)
        pipe = best["pipeline"]
        cal = PlattCalibrator().fit(pipe.predict_proba(valid)[:, 1], yva)
        pv = cal.transform(pipe.predict_proba(valid)[:, 1])
        pt = cal.transform(pipe.predict_proba(test)[:, 1])
        thr = ev.best_f1_threshold(yva, pv)  # chosen on validation only
        results[name] = {
            "params": best["params"],
            "val_roc_auc_raw": best["val_roc_auc"],
            "validation": ev.classification_metrics(yva, pv, thr),
            "test": ev.classification_metrics(yte, pt, thr),
        }
        test_probs[name] = pt
        joblib.dump({"pipeline": pipe, "calibrator": cal}, MODELS_DIR / f"{name.lower().replace(' ', '_')}.joblib")
        print(f"{name}: {best['params']} val AUC {best['val_roc_auc']:.4f} "
              f"test AUC {results[name]['test']['roc_auc']:.4f} ({time.time() - t0:.0f}s)")

    # ---- champion selection: validation ROC-AUC with a parsimony rule ----------
    top = max(results, key=lambda n: results[n]["val_roc_auc_raw"])
    champion = next(n for n in SIMPLICITY_ORDER
                    if results[n]["val_roc_auc_raw"] >= results[top]["val_roc_auc_raw"] - PARSIMONY_MARGIN)
    print("champion:", champion)

    # ---- risk thresholds (validation window + training economics) ------------
    econ = portfolio_economics(train)
    champ = joblib.load(MODELS_DIR / f"{champion.lower().replace(' ', '_')}.joblib")
    pipe, cal = champ["pipeline"], champ["calibrator"]
    pv = cal.transform(pipe.predict_proba(valid)[:, 1])
    pt = cal.transform(pipe.predict_proba(test)[:, 1])
    thresholds = {
        "low_upper": round(float(ytr.mean()), 4),          # below the average training borrower
        "high_lower": round(float(econ["breakeven_pd"]), 4),  # expected loss > expected return
    }

    def band(p):
        return np.where(p < thresholds["low_upper"], "Low Risk",
                        np.where(p >= thresholds["high_lower"], "High Risk", "Medium Risk"))

    bands = {"validation": ev.band_table(yva, pv, band(pv)), "test": ev.band_table(yte, pt, band(pt))}
    cm_review = ev.classification_metrics(yte, pt, thresholds["low_upper"])
    cm_high = ev.classification_metrics(yte, pt, thresholds["high_lower"])

    # ---- sensitivity: champion family without LendingClub grade / rate --------
    nolc = fit_family(champion, train, ytr, valid, yva, include_lc_pricing=False, log=log)
    nolc_cal = PlattCalibrator().fit(nolc["pipeline"].predict_proba(valid)[:, 1], yva)
    nolc_pt = nolc_cal.transform(nolc["pipeline"].predict_proba(test)[:, 1])
    lr_nolc = fit_family("Logistic Regression", train, ytr, valid, yva, include_lc_pricing=False, log=log)
    sensitivity = {
        f"{champion} without grade/sub_grade/int_rate": {
            "test_roc_auc": roc_auc_score(yte, nolc_pt), "test_pr_auc": average_precision_score(yte, nolc_pt),
            "test_ks": ev.ks_statistic(yte, nolc_pt)},
        "Logistic Regression without grade/sub_grade/int_rate": {
            "test_roc_auc": roc_auc_score(yte, lr_nolc["pipeline"].predict_proba(test)[:, 1])},
        "Benchmark: sub_grade alone (rank of LC grade)": {
            "test_roc_auc": roc_auc_score(yte, test["sub_grade"].rank(method="dense"))},
        "Benchmark: int_rate alone": {"test_roc_auc": roc_auc_score(yte, test["int_rate"])},
    }

    # ---- explainability (global) -------------------------------------------
    bg = train.sample(500, random_state=RANDOM_STATE)
    explainer = make_explainer(pipe, bg)
    sample = test.sample(3000, random_state=RANDOM_STATE)
    contrib = contributions(pipe, explainer, sample, features)
    importance = global_importance(contrib)

    # ---- plots ------------------------------------------------------------------
    ev.plot_roc(test_probs, yte, FIGURES_DIR / "20_roc_curves.png")
    ev.plot_pr(test_probs, yte, FIGURES_DIR / "21_pr_curves.png")
    ev.plot_calibration(test_probs, yte, FIGURES_DIR / "22_calibration.png")
    ev.plot_confusion(results[champion]["test"], f"{champion} - test, F1-optimal threshold "
                      f"{results[champion]['test']['threshold']:.3f}", FIGURES_DIR / "23_confusion_f1.png")
    ev.plot_confusion(cm_high, f"{champion} - test, High-risk cut-off {thresholds['high_lower']:.3f}",
                      FIGURES_DIR / "24_confusion_high_risk.png")
    ev.plot_confusion(cm_review, f"{champion} - test, review cut-off {thresholds['low_upper']:.3f}",
                      FIGURES_DIR / "25_confusion_review.png")
    ev.plot_feature_importance(importance, f"Global feature importance - {champion} (SHAP)",
                               FIGURES_DIR / "26_shap_importance.png")

    # ---- persist ---------------------------------------------------------------
    artifact = {
        "model_name": champion, "pipeline": pipe, "calibrator": cal,
        "numeric_features": num, "categorical_features": cat, "raw_inputs": raw_inputs,
        "thresholds": thresholds, "economics": econ, "explainer_background": bg[features + [
            "issue_d", "earliest_cr_line", "mths_since_last_delinq", "mths_since_last_record"]],
        "trained_on": split_info["train"], "calibrated_on": split_info["validation"],
        "sklearn_version": __import__("sklearn").__version__,
    }
    joblib.dump(artifact, MODELS_DIR / "credit_risk_model.joblib")

    rows = []
    for n, r in results.items():
        rows.append({"model": n, "split": "validation", **r["validation"]})
        rows.append({"model": n, "split": "test", **r["test"]})
    comp = pd.DataFrame(rows)
    comp.round(4).to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(log).to_csv(REPORTS_DIR / "tuning_results.csv", index=False)
    importance.round(5).to_csv(REPORTS_DIR / "feature_importance.csv", header=["mean_abs_shap"])

    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, (np.floating, float)):
            return round(float(o), 4)
        if isinstance(o, np.integer):
            return int(o)
        return o

    metrics = _clean({
        "split": split_info, "champion": champion, "selection_rule":
            f"highest validation ROC-AUC; a simpler model is preferred if within {PARSIMONY_MARGIN}",
        "models": results, "thresholds": thresholds, "economics": econ,
        "risk_bands": {k: v.reset_index().to_dict("records") for k, v in bands.items()},
        "champion_test_at_review_cutoff": cm_review, "champion_test_at_high_cutoff": cm_high,
        "sensitivity_without_lc_pricing": sensitivity,
        "test_auc_bootstrap": ev.bootstrap_auc(yte, test_probs),
        "feature_importance_top15": importance.head(15).to_dict(),
    })
    with open(REPORTS_DIR / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2, default=str)
    print(json.dumps({k: metrics[k] for k in ["thresholds", "economics", "risk_bands",
                                              "sensitivity_without_lc_pricing"]}, indent=1, default=str))
    return metrics


if __name__ == "__main__":
    main()
