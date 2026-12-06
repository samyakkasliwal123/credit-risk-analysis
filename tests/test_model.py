"""Model training, artefact loading, prediction validity, reproducibility, SQL and dashboard."""
import sqlite3

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import CLEAN_FILE, DB_FILE, MODELS_DIR, REPORTS_DIR, TARGET
from src.feature_engineering import build_preprocessor, feature_lists
from src.preprocessing import temporal_split

needs_artifacts = pytest.mark.skipif(not (MODELS_DIR / "credit_risk_model.joblib").exists(),
                                     reason="run `python run_project.py` first")


def _fit_lr(train):
    num, cat = feature_lists()
    pipe = Pipeline([("pre", build_preprocessor()), ("model", LogisticRegression(C=0.1, max_iter=2000))])
    return pipe.fit(train[num + cat], train[TARGET])


def test_training_learns_signal_and_is_reproducible(features):
    tr, va, _ = temporal_split(features)
    p1 = _fit_lr(tr).predict_proba(va)[:, 1]
    p2 = _fit_lr(tr).predict_proba(va)[:, 1]
    assert np.array_equal(p1, p2)
    assert roc_auc_score(va[TARGET], p1) > 0.65


@needs_artifacts
def test_artifact_loads_and_scores_test_window():
    from src.prediction import load_model, score
    art = load_model()
    assert art["thresholds"]["low_upper"] < art["thresholds"]["high_lower"]
    df = pd.read_parquet(CLEAN_FILE)
    _, _, te = temporal_split(df)
    s = score(te, explain=False)
    p = s["probability_of_default"]
    assert p.notna().all() and p.between(0, 1).all()
    assert set(s["risk_category"]) == {"Low Risk", "Medium Risk", "High Risk"}
    auc = roc_auc_score(te[TARGET], p)
    assert abs(auc - __import__("json").load(open(REPORTS_DIR / "metrics.json"))["models"][art["model_name"]]["test"]["roc_auc"]) < 1e-3
    # bands are monotone in observed default rate
    r = te.assign(b=s["risk_category"].values).groupby("b")[TARGET].mean()
    assert r["Low Risk"] < r["Medium Risk"] < r["High Risk"]


@needs_artifacts
def test_single_applicant_prediction_and_explanation(applicant):
    from src.prediction import applicants_to_frame, explain_text, load_model, score
    r = score(applicants_to_frame([applicant])).iloc[0]
    assert 0 < r["probability_of_default"] < 1
    assert r["risk_category"] in {"Low Risk", "Medium Risk", "High Risk"}
    assert isinstance(r["_risk_factors"], list)
    assert "Decision support only" in explain_text(r, load_model()["thresholds"])


@needs_artifacts
def test_riskier_applicant_scores_higher(applicant):
    from src.prediction import applicants_to_frame, score
    risky = dict(applicant, term=60, int_rate=19.5, grade="E", sub_grade="E3", inq_last_6mths=5,
                 revol_util=95.0, purpose="small_business", annual_inc=30000)
    p = score(applicants_to_frame([applicant, risky]), explain=False)["probability_of_default"].values
    assert p[1] > p[0]


@needs_artifacts
def test_missing_optional_inputs_handled(applicant):
    from src.prediction import applicants_to_frame, score
    a = dict(applicant, emp_length=None, mths_since_last_delinq=None, revol_util=None)
    p = score(applicants_to_frame([a]), explain=False)["probability_of_default"].iloc[0]
    assert 0 < p < 1


@pytest.mark.skipif(not DB_FILE.exists(), reason="run `python run_project.py` first")
def test_sql_queries_run():
    from src.sql_analysis import run_queries
    res = run_queries()
    assert len(res) >= 8
    with sqlite3.connect(DB_FILE) as con:
        n, rate = con.execute('SELECT COUNT(*), AVG("default") FROM loans').fetchone()
    assert n == 42535 and abs(rate - 0.1512) < 1e-3
    for name, (_, df) in res.items():
        assert len(df) > 0, name


@needs_artifacts
def test_dashboard_starts_and_all_sections_render():
    from streamlit.testing.v1 import AppTest
    from src.config import ROOT
    for i in range(5):
        at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180)
        at.run()
        at.sidebar.radio[0].set_value(at.sidebar.radio[0].options[i]).run()
        if i == 3:
            at.button[0].click().run()
            assert len(at.metric) == 3
        assert not at.exception, [e.message for e in at.exception]
