"""Data loading, cleaning, feature generation and leakage checks."""
import numpy as np
import pandas as pd

from src.config import TARGET
from src.data_loader import REQUIRED_COLUMNS, md5sum
from src.config import DATASET_SOURCES, RAW_FILE
from src.feature_engineering import NUMERIC_FEATURES, CATEGORICAL_FEATURES, build_preprocessor
from src.preprocessing import LEAKAGE_COLUMNS, assert_no_leakage, temporal_split


def test_raw_file_is_the_validated_copy():
    assert md5sum(RAW_FILE) == DATASET_SOURCES["LoanStats3a.csv"]["md5"]


def test_load_raw_drops_footer_rows(raw):
    assert len(raw) == 42535
    assert raw["loan_status"].notna().all()
    assert set(REQUIRED_COLUMNS) <= set(raw.columns)


def test_clean_target_and_types(clean_df):
    assert set(clean_df[TARGET].unique()) == {0, 1}
    assert clean_df["loan_ref"].is_unique
    assert pd.api.types.is_datetime64_any_dtype(clean_df["issue_d"])
    assert clean_df["int_rate"].between(1, 40).all()
    assert set(clean_df["term"].unique()) == {36, 60}
    assert clean_df["emp_length"].dropna().between(0, 10).all()
    assert (clean_df["earliest_cr_line"].dropna() <= clean_df.loc[clean_df["earliest_cr_line"].notna(), "issue_d"]).all()
    assert not clean_df.duplicated(subset=[c for c in clean_df.columns if c != "loan_ref"]).any()


def test_class_imbalance_is_as_expected(clean_df):
    rate = clean_df[TARGET].mean()
    assert 0.14 < rate < 0.16  # ~15% charged off: imbalanced, handled via PR-AUC/thresholds/weights


def test_engineered_features(features):
    f = features
    assert np.allclose(f["loan_to_income"], f["loan_amnt"] / f["annual_inc"], equal_nan=True)
    assert np.allclose(f["installment_to_income"], f["installment"] / (f["annual_inc"] / 12), equal_nan=True)
    assert (f["dti_incl_new_loan"].dropna() >= f.loc[f["dti_incl_new_loan"].notna(), "dti"] - 1e-9).all()
    assert f["credit_history_years"].dropna().min() > 0
    assert set(f["utilization_band"].unique()) <= {"low", "moderate", "high", "very_high", "unknown"}
    assert set(f["ever_delinquent"].unique()) <= {0, 1}


def test_no_leakage_in_feature_set():
    feats = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert_no_leakage(feats)
    assert not set(feats) & set(LEAKAGE_COLUMNS)
    assert not any(c.startswith(("post_", "total_pymnt", "recover", "last_")) for c in feats)
    for c in ["zip_code", "addr_state", "emp_title"]:
        assert c not in feats


def test_leakage_guard_raises():
    import pytest
    with pytest.raises(AssertionError):
        assert_no_leakage(["loan_amnt", "total_pymnt"])
    with pytest.raises(AssertionError):
        assert_no_leakage(["loan_amnt", "post_total_pymnt"])


def test_temporal_split_is_out_of_time(features):
    tr, va, te = temporal_split(features)
    assert len(tr) + len(va) + len(te) == len(features)
    assert tr["issue_d"].max() < va["issue_d"].min()
    assert va["issue_d"].max() < te["issue_d"].min()


def test_preprocessor_fits_on_train_only_and_has_no_nans(features):
    tr, va, _ = temporal_split(features)
    pre = build_preprocessor().fit(tr)
    Xv = pre.transform(va)
    assert not np.isnan(Xv).any()
    # winsorisation bounds come from training data
    wins = pre.named_transformers_["num"].named_steps["winsorize"]
    assert wins.hi_[NUMERIC_FEATURES.index("annual_inc")] <= tr["annual_inc"].max()
