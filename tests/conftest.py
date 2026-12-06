import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import RAW_FILE  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    if not RAW_FILE.exists():
        pytest.skip("raw data not downloaded: run `python -m src.data_loader --download`")
    from src.data_loader import load_raw
    return load_raw()


@pytest.fixture(scope="session")
def clean_df(raw):
    from src.preprocessing import clean
    return clean(raw)


@pytest.fixture(scope="session")
def features(clean_df):
    from src.feature_engineering import add_features
    return add_features(clean_df)


@pytest.fixture
def applicant():
    return dict(loan_amnt=10000, term=36, int_rate=11.0, grade="B", sub_grade="B3",
                annual_inc=55000, emp_length=3, home_ownership="RENT",
                verification_status="Not Verified", purpose="credit_card", dti=12.0,
                delinq_2yrs=0, inq_last_6mths=1, mths_since_last_delinq=None, open_acc=8,
                total_acc=20, pub_rec=0, pub_rec_bankruptcies=0, revol_bal=9000,
                revol_util=45.0, credit_history_years=10)
