"""Download, verify and load the raw LendingClub 2007-2011 loan file.

Usage:
    python -m src.data_loader --download   # fetch raw files into data/raw/
    python -m src.data_loader              # verify and print a structural summary
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request

import pandas as pd

from src.config import DATA_RAW, DATASET_SOURCES, DICTIONARY_FILE, RAW_FILE

# Columns we rely on downstream. If any is missing the file is not the
# expected LendingClub LoanStats3a export.
REQUIRED_COLUMNS = [
    "loan_amnt", "funded_amnt", "term", "int_rate", "installment", "grade", "sub_grade",
    "emp_length", "home_ownership", "annual_inc", "verification_status", "issue_d",
    "loan_status", "purpose", "dti", "delinq_2yrs", "earliest_cr_line", "inq_last_6mths",
    "mths_since_last_delinq", "mths_since_last_record", "open_acc", "pub_rec", "revol_bal",
    "revol_util", "total_acc", "pub_rec_bankruptcies",
]

VALID_STATUSES = {
    "Fully Paid",
    "Charged Off",
    "Does not meet the credit policy. Status:Fully Paid",
    "Does not meet the credit policy. Status:Charged Off",
}


def md5sum(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(force: bool = False) -> None:
    """Fetch the raw files listed in config.DATASET_SOURCES."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for name, meta in DATASET_SOURCES.items():
        dest = DATA_RAW / name
        if dest.exists() and not force:
            print(f"[skip] {dest} exists")
            continue
        print(f"[download] {meta['url']}")
        urllib.request.urlretrieve(meta["url"], dest)
        if meta["md5"] and md5sum(dest) != meta["md5"]:
            raise ValueError(f"Checksum mismatch for {name}: file differs from the validated copy")
    print("done")


def load_raw(path=RAW_FILE) -> pd.DataFrame:
    """Load the raw CSV and drop LendingClub's footer/summary rows.

    The public export ends with summary rows ("Total amount funded in policy
    code 1: ...") that have no loan_status; those are not loans.
    """
    df = pd.read_csv(path, low_memory=False)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Raw file is missing expected columns: {missing}")
    df = df[df["loan_status"].isin(VALID_STATUSES)].copy()
    return df.reset_index(drop=True)


def load_dictionary(path=DICTIONARY_FILE) -> pd.DataFrame:
    d = pd.read_excel(path, sheet_name="LoanStats")
    d.columns = ["field", "description"]
    d["field"] = d["field"].astype(str).str.strip()
    return d.dropna()


def verify(path=RAW_FILE) -> dict:
    raw = pd.read_csv(path, low_memory=False)
    loans = load_raw(path)
    summary = {
        "md5": md5sum(path),
        "md5_matches_validated_copy": md5sum(path) == DATASET_SOURCES["LoanStats3a.csv"]["md5"],
        "raw_rows": int(len(raw)),
        "raw_columns": int(raw.shape[1]),
        "loan_rows": int(len(loans)),
        "non_loan_rows_dropped": int(len(raw) - len(loans)),
        "issue_date_range": [str(loans["issue_d"].iloc[-1]), str(loans["issue_d"].iloc[0])],
        "loan_status_counts": loans["loan_status"].value_counts().to_dict(),
        "fully_empty_columns": int((raw.notna().sum() == 0).sum()),
    }
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.download:
        download(force=args.force)
    for k, v in verify().items():
        print(f"{k}: {v}")
