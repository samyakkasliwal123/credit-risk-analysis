"""Central configuration: paths, constants and the dataset provenance record."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SQL_DIR = ROOT / "sql"

RAW_FILE = DATA_RAW / "LoanStats3a.csv"
DICTIONARY_FILE = DATA_RAW / "LCDataDictionary.xlsx"
CLEAN_FILE = DATA_PROCESSED / "loans_clean.parquet"
DB_FILE = DATA_PROCESSED / "credit_risk.db"

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Dataset provenance. LendingClub originally published LoanStats3a.csv
# (loans issued 2007-2011) at resources.lendingclub.com; LendingClub has since
# withdrawn the public download. The unmodified file is mirrored in the public
# code repository of O'Reilly's "Hands-On Unsupervised Learning Using Python"
# (A. Patel). The checksum below is the file this project was built on.
# ---------------------------------------------------------------------------
DATASET_SOURCES = {
    "LoanStats3a.csv": {
        "url": "https://raw.githubusercontent.com/aapatel09/handson-unsupervised-learning/"
               "master/datasets/lending_club_data/LoanStats3a.csv",
        "md5": "76c7879a91501dba47970338c5a6e3a4",
    },
    "LCDataDictionary.xlsx": {
        "url": "https://raw.githubusercontent.com/aapatel09/handson-unsupervised-learning/"
               "master/datasets/lending_club_data/LCDataDictionary.xlsx",
        "md5": None,
    },
}

# Temporal validation windows (by loan issue date).
TRAIN_END = "2010-12-31"      # train: Jun-2007 .. Dec-2010
VALID_END = "2011-06-30"      # validation: Jan-2011 .. Jun-2011
#                               test: Jul-2011 .. Dec-2011

TARGET = "default"
