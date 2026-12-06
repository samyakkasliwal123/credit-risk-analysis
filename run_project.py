"""Run the full pipeline end to end.

    python run_project.py              # everything (download if missing -> EDA -> train -> score -> SQL)
    python run_project.py --skip-train # reuse the saved model
"""
from __future__ import annotations

import argparse
import time

from src.config import CLEAN_FILE, RAW_FILE


def step(name):
    print(f"\n=== {name} ===", flush=True)
    return time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    from src import data_loader
    t = step("1. Data acquisition & verification")
    if not RAW_FILE.exists():
        data_loader.download()
    for k, v in data_loader.verify().items():
        print(f"  {k}: {v}")

    if not args.skip_train:
        from src import train
        t = step("2-4. Cleaning, feature engineering, model training & validation")
        m = train.main()
        print(f"  champion: {m['champion']}  ({time.time() - t:.0f}s)")

    import pandas as pd
    from src.eda import run_eda
    t = step("5. Exploratory data analysis")
    s = run_eda(pd.read_parquet(CLEAN_FILE))
    print(f"  {s['n_loans']:,} loans, default rate {s['default_rate']:.2%}")

    from src import prediction
    t = step("6. Applicant scoring & explanations")
    print(f"  wrote {prediction.write_assessments()}")

    from src import sql_analysis
    t = step("7. SQL database & queries")
    sql_analysis.main()
    print("  wrote reports/sql_results.md")
    print("\nDone. Launch the dashboard with:  streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
