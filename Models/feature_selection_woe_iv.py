import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Connectors.Connector import Connector


def load_historical_data(password: str) -> pd.DataFrame:
    sql = """
        SELECT
            a.person_age,
            a.person_income,
            a.person_home_ownership,
            a.person_emp_length,
            a.cb_person_default_on_file,
            a.cb_person_cred_hist_length,
            l.loan_intent,
            l.loan_grade,
            l.loan_amnt,
            l.loan_int_rate,
            l.loan_percent_income,
            l.loan_status
        FROM loan_applications l
        JOIN applicants a ON l.applicant_id = a.applicant_id
        WHERE l.data_source = 'HISTORICAL'
          AND l.loan_status IS NOT NULL
        ORDER BY l.loan_id ASC;
    """
    db = Connector(password=password)
    try:
        df = db.query_dataset(sql)
    finally:
        db.disconnect()

    numeric_cols = [
        "person_age",
        "person_income",
        "person_emp_length",
        "cb_person_cred_hist_length",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "loan_status",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def calculate_iv_for_feature(series: pd.Series, target: pd.Series, is_numeric: bool, bins: int = 10) -> float:
    if is_numeric:
        non_null = series.dropna()
        binned = pd.qcut(non_null, q=bins, duplicates="drop").astype(str)
        groups = pd.Series("MISSING", index=series.index, dtype="object")
        groups.loc[non_null.index] = binned
    else:
        groups = series.fillna("MISSING").astype(str)

    stats = pd.DataFrame({"group": groups, "target": target}).groupby("group")["target"].agg(
        total="count",
        bad="sum",
    )
    stats["good"] = stats["total"] - stats["bad"]

    total_bad = stats["bad"].sum()
    total_good = stats["good"].sum()

    dist_bad = (stats["bad"] + 0.5) / (total_bad + 0.5 * len(stats))
    dist_good = (stats["good"] + 0.5) / (total_good + 0.5 * len(stats))

    woe = np.log(dist_good / dist_bad)
    iv = ((dist_good - dist_bad) * woe).sum()
    return float(iv)


def interpret_iv(iv: float) -> str:
    if iv < 0.02:
        return "Khong du bao (Useless)"
    if iv < 0.1:
        return "Yeu (Weak)"
    if iv < 0.3:
        return "Trung binh (Medium)"
    if iv < 0.5:
        return "Manh (Strong)"
    return "Rat manh (Suspicious/Very Strong)"


def run_woe_iv_screening(password: str) -> pd.DataFrame:
    df = load_historical_data(password)
    X = df.drop(columns=["loan_status"])
    y = df["loan_status"].astype(int)

    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
    print(f"Ty le vo no Train: {y_train.mean() * 100:.2f}%\n")

    results = []
    for col in X_train.columns:
        is_num = pd.api.types.is_numeric_dtype(X_train[col])
        iv_val = calculate_iv_for_feature(X_train[col], y_train, is_numeric=is_num)
        results.append({
            "feature": col,
            "type": "numeric" if is_num else "categorical",
            "IV": round(iv_val, 4),
            "predictive_power": interpret_iv(iv_val),
        })

    iv_df = pd.DataFrame(results).sort_values(by="IV", ascending=False).reset_index(drop=True)
    print("=== BANG XEP HANG INFORMATION VALUE (TRAIN SET) ===")
    print(iv_df.to_string(index=False))
    return iv_df


if __name__ == "__main__":
    run_woe_iv_screening(password="@Obama123")