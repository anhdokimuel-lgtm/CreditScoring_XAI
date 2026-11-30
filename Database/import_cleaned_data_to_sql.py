import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Connectors.Connector import Connector

CLEANED_CSV_PATH = PROJECT_ROOT / "Data" / "credit_risk_cleaned.csv"


def to_nullable_float(val) -> float | None:
    return None if pd.isna(val) else float(val)


def import_cleaned_data(db: Connector, csv_path: Path, batch_size: int = 2000) -> None:
    existing = db.query_dataset("SELECT COUNT(*) AS cnt FROM loan_applications WHERE data_source = 'HISTORICAL';")
    if int(existing.loc[0, "cnt"]) > 0:
        print(f"Bang applicants da co {existing.loc[0, 'cnt']} ban ghi. Bo qua nap du lieu.")
        return

    df = pd.read_csv(csv_path)

    applicant_sql = """
        INSERT INTO applicants (
            person_age,
            person_income,
            person_home_ownership,
            person_emp_length,
            cb_person_default_on_file,
            cb_person_cred_hist_length
        )
        VALUES (%s, %s, %s, %s, %s, %s)
    """

    loan_sql = """
        INSERT INTO loan_applications (
            applicant_id,
            loan_intent,
            loan_grade,
            loan_amnt,
            loan_int_rate,
            loan_percent_income,
            loan_status,
            data_source
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """

    applicant_rows = [
        (
            int(row.person_age),
            float(row.person_income),
            str(row.person_home_ownership),
            to_nullable_float(row.person_emp_length),
            str(row.cb_person_default_on_file),
            int(row.cb_person_cred_hist_length),
        )
        for row in df.itertuples(index=False)
    ]

    for start in range(0, len(applicant_rows), batch_size):
        db.execute_many(applicant_sql, applicant_rows[start : start + batch_size])

    id_df = db.query_dataset("SELECT applicant_id FROM applicants ORDER BY applicant_id ASC;")
    applicant_ids = id_df["applicant_id"].tolist()

    loan_rows = [
        (
            int(applicant_ids[idx]),
            str(row.loan_intent),
            str(row.loan_grade),
            float(row.loan_amnt),
            to_nullable_float(row.loan_int_rate),
            float(row.loan_percent_income),
            int(row.loan_status),
            "HISTORICAL",
        )
        for idx, row in enumerate(df.itertuples(index=False))
    ]

    for start in range(0, len(loan_rows), batch_size):
        db.execute_many(loan_sql, loan_rows[start : start + batch_size])

    summary = db.query_dataset(
        """
        SELECT
            (SELECT COUNT(*) FROM applicants) AS total_applicants,
            (SELECT COUNT(*) FROM loan_applications) AS total_loans,
            (SELECT COUNT(*) FROM applicants WHERE person_emp_length IS NULL) AS null_emp_length,
            (SELECT COUNT(*) FROM loan_applications WHERE loan_int_rate IS NULL) AS null_int_rate,
            (SELECT ROUND(AVG(loan_status) * 100, 2) FROM loan_applications) AS default_rate_pct
        """
    )
    print("=== KET QUA NAP DU LIEU VAO MYSQL ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    connector = Connector(password="@Obama123")
    try:
        import_cleaned_data(connector, CLEANED_CSV_PATH)
    finally:
        connector.disconnect()