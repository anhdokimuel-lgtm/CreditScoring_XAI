from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "credit_risk_dataset.csv"
CLEANED_PATH = BASE_DIR / "credit_risk_cleaned.csv"


def clean_credit_dataset(raw_path: Path, output_path: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_path)
    n_raw = len(df)

    str_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        df[col] = df[col].str.strip()

    n_duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    valid_age = df["person_age"].between(18, 90)
    valid_emp = df["person_emp_length"].isna() | (
        (df["person_emp_length"] >= 0)
        & (df["person_emp_length"] <= 60)
        & (df["person_emp_length"] <= (df["person_age"] - 14))
    )
    valid_amounts = (df["person_income"] > 0) & (df["loan_amnt"] > 0)
    valid_rate = df["loan_int_rate"].isna() | (df["loan_int_rate"] > 0)
    valid_target = df["loan_status"].isin([0, 1])

    valid_mask = valid_age & valid_emp & valid_amounts & valid_rate & valid_target
    df_clean = df[valid_mask].reset_index(drop=True)

    df_clean.to_csv(output_path, index=False)

    print("=== KET QUA LAM SACH DU LIEU ===")
    print(f"So ban ghi goc: {n_raw}")
    print(f"Loai do trung lap: {n_duplicates}")
    print(f"Loai do tuoi ngoai [18, 90]: {(~valid_age).sum()}")
    print(f"Loai do tham nien GIGO: {(~valid_emp).sum()}")
    print(f"Loai do thu nhap/khoan vay/lai suat <= 0: {(~(valid_amounts & valid_rate)).sum()}")
    print(f"So ban ghi sach cuoi cung: {len(df_clean)} (tong loai: {n_raw - len(df_clean)})")
    print(f"Ty le vo no (loan_status=1): {df_clean['loan_status'].mean() * 100:.2f}%")
    print("\nGia tri thieu duoc giu lai de xu ly trong pipeline ML:")
    print(df_clean.isnull().sum()[df_clean.isnull().sum() > 0])
    print(f"\nDa luu file sach tai: {output_path}")

    return df_clean


if __name__ == "__main__":
    clean_credit_dataset(RAW_PATH, CLEANED_PATH)