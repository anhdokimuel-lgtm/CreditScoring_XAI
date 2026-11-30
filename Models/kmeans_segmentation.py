import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Models.feature_selection_woe_iv import load_historical_data
from Models.model_classes import CustomerSegmenter
from Models.train_and_compare_models import split_train_val_test
from Utils.FileUtil import FileUtil

CLUSTER_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

SEGMENT_LABELS = {
    0: "LARGE_LOAN_HIGH_DTI",
    1: "MATURE_AFFLUENT_SEGMENT",
    2: "YOUNG_SMALL_LOAN",
}


def train_and_save_kmeans(password: str, output_path: Path) -> None:
    df = load_historical_data(password)
    X = df.drop(columns=["loan_status"])
    y = df["loan_status"].astype(int)

    X_train, _, X_test, y_train, _, _ = split_train_val_test(X, y)

    prep = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_scaled = prep.fit_transform(X_train[CLUSTER_FEATURES])

    inertias = {}
    sil_scores = {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias[k] = float(km.inertia_)
        sil_scores[k] = float(silhouette_score(X_scaled, labels, sample_size=5000, random_state=42))

    eval_rows = []
    for k in range(2, 7):
        second_diff = (
            inertias[k - 1] - 2 * inertias[k] + inertias[k + 1]
            if (k - 1 in inertias and k + 1 in inertias)
            else np.nan
        )
        eval_rows.append({
            "k": k,
            "Inertia": round(inertias[k], 1),
            "Second_Derivative": round(second_diff, 1) if not np.isnan(second_diff) else None,
            "Silhouette_Score": round(sil_scores[k], 4),
        })

    print("=== DANH GIA SO CUM K-MEANS (TRAIN SET) ===")
    print(pd.DataFrame(eval_rows).to_string(index=False))

    kmeans_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=3, random_state=42, n_init=10)),
        ]
    )
    kmeans_pipe.fit(X_train[CLUSTER_FEATURES])

    segmenter = CustomerSegmenter(
        pipeline=kmeans_pipe,
        features=CLUSTER_FEATURES,
        labels_map=SEGMENT_LABELS,
    )

    if FileUtil.save_model(segmenter, output_path):
        print(f"\nDa luu model K-Means (k=3) tai: {output_path}")

    labels_train = kmeans_pipe.predict(X_train[CLUSTER_FEATURES])
    profile = X_train[CLUSTER_FEATURES].copy()
    profile["cluster_id"] = labels_train
    profile["segment"] = [SEGMENT_LABELS[int(c)] for c in labels_train]
    profile["default_rate"] = y_train.values

    summary = profile.groupby(["cluster_id", "segment"]).agg(
        count=("default_rate", "count"),
        default_rate_pct=("default_rate", lambda s: round(s.mean() * 100, 2)),
        avg_age=("person_age", "mean"),
        avg_income=("person_income", "mean"),
        avg_loan_amnt=("loan_amnt", "mean"),
        avg_dti=("loan_percent_income", "mean"),
    ).round(2)
    print("\n=== HO SO 3 PHAN KHUC (k = 3) ===")
    print(summary.to_string())


if __name__ == "__main__":
    kmeans_output = PROJECT_ROOT / "Models" / "kmeans_segmentation.pkl"
    train_and_save_kmeans(password="@Obama123", output_path=kmeans_output)