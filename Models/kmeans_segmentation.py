import os
import pickle
import sys
from typing import Dict, Optional

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Connectors.Connector import Connector
from Models.model_classes import CustomerSegmenter

CLUSTER_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "kmeans_segmentation.pkl",
)


def load_historical_data(password: Optional[str] = None) -> pd.DataFrame:
    db = Connector(password=password)
    try:
        query = """
            SELECT
                a.person_age,
                a.person_income,
                a.person_emp_length,
                l.loan_amnt,
                l.loan_int_rate,
                l.loan_percent_income,
                a.cb_person_cred_hist_length,
                l.loan_status
            FROM applicants a
            INNER JOIN loan_applications l ON a.applicant_id = l.applicant_id
            WHERE l.data_source = 'HISTORICAL';
        """
        df = db.query_dataset(query)
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df
    finally:
        db.disconnect()


def assign_segment_labels(df: pd.DataFrame) -> Dict[int, str]:
    """Map cluster IDs dynamically based on centroid characteristics to prevent label inversion."""
    cluster_means = df.groupby("cluster")[["loan_percent_income", "person_income"]].mean()

    high_dti_cluster = int(cluster_means["loan_percent_income"].idxmax())
    remaining_clusters = [int(c) for c in cluster_means.index if int(c) != high_dti_cluster]

    affluent_cluster = int(
        cluster_means.loc[remaining_clusters, "person_income"].idxmax()
    )
    young_cluster = next(c for c in remaining_clusters if c != affluent_cluster)

    return {
        high_dti_cluster: "LARGE_LOAN_HIGH_DTI",
        affluent_cluster: "MATURE_AFFLUENT_SEGMENT",
        young_cluster: "YOUNG_SMALL_LOAN",
    }


def train_kmeans_segmentation(
    df: pd.DataFrame,
    n_clusters: int = 3,
    output_path: str = DEFAULT_MODEL_PATH,
) -> dict:
    if df.empty:
        raise ValueError("Historical dataset is empty; cannot train K-Means model.")

    work_df = df.copy()
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=n_clusters, random_state=42, n_init=10)),
    ])

    work_df["cluster"] = pipeline.fit_predict(work_df[CLUSTER_FEATURES])
    labels_map = assign_segment_labels(work_df)
    work_df["risk_segment"] = work_df["cluster"].map(labels_map)

    summary_cols = ["person_age", "person_income", "loan_amnt", "loan_percent_income"]
    if "loan_status" in work_df.columns:
        summary_cols.append("loan_status")

    summary = work_df.groupby("risk_segment")[summary_cols].agg(["count", "mean"])
    segmenter = CustomerSegmenter(
        pipeline=pipeline,
        features=CLUSTER_FEATURES,
        labels_map=labels_map,
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(segmenter, f)

    return {
        "segmenter": segmenter,
        "summary": summary,
        "output_path": output_path,
    }


if __name__ == "__main__":
    historical_df = load_historical_data()
    result = train_kmeans_segmentation(historical_df)
    print("Saved CustomerSegmenter to:", result["output_path"])
    print("Assigned labels_map:", result["segmenter"].labels_map)
    print("\nCluster Summary:")
    print(result["summary"])