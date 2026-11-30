import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


class CalibratedCreditModel:
    def __init__(
        self,
        base_pipeline: Pipeline,
        calibrator,
        method: str,
        feature_names: list[str],
        optimal_threshold: float = 0.20,
    ):
        self.base_pipeline = base_pipeline
        self.calibrator = calibrator
        self.method = method
        self.feature_names = feature_names
        self.optimal_threshold = optimal_threshold

    def predict_raw_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.base_pipeline.predict_proba(X[self.feature_names])[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw_prob = self.predict_raw_proba(X)
        if self.method == "isotonic":
            calibrated = self.calibrator.predict(raw_prob)
        else:
            calibrated = self.calibrator.predict_proba(raw_prob.reshape(-1, 1))[:, 1]
        return np.clip(calibrated, 0.001, 0.999)


class CustomerSegmenter:
    def __init__(self, pipeline: Pipeline, features: list[str], labels_map: dict[int, str]):
        self.pipeline = pipeline
        self.features = features
        self.labels_map = labels_map

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        cluster_ids = self.pipeline.predict(X[self.features])
        return pd.DataFrame({
            "cluster_id": cluster_ids,
            "risk_segment": [self.labels_map.get(int(cid), "UNKNOWN") for cid in cluster_ids],
        })