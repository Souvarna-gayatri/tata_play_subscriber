from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUBSCRIBERS_PATH = PROJECT_ROOT / "data" / "clean" / "subscribers.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
METRICS_PATH = OUTPUT_DIR / "clustering_metrics.csv"
SEGMENTS_PATH = OUTPUT_DIR / "subscriber_segments.csv"
NAMED_SEGMENTS_PATH = OUTPUT_DIR / "segments.csv"
FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]
FINAL_K = 4


def main() -> None:
    subscribers = pd.read_csv(SUBSCRIBERS_PATH)
    if subscribers["subscriber_id"].isna().any():
        raise ValueError("Subscriber IDs must not be missing.")
    if subscribers["subscriber_id"].duplicated().any():
        raise ValueError("Subscriber IDs must be unique.")

    features = subscribers[FEATURES].apply(pd.to_numeric, errors="raise")
    if features.isna().any().any():
        raise ValueError("Clustering features must not contain missing values.")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    results = []
    final_model = None
    with threadpool_limits(limits=1):
        for k in range(2, 9):
            model = KMeans(n_clusters=k, n_init=10, random_state=42)
            labels = model.fit_predict(scaled)
            results.append(
                {
                    "k": k,
                    "inertia": model.inertia_,
                    "silhouette": silhouette_score(scaled, labels),
                }
            )
            if k == FINAL_K:
                final_model = model

    if final_model is None:
        raise RuntimeError(f"No clustering result was produced for K={FINAL_K}.")

    final_labels = final_model.labels_
    metrics = pd.DataFrame(results)
    segments = pd.DataFrame(
        {
            "subscriber_id": subscribers["subscriber_id"],
            "segment_id": final_labels,
        }
    )
    profiles = subscribers.assign(segment_id=final_labels).groupby("segment_id").agg(
        subscribers=("subscriber_id", "size"),
        tenure_months=("tenure_months", "mean"),
        hours_watched_per_week=("hours_watched_per_week", "mean"),
        monthly_recharge_inr=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )
    if subscribers["churned"].isna().any():
        raise ValueError("Churn labels must not be missing for segment profiles.")

    premium_id = profiles["monthly_recharge_inr"].idxmax()
    at_risk_id = profiles["churn_rate"].idxmax()
    if premium_id == at_risk_id:
        raise ValueError("Premium and At-Risk segments overlap; review segment naming.")
    remaining = profiles.drop(index=[premium_id, at_risk_id])
    low_use_id = remaining["hours_watched_per_week"].idxmin()
    established_id = remaining["hours_watched_per_week"].idxmax()
    segment_names = {
        premium_id: "Premium",
        at_risk_id: "At-Risk",
        low_use_id: "Low-Use",
        established_id: "Established",
    }
    named_segments = segments.assign(
        segment_name=segments["segment_id"].map(segment_names)
    )
    if named_segments["segment_name"].isna().any():
        raise ValueError("A segment does not have a business name.")

    new_subscriber = pd.DataFrame([[4, 15, 520]], columns=FEATURES)
    new_scaled = scaler.transform(new_subscriber)
    distances = np.sqrt(
        np.sum((final_model.cluster_centers_ - new_scaled[0]) ** 2, axis=1)
    )
    nearest = int(np.argmin(distances))
    predicted = int(final_model.predict(new_scaled)[0])
    if nearest != predicted:
        raise AssertionError("Nearest-centroid calculation disagrees with K-means predict.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_PATH, index=False)
    segments.to_csv(SEGMENTS_PATH, index=False)
    named_segments.to_csv(NAMED_SEGMENTS_PATH, index=False)
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nK={FINAL_K} profiles (original units):")
    displayed_profiles = profiles.drop(columns="churn_rate").assign(
        churn_rate_percent=profiles["churn_rate"] * 100
    )
    print(displayed_profiles.to_string(float_format=lambda x: f"{x:.2f}"))
    print("\nSegment names:", segment_names)
    print("Scaler means:", scaler.mean_)
    print("Scaler standard deviations:", scaler.scale_)
    print("New subscriber standardized values:", new_scaled[0])
    print("Centroids (standardized):")
    print(final_model.cluster_centers_)
    print("New subscriber distances:", distances)
    print(f"Nearest segment: {nearest} ({segment_names[nearest]}); predict: {predicted}")
    print(f"\nSaved metrics: {METRICS_PATH}")
    print(f"Saved subscriber segments: {SEGMENTS_PATH}")
    print(f"Saved named segments: {NAMED_SEGMENTS_PATH}")


if __name__ == "__main__":
    main()
