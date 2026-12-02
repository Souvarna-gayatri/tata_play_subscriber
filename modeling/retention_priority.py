from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from spend_regression import (
    FEATURES,
    SUBSCRIBERS_PATH,
    fit_ridge_search,
    spend_train_test_split,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCORES_PATH = PROJECT_ROOT / "outputs" / "test_scores.csv"
SEGMENTS_PATH = PROJECT_ROOT / "outputs" / "segments.csv"
PRIORITY_PATH = PROJECT_ROOT / "outputs" / "retention_priority.csv"


def main() -> None:
    subscribers = pd.read_csv(SUBSCRIBERS_PATH)
    scores = pd.read_csv(SCORES_PATH)
    segments = pd.read_csv(SEGMENTS_PATH)
    for name, frame in (
        ("subscribers", subscribers),
        ("test scores", scores),
        ("segments", segments),
    ):
        if frame["subscriber_id"].isna().any() or frame["subscriber_id"].duplicated().any():
            raise ValueError(f"{name} must have nonmissing, unique subscriber IDs.")
    if len(scores) != 480:
        raise ValueError(f"Expected 480 test scores, found {len(scores)}.")
    if scores["churn_probability"].isna().any() or not scores[
        "churn_probability"
    ].between(0, 1).all():
        raise ValueError("Test churn probabilities must be nonmissing and between 0 and 1.")

    X_train, _, y_train, _ = spend_train_test_split(subscribers)
    with threadpool_limits(limits=1):
        ridge_search = fit_ridge_search(X_train, y_train)

    scored = scores.merge(
        subscribers[["subscriber_id", *FEATURES, "churned"]],
        on="subscriber_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_source"),
    ).merge(
        segments[["subscriber_id", "segment_name"]],
        on="subscriber_id",
        how="left",
        validate="one_to_one",
    )
    if scored[[*FEATURES, "segment_name", "churned", "churned_source"]].isna().any().any():
        raise ValueError("Some test subscribers are missing features, segments, or outcomes.")
    if not scored["churned"].equals(scored["churned_source"]):
        raise ValueError("Test outcomes do not match the clean subscriber data.")

    predicted = ridge_search.best_estimator_.predict(scored[FEATURES])
    if not np.isfinite(predicted).all():
        raise ValueError("Ridge produced a non-finite predicted recharge.")
    scored["predicted_next_recharge_inr"] = predicted
    scored["revenue_at_risk_inr"] = (
        scored["churn_probability"] * scored["predicted_next_recharge_inr"]
    )
    priority = scored.sort_values(
        ["revenue_at_risk_inr", "subscriber_id"],
        ascending=[False, True],
    ).head(15)[
        [
            "subscriber_id",
            "churn_probability",
            "predicted_next_recharge_inr",
            "revenue_at_risk_inr",
            "segment_name",
            "churned",
        ]
    ]
    priority.to_csv(PRIORITY_PATH, index=False)
    print(f"Ridge best alpha: {ridge_search.best_params_['ridge__alpha']}")
    print(f"Test subscribers scored: {len(scored)}")
    print(f"Top 15 revenue at risk: INR {priority['revenue_at_risk_inr'].sum():.2f}")
    print(f"Top 15 who actually churned: {int(priority['churned'].sum())}")
    print(f"Saved priority list: {PRIORITY_PATH}")


if __name__ == "__main__":
    main()
