

import pandas as pd


AS_OF_DATE = pd.Timestamp("2026-03-31")
WINDOW_START = AS_OF_DATE - pd.DateOffset(months=6) + pd.Timedelta(days=1)
TARGET = "churned"
ID_COLUMN = "subscriber_id"
NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]
CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LEAKAGE_NUMERIC_FEATURES = ["next_cycle_recharge_inr"]
LEAKAGE_CATEGORICAL_FEATURES = ["closure_request_logged"]
LEAKAGE_FEATURES = LEAKAGE_NUMERIC_FEATURES + LEAKAGE_CATEGORICAL_FEATURES


def build_modeling_table(
    subscribers: pd.DataFrame, recharges: pd.DataFrame
) -> pd.DataFrame:
    """Join subscriber rows with their as-of-date six-month recharge features."""
    if subscribers[ID_COLUMN].duplicated().any():
        raise ValueError("Clean subscriber IDs must be unique.")

    in_window = recharges.loc[
        recharges["recharge_date"].between(WINDOW_START, AS_OF_DATE)
        & recharges["status"].isin(["success", "failed"])
    ]
    counts = (
        in_window.groupby([ID_COLUMN, "status"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["success", "failed"], fill_value=0)
        .rename(
            columns={
                "success": "n_success_6m",
                "failed": "n_failed_6m",
            }
        )
    )
    counts = counts.reindex(subscribers[ID_COLUMN], fill_value=0)
    counts.index = subscribers.index
    counts = counts.astype({"n_success_6m": "int64", "n_failed_6m": "int64"})

    last_success = (
        recharges.loc[
            (recharges["status"] == "success")
            & (recharges["recharge_date"] <= AS_OF_DATE)
        ]
        .groupby(ID_COLUMN)["recharge_date"]
        .max()
        .reindex(subscribers[ID_COLUMN])
    )
    last_success.index = subscribers.index
    recency_days = (AS_OF_DATE - last_success).dt.days.rename("recency_days")
    recharge_features = pd.concat([counts, recency_days], axis=1)

    subscriber_features = subscribers[
        [
            ID_COLUMN,
            *NUMERIC_FEATURES[:9],
            *CATEGORICAL_FEATURES,
            *LEAKAGE_FEATURES,
            TARGET,
        ]
    ].copy()
    return pd.concat(
        [subscriber_features.reset_index(drop=True), recharge_features.reset_index(drop=True)],
        axis=1,
    )
