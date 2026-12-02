from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


SUBSCRIBERS_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "clean" / "subscribers.csv"
)
CORRELATION_FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
TARGET = "next_cycle_recharge_inr"
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def spend_train_test_split(
    subscribers: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    stayers = subscribers.loc[subscribers["churned"] == 0]
    X = stayers[FEATURES]
    y = stayers[TARGET]
    if X.isna().any().any() or y.isna().any():
        raise ValueError("Non-churner spend-model features and target must not be missing.")
    return train_test_split(X, y, test_size=0.2, random_state=42)


def fit_ridge_search(X_train: pd.DataFrame, y_train: pd.Series) -> GridSearchCV:
    search = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": ALPHAS},
        cv=5,
        scoring="r2",
    )
    return search.fit(X_train, y_train)


def main() -> None:
    subscribers = pd.read_csv(SUBSCRIBERS_PATH)
    correlation = subscribers[CORRELATION_FEATURES].corr()
    print("Viewing correlation matrix:")
    print(correlation.to_string(float_format=lambda value: f"{value:.3f}"))
    print("\nPairs with absolute correlation > 0.9:")
    for left, right in combinations(CORRELATION_FEATURES, 2):
        value = correlation.loc[left, right]
        if abs(value) > 0.9:
            print(f"{left} / {right}: {value:.3f}")

    X_train, X_test, y_train, y_test = spend_train_test_split(subscribers)
    print(f"\nSpend split: train={len(X_train)}, test={len(X_test)}")

    with threadpool_limits(limits=1):
        linear = make_pipeline(StandardScaler(), LinearRegression())
        linear_cv = cross_val_score(linear, X_train, y_train, cv=5, scoring="r2").mean()
        linear.fit(X_train, y_train)

        ridge_search = fit_ridge_search(X_train, y_train)
        lasso_search = GridSearchCV(
            make_pipeline(StandardScaler(), Lasso(max_iter=10000)),
            {"lasso__alpha": ALPHAS},
            cv=5,
            scoring="r2",
        )
        lasso_search.fit(X_train, y_train)

        print("\nSpend-model results:")
        for name, model, alpha, cv_r2 in (
            ("Linear regression", linear, None, linear_cv),
            (
                "Ridge",
                ridge_search.best_estimator_,
                ridge_search.best_params_["ridge__alpha"],
                ridge_search.best_score_,
            ),
            (
                "Lasso",
                lasso_search.best_estimator_,
                lasso_search.best_params_["lasso__alpha"],
                lasso_search.best_score_,
            ),
        ):
            prediction = model.predict(X_test)
            print(
                f"{name}: alpha={alpha}, CV R2={cv_r2:.6f}, "
                f"test R2={r2_score(y_test, prediction):.6f}, "
                f"MAE={mean_absolute_error(y_test, prediction):.3f}, "
                f"RMSE={np.sqrt(mean_squared_error(y_test, prediction)):.3f}"
            )

        lasso_coefficients = pd.Series(
            lasso_search.best_estimator_.named_steps["lasso"].coef_,
            index=FEATURES,
        )
        print("\nLasso coefficients on standardized features:")
        print(lasso_coefficients.to_string())
        print("Exactly zero:", lasso_coefficients[lasso_coefficients == 0].index.tolist())

        coefficients = {"linear": [], "ridge_alpha_30": []}
        hours_index = FEATURES.index("hours_watched_per_week")
        for seed in range(5):
            sample = X_train.sample(frac=0.8, random_state=seed)
            sample_y = y_train.loc[sample.index]
            sample_linear = make_pipeline(StandardScaler(), LinearRegression())
            sample_ridge = make_pipeline(StandardScaler(), Ridge(alpha=30))
            sample_linear.fit(sample, sample_y)
            sample_ridge.fit(sample, sample_y)
            coefficients["linear"].append(
                sample_linear.named_steps["linearregression"].coef_[hours_index]
            )
            coefficients["ridge_alpha_30"].append(
                sample_ridge.named_steps["ridge"].coef_[hours_index]
            )

    print("\nHours coefficient stability (population standard deviation, ddof=0):")
    for name, values in coefficients.items():
        print(f"{name}: coefficients={np.round(values, 3)}, std={np.std(values, ddof=0):.3f}")


if __name__ == "__main__":
    main()
