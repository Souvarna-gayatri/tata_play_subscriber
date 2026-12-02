import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import assert_all_finite


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUBSCRIBERS_PATH = PROJECT_ROOT / "data" / "clean" / "subscribers.csv"
RECHARGES_PATH = PROJECT_ROOT / "data" / "clean" / "recharges.csv"
MODELING_TABLE_PATH = PROJECT_ROOT / "data" / "clean" / "churn_modeling_table.csv"
TEST_SCORES_PATH = PROJECT_ROOT / "data" / "clean" / "churn_test_scores.csv"
VALIDATION_COSTS_PATH = (
    PROJECT_ROOT / "data" / "clean" / "retention_validation_threshold_costs.csv"
)
TEST_METRICS_PATH = PROJECT_ROOT / "data" / "clean" / "retention_test_costs.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUT_MODEL_PATH = OUTPUTS_DIR / "churn_model.joblib"
OUTPUT_TEST_SCORES_PATH = OUTPUTS_DIR / "test_scores.csv"
OUTPUT_THRESHOLD_PATH = OUTPUTS_DIR / "churn_threshold.json"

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


def build_modeling_table(subscribers: pd.DataFrame, recharges: pd.DataFrame) -> pd.DataFrame:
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


def split_table(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_validation, test = train_test_split(
        table,
        test_size=0.2,
        stratify=table[TARGET],
        random_state=42,
    )
    train, validation = train_test_split(
        train_validation,
        test_size=0.25,
        stratify=train_validation[TARGET],
        random_state=42,
    )
    expected = {
        "train": (1440, 308),
        "validation": (480, 103),
    }
    for name, split in (
        ("train", train),
        ("validation", validation),
    ):
        actual = (len(split), int(split[TARGET].sum()))
        if actual != expected[name]:
            raise ValueError(f"{name} split is {actual}; expected {expected[name]}.")
    if len(test) != 480:
        raise ValueError(f"Test split has {len(test)} rows; expected 480.")
    return train, validation, test


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )
    return preprocessor


def evaluate_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    preprocessor: ColumnTransformer,
) -> tuple[Pipeline, float, float]:
    features = numeric_features + categorical_features
    model = build_classifier_pipeline(
        preprocessor,
        RandomForestClassifier(n_estimators=100, random_state=42),
    )
    model.fit(train[features], train[TARGET])
    predictions = model.predict(validation[features])
    return (
        model,
        accuracy_score(validation[TARGET], predictions),
        f1_score(validation[TARGET], predictions, pos_label=1),
    )


def build_classifier_pipeline(
    preprocessor: ColumnTransformer,
    classifier: ClassifierMixin,
) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", clone(preprocessor)),
            ("classifier", classifier),
        ]
    )


def report_validation_models(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    preprocessor: ColumnTransformer,
    random_forest: Pipeline,
) -> None:
    X_train = train[MODEL_FEATURES]
    y_train = train[TARGET]
    X_validation = validation[MODEL_FEATURES]
    y_validation = validation[TARGET]

    baseline = build_classifier_pipeline(
        preprocessor,
        DummyClassifier(strategy="most_frequent"),
    )
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_validation)
    print(
        "Majority baseline: "
        f"validation accuracy={accuracy_score(y_validation, baseline_predictions):.3f}, "
        f"churn F1={f1_score(y_validation, baseline_predictions, pos_label=1, zero_division=0):.3f}"
    )

    logistic = build_classifier_pipeline(
        preprocessor,
        LogisticRegression(max_iter=1000),
    )
    logistic.fit(X_train, y_train)
    logistic_predictions = logistic.predict(X_validation)
    print(
        "LogisticRegression: "
        f"validation accuracy={accuracy_score(y_validation, logistic_predictions):.3f}, "
        f"precision={precision_score(y_validation, logistic_predictions, pos_label=1, zero_division=0):.3f}, "
        f"recall={recall_score(y_validation, logistic_predictions, pos_label=1, zero_division=0):.3f}, "
        f"churn F1={f1_score(y_validation, logistic_predictions, pos_label=1, zero_division=0):.3f}"
    )

    decision_tree = build_classifier_pipeline(
        preprocessor,
        DecisionTreeClassifier(random_state=42),
    )
    decision_tree.fit(X_train, y_train)
    print(
        "Unrestricted decision tree: "
        f"train accuracy={decision_tree.score(X_train, y_train):.3f}, "
        f"validation churn F1={f1_score(y_validation, decision_tree.predict(X_validation), pos_label=1):.3f}"
    )
    print(
        "Random forest: "
        f"train accuracy={random_forest.score(X_train, y_train):.3f}, "
        f"validation churn F1={f1_score(y_validation, random_forest.predict(X_validation), pos_label=1):.3f}"
    )

    print("Decision tree max_depth sweep:")
    print("max_depth,train_accuracy,validation_churn_f1")
    for max_depth in range(1, 11):
        depth_model = build_classifier_pipeline(
            preprocessor,
            DecisionTreeClassifier(max_depth=max_depth, random_state=42),
        )
        depth_model.fit(X_train, y_train)
        print(
            f"{max_depth},{depth_model.score(X_train, y_train):.3f},"
            f"{f1_score(y_validation, depth_model.predict(X_validation), pos_label=1):.3f}"
        )


def run_training_grid_searches(
    train: pd.DataFrame,
    preprocessor: ColumnTransformer,
) -> tuple[dict[str, object], dict[str, object]]:
    X_train = train[MODEL_FEATURES]
    y_train = train[TARGET]
    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    logistic_grid = {"classifier__C": [0.01, 0.1, 1, 10, 100]}
    logistic_search = GridSearchCV(
        build_classifier_pipeline(
            preprocessor,
            LogisticRegression(max_iter=1000),
        ),
        param_grid=logistic_grid,
        scoring="f1",
        cv=cross_validation,
        refit=False,
    )
    logistic_search.fit(X_train, y_train)
    logistic_std = logistic_search.cv_results_["std_test_score"][
        logistic_search.best_index_
    ]
    logistic_fits = (
        len(list(ParameterGrid(logistic_grid)))
        * cross_validation.get_n_splits(X_train, y_train)
    )
    print(
        "Logistic grid search (training rows only): "
        f"combinations={len(list(ParameterGrid(logistic_grid)))}, "
        f"fits={logistic_fits}, "
        f"best_params={{'C': {logistic_search.best_params_['classifier__C']}}}, "
        f"mean_cv_f1={logistic_search.best_score_:.3f}, "
        f"std_cv_f1={logistic_std:.3f}"
    )

    forest_grid = {
        "classifier__n_estimators": [50, 100, 150],
        "classifier__max_depth": [3, 4, 5, 6, 8],
        "classifier__max_features": [3, 4, 5],
    }
    forest_search = GridSearchCV(
        build_classifier_pipeline(
            preprocessor,
            RandomForestClassifier(random_state=42),
        ),
        param_grid=forest_grid,
        scoring="f1",
        cv=cross_validation,
        refit=False,
    )
    forest_search.fit(X_train, y_train)
    forest_std = forest_search.cv_results_["std_test_score"][
        forest_search.best_index_
    ]
    forest_combinations = len(list(ParameterGrid(forest_grid)))
    forest_fits = forest_combinations * cross_validation.get_n_splits(
        X_train,
        y_train,
    )
    best_forest = forest_search.best_params_
    print(
        "Random-forest grid search (training rows only): "
        f"combinations={forest_combinations}, fits={forest_fits}, "
        "best_params={"
        f"'n_estimators': {best_forest['classifier__n_estimators']}, "
        f"'max_depth': {best_forest['classifier__max_depth']}, "
        f"'max_features': {best_forest['classifier__max_features']}"
        "}, "
        f"mean_cv_f1={forest_search.best_score_:.3f}, "
        f"std_cv_f1={forest_std:.3f}"
    )
    return logistic_search.best_params_, forest_search.best_params_


def fit_tuned_models(
    train: pd.DataFrame,
    preprocessor: ColumnTransformer,
    logistic_params: dict[str, object],
    forest_params: dict[str, object],
) -> dict[str, Pipeline]:
    logistic = build_classifier_pipeline(
        preprocessor,
        LogisticRegression(
            max_iter=1000,
            C=float(logistic_params["classifier__C"]),
        ),
    )
    forest = build_classifier_pipeline(
        preprocessor,
        RandomForestClassifier(
            n_estimators=int(forest_params["classifier__n_estimators"]),
            max_depth=int(forest_params["classifier__max_depth"]),
            max_features=int(forest_params["classifier__max_features"]),
            random_state=42,
        ),
    )
    for model in (logistic, forest):
        model.fit(train[MODEL_FEATURES], train[TARGET])
    return {"logistic_regression": logistic, "random_forest": forest}


def report_feature_interpretations(models: dict[str, Pipeline]) -> None:
    forest = models["random_forest"]
    forest_feature_names = forest.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    forest_importances = forest.named_steps["classifier"].feature_importances_
    print("Top random-forest feature importances:")
    for index in np.argsort(forest_importances)[::-1][:5]:
        print(f"{forest_feature_names[index]}: {forest_importances[index]:.3f}")

    logistic = models["logistic_regression"]
    logistic_feature_names = logistic.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    logistic_coefficients = logistic.named_steps["classifier"].coef_[0]
    print("Selected logistic-regression coefficients:")
    for name in (
        "numeric__support_calls_90d",
        "numeric__tenure_months",
        "numeric__n_failed_6m",
    ):
        index = list(logistic_feature_names).index(name)
        print(f"{name}: {logistic_coefficients[index]:+.3f}")


def positive_class_probabilities(
    model: Pipeline,
    features: pd.DataFrame,
) -> pd.Series:
    class_index = list(model.classes_).index(1)
    return pd.Series(
        model.predict_proba(features)[:, class_index],
        index=features.index,
    )


def threshold_metrics(
    actual: pd.Series,
    probabilities: pd.Series,
    threshold: float,
) -> dict[str, float | int]:
    predicted = (probabilities >= threshold).astype("int64")
    true_negative, false_positive, false_negative, true_positive = (
        confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    )
    return {
        "threshold": threshold,
        "true_negatives": int(true_negative),
        "false_positives": int(false_positive),
        "false_negatives": int(false_negative),
        "true_positives": int(true_positive),
        "precision": float(
            precision_score(actual, predicted, pos_label=1, zero_division=0)
        ),
        "recall": float(recall_score(actual, predicted, pos_label=1, zero_division=0)),
        "f1": float(f1_score(actual, predicted, pos_label=1, zero_division=0)),
        "cost_inr": int(1200 * false_negative + 300 * false_positive),
    }


def find_validation_thresholds(
    models: dict[str, Pipeline],
    validation: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict[str, float | int]]]:
    thresholds = [value / 100 for value in range(10, 91, 5)]
    sweep_rows: list[dict[str, str | float | int]] = []
    best_by_model: dict[str, dict[str, float | int]] = {}
    features = validation[MODEL_FEATURES]
    for name, model in models.items():
        probabilities = positive_class_probabilities(model, features)
        model_rows = [
            threshold_metrics(validation[TARGET], probabilities, threshold)
            for threshold in thresholds
        ]
        best = min(model_rows, key=lambda row: (row["cost_inr"], row["threshold"]))
        best_by_model[name] = best
        sweep_rows.extend({"model": name, **row} for row in model_rows)
        print(
            f"{name} validation threshold={best['threshold']:.2f}, "
            f"cost=INR {best['cost_inr']}"
        )
    return pd.DataFrame(sweep_rows), best_by_model


def main() -> None:
    subscribers = pd.read_csv(SUBSCRIBERS_PATH)
    recharges = pd.read_csv(RECHARGES_PATH, parse_dates=["recharge_date"])
    table = build_modeling_table(subscribers, recharges)
    if int(table["recency_days"].isna().sum()) != 76:
        raise ValueError("Expected 76 subscribers with no successful recharge.")
    if int(subscribers["next_cycle_recharge_inr"].isna().sum()) == 0:
        raise ValueError("Expected missing next-cycle amounts; do not fill them before modeling.")

    train, validation, test = split_table(table)
    split_labels = pd.Series(index=table.index, dtype="object")
    split_labels.loc[train.index] = "train"
    split_labels.loc[validation.index] = "validation"
    split_labels.loc[test.index] = "test"

    modeling_table = table[[ID_COLUMN, *MODEL_FEATURES, TARGET]].copy()
    modeling_table["split"] = split_labels
    modeling_table.to_csv(MODELING_TABLE_PATH, index=False)

    leakage_preprocessor = build_preprocessor(
        NUMERIC_FEATURES + LEAKAGE_NUMERIC_FEATURES,
        CATEGORICAL_FEATURES + LEAKAGE_CATEGORICAL_FEATURES,
    )
    safe_preprocessor = build_preprocessor(
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
    )
    experiments = [
        (
            "with leakage",
            NUMERIC_FEATURES + LEAKAGE_NUMERIC_FEATURES,
            CATEGORICAL_FEATURES + LEAKAGE_CATEGORICAL_FEATURES,
            leakage_preprocessor,
        ),
        (
            "without leakage",
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            safe_preprocessor,
        ),
    ]
    safe_model = None
    print(f"Recency missing: {table['recency_days'].isna().sum()} of {len(table)}")
    for name, numeric_features, categorical_features, preprocessor in experiments:
        model, accuracy, churn_f1 = evaluate_model(
            train,
            validation,
            numeric_features,
            categorical_features,
            preprocessor,
        )
        print(
            f"{name}: validation accuracy={accuracy:.3f}, "
            f"churn F1={churn_f1:.3f}"
        )
        if name == "without leakage":
            safe_model = model

    if safe_model is None:
        raise RuntimeError("The leakage-free model was not trained.")

    fitted_preprocessor = safe_model.named_steps["preprocessor"]
    for split_name, split in (
        ("train", train),
        ("validation", validation),
    ):
        assert_all_finite(
            fitted_preprocessor.transform(split[MODEL_FEATURES]),
            input_name=f"{split_name} transformed features",
        )

    feature_count = len(fitted_preprocessor.get_feature_names_out())
    numeric_transformer = fitted_preprocessor.named_transformers_["numeric"]
    age_median = numeric_transformer.named_steps["imputer"].statistics_[
        NUMERIC_FEATURES.index("age")
    ]
    tenure_train_mean = numeric_transformer.named_steps["scaler"].mean_[
        NUMERIC_FEATURES.index("tenure_months")
    ]
    tenure_full_mean = subscribers["tenure_months"].mean()
    print(f"Transformed feature columns: {feature_count}")
    print(f"Training median age learned by imputer: {age_median:.1f}")
    print(
        f"Tenure mean learned by scaler: {tenure_train_mean:.2f}; "
        f"full-data mean: {tenure_full_mean:.2f}"
    )
    report_validation_models(train, validation, safe_preprocessor, safe_model)
    logistic_params, forest_params = run_training_grid_searches(
        train,
        safe_preprocessor,
    )
    tuned_models = fit_tuned_models(
        train,
        safe_preprocessor,
        logistic_params,
        forest_params,
    )
    report_feature_interpretations(tuned_models)
    validation_costs, best_validation_results = find_validation_thresholds(
        tuned_models,
        validation,
    )
    validation_costs.to_csv(VALIDATION_COSTS_PATH, index=False)
    selected_model_name = min(
        best_validation_results,
        key=lambda name: best_validation_results[name]["cost_inr"],
    )
    selected_threshold = float(
        best_validation_results[selected_model_name]["threshold"]
    )
    selected_model = tuned_models[selected_model_name]
    print(
        f"Selected using validation cost only: {selected_model_name}, "
        f"threshold={selected_threshold:.2f}"
    )

    test_metrics: list[dict[str, str | float | int]] = []
    selected_test_scores = None
    for name, model in tuned_models.items():
        test_features = test[MODEL_FEATURES]
        assert_all_finite(
            model.named_steps["preprocessor"].transform(test_features),
            input_name="test transformed features",
        )
        probabilities = positive_class_probabilities(model, test_features)
        threshold = float(best_validation_results[name]["threshold"])
        metrics = threshold_metrics(test[TARGET], probabilities, threshold)
        test_metrics.append({"model": name, **metrics})
        print(
            f"{name} test at threshold={threshold:.2f}: "
            f"TN={metrics['true_negatives']}, "
            f"FP={metrics['false_positives']}, "
            f"FN={metrics['false_negatives']}, "
            f"TP={metrics['true_positives']}, "
            f"precision={metrics['precision']:.3f}, "
            f"recall={metrics['recall']:.3f}, "
            f"F1={metrics['f1']:.3f}, cost=INR {metrics['cost_inr']}"
        )
        if name == selected_model_name:
            selected_predictions = (probabilities >= threshold).astype("int64")
            selected_test_scores = pd.DataFrame(
                {
                    ID_COLUMN: test[ID_COLUMN],
                    "actual_churned": test[TARGET],
                    "churn_probability": probabilities,
                    "predicted_churn": selected_predictions,
                    "threshold": threshold,
                }
            )

    test_metrics_frame = pd.DataFrame(test_metrics)
    test_metrics_frame.to_csv(TEST_METRICS_PATH, index=False)
    if selected_test_scores is None:
        raise RuntimeError("The selected model did not produce test scores.")

    no_action_cost = int(1200 * test[TARGET].sum())
    offer_everyone_cost = int(300 * (test[TARGET] == 0).sum())
    print(f"No-action test cost: INR {no_action_cost}")
    print(f"Offer-everyone test cost: INR {offer_everyone_cost}")
    selected_test = test_metrics_frame.loc[
        test_metrics_frame["model"] == selected_model_name
    ].iloc[0]
    if (
        selected_test["cost_inr"] > 0.60 * no_action_cost
        or selected_test["recall"] < 0.55
        or selected_test["f1"] < 0.50
    ):
        raise ValueError(
            "The validation-selected policy did not meet the test acceptance bars; "
            "do not adjust its model or threshold using test results."
        )

    original_probabilities = selected_test_scores[
        "churn_probability"
    ].to_numpy()
    original_predictions = selected_test_scores["predicted_churn"].to_numpy()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, OUTPUT_MODEL_PATH)
    reloaded_model = joblib.load(OUTPUT_MODEL_PATH)
    reloaded_probabilities = positive_class_probabilities(
        reloaded_model,
        test[MODEL_FEATURES],
    ).to_numpy()
    reloaded_predictions = (
        reloaded_probabilities >= selected_threshold
    ).astype("int64")
    if not np.array_equal(original_predictions, reloaded_predictions):
        raise AssertionError("Reloaded model predictions differ from the originals.")
    if not np.array_equal(original_probabilities, reloaded_probabilities):
        raise AssertionError("Reloaded model probabilities differ from the originals.")
    print(f"Reloaded model reproduces all {len(test)} test predictions exactly.")

    selected_test_scores.sort_values(ID_COLUMN).to_csv(TEST_SCORES_PATH, index=False)
    output_scores = selected_test_scores[
        [ID_COLUMN, "churn_probability", "actual_churned"]
    ].rename(columns={"actual_churned": TARGET})
    if len(output_scores) != 480:
        raise ValueError(f"Expected 480 test score rows; got {len(output_scores)}.")
    output_scores.sort_values(ID_COLUMN).to_csv(
        OUTPUT_TEST_SCORES_PATH,
        index=False,
    )
    OUTPUT_THRESHOLD_PATH.write_text(
        json.dumps(
            {
                "model_name": selected_model_name,
                "threshold": selected_threshold,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Saved feature table: {MODELING_TABLE_PATH}")
    print(f"Saved test scores: {TEST_SCORES_PATH}")
    print(f"Saved model: {OUTPUT_MODEL_PATH}")
    print(f"Saved requested test scores: {OUTPUT_TEST_SCORES_PATH}")
    print(f"Saved threshold metadata: {OUTPUT_THRESHOLD_PATH}")
    print(f"Saved validation threshold costs: {VALIDATION_COSTS_PATH}")
    print(f"Saved test cost metrics: {TEST_METRICS_PATH}")


if __name__ == "__main__":
    main()
