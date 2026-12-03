# tata_play_subscriber
capstone project on Tataplay subscribers data and support copilot

## Data cleaning

The counts below refer to the current files in `data/raw`. Rules are applied in
the order listed; counts after row removal refer to the remaining rows.

### Subscribers

| Rule | Values or rows changed |
| --- | ---: |
| Remove exact duplicate rows. | 15 rows removed (2,400 remain) |
| Trim city whitespace, standardize capitalization, and map Bangalore, Bombay, Madras, Calcutta, New Delhi, and Hyd to Bengaluru, Mumbai, Chennai, Kolkata, Delhi, and Hyderabad respectively. | 892 values changed; seven cities remain |
| Normalize `auto_renew` values (`Y`/`yes` to `Yes`, `N`/`no` to `No`). | 695 values changed |
| Replace ages outside 10–100 with missing values. | 6 values changed |

### Recharges

| Rule | Values or rows changed |
| --- | ---: |
| Remove exact duplicate rows. | 60 rows removed |
| Remove rows whose subscriber ID is absent from the raw subscriber table. | 10 rows removed (12,985 remain) |
| Convert `status` to lowercase. | 5,099 values changed |
| Convert `amount_inr` to numeric; replace values that cannot be converted with the subscriber's `monthly_recharge_inr`. | 364 values replaced |
| Parse `recharge_date` as a date; unparseable dates become missing. | 12,985 dates parsed; 0 became missing |

### Plans

The six plan rows are copied unchanged (0 rows changed).

No missing values are filled in Part A. Existing missing values are preserved,
and out-of-range ages are set to missing; the available data does not provide a
reliable basis for inferring those values. The 364 nonnumeric `amount_inr`
entries are invalid strings, not missing values, and are replaced using each
subscriber's `monthly_recharge_inr`.

Run both scripts from the project root to regenerate the clean tables:

```powershell
python data\subscriber_audit.py
python data\recharges_audit.py
```

They write `data/clean/subscribers.csv`, `data/clean/recharges.csv`, and
`data/clean/plans.csv`. The recharge script also copies the plans file.

Load the clean tables into `data/tataplay.db` with:

```powershell
python data\load_sqlite.py
```

Running this command replaces the `subscribers`, `recharges`, and `plans`
tables in the database with the current clean CSV data.

Run the queries in `sql/queries.sql` with:

```powershell
python sql\run_queries.py
```

## Query results

The results below are from `sql/queries.sql` against `data/tataplay.db`.
`run_queries.py` also checks the Premium Q1 result against a pandas groupby of
the clean CSVs.

### Q1: Successful recharge revenue by plan

| Plan | Revenue (INR) | Average recharge (INR) | Subscribers |
| --- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

### Q2: Subscribers without a successful recharge

The `LEFT JOIN`/`IS NULL` query returns 76 subscribers: 68 have zero months of
tenure and 8 have positive tenure. An `INNER JOIN` would exclude them because
none has a matching successful recharge.

### Q3: Successful recharge spending ranks by city

`RANK()` includes every top-spender tie. The number of subscribers tied at rank
1 (and the number returned by `ROW_NUMBER() = 1`, which selects only one) is:

| City | Rank 1 ties | Row number 1 |
| --- | ---: | ---: |
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

The first four Kolkata rows, ordered by total and subscriber ID:

| Subscriber | City | Total (INR) | Rank | Dense rank | Row number |
| --- | --- | ---: | ---: | ---: | ---: |
| TP00074 | Kolkata | 6,876 | 1 | 1 | 1 |
| TP00917 | Kolkata | 6,876 | 1 | 1 | 2 |
| TP00143 | Kolkata | 6,582 | 3 | 2 | 3 |
| TP01355 | Kolkata | 6,582 | 3 | 2 | 4 |

`ROW_NUMBER()` omits tied top spenders; `DENSE_RANK()` also includes them but
differs from `RANK()` for later ranks.

### Q4: Running successful recharge total for TP00010

| Recharge ID | Date | Amount (INR) | Running total (INR) |
| --- | --- | ---: | ---: |
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

## Part B: Retention churn framing

| Framing question | Answer |
| --- | --- |
| What decision does the prediction drive? | Which subscribers the retention desk should prioritize for intervention before they cancel in April 2026. |
| Who acts, and what do they do differently? | The retention desk reviews the risk list, contacts subscribers predicted to cancel, and offers a retention deal rather than making the same offer to everyone. |
| What is the exact target column? | `churned` in `data/clean/subscribers.csv`. |
| Is the target a number, a category, or absent? | A binary category encoded as `1` (churned) or `0` (not churned); it is present, not a continuous numeric target. |
| What does a wrong prediction cost? | False negative (a subscriber who cancels is predicted to stay): INR 1,200 in lost revenue. False positive (a subscriber who would stay is predicted to cancel): INR 300 for an unnecessary retention deal. |

The clean subscriber data has 514 churned subscribers out of 2,400 (21.42%);
the remaining 1,886 (78.58%) are not churned.

### Modelling table, split, and leakage

Build the modelling table, run the validation comparison, save the leakage-free
model, and score the held-out test set with:

```powershell
python modeling\train_retention_model.py
```

The script joins features from the Part A clean subscriber and recharge CSVs.
Recharge counts include successful and failed recharges from 2025-10-01 through
2026-03-31; `recency_days` measures from 2026-03-31 to the last successful
recharge. Subscribers with no recharge rows have zero counts, and 76 subscribers
have no successful recharge and therefore missing recency.

The model uses these 12 numeric features: `tenure_months`, `age`,
`add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`,
`hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`,
`support_calls_90d`, `n_success_6m`, `n_failed_6m`, and `recency_days`; its four
categorical features are `city`, `plan_id`, `payment_mode`, and `auto_renew`.
The data dictionary's Known when information identifies
`closure_request_logged` (logged while a subscriber is leaving) and
`next_cycle_recharge_inr` (known only after the next cycle) as unavailable at
prediction time, so neither is included in the shipped feature set.
They appear only in the explicitly labelled leakage experiment; every other
baseline, tuned model, threshold search, saved pipeline, and score export uses
the 16 prediction-time features only.

| Split | Rows | Churners |
| --- | ---: | ---: |
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

The training set fits preprocessing and the model, the validation set compares
the leakage experiments, and the test set is used only after decisions are
fixed for final evaluation and Part C's revenue-at-risk scoring, never for
fitting or tuning.

The leakage-free `ColumnTransformer` handles the 12 numeric and four
categorical model features. Its numeric pipeline applies median imputation then
`StandardScaler`; its categorical pipeline applies most-frequent imputation
then `OneHotEncoder(handle_unknown="ignore")`. It is fitted inside the
leakage-free model `Pipeline` on training rows only; validation and test rows
are transformed with those learned statistics. Both Random Forest experiments
use a `Pipeline` and `RandomForestClassifier(n_estimators=100,
random_state=42)`; the leakage diagnostic extends the preprocessing for its two
extra columns. The blanks in `next_cycle_recharge_inr` remain missing until the
numeric median imputer handles them, rather than being replaced with zero.

| Preprocessing result | Value |
| --- | ---: |
| Output columns | 31 |
| Training median age learned by imputer | 38.0 |
| Training mean tenure learned by scaler | 22.65 |
| Full-data mean tenure | 22.46 |

The scaler mean differs because it is learned from the training subset only,
whose tenure distribution differs slightly from the full dataset. The script
asserts that the transformed train, validation, and test features contain no
missing or non-finite values.

| Validation features | Accuracy | Churn-class F1 |
| --- | ---: | ---: |
| With `closure_request_logged` and `next_cycle_recharge_inr` leakage | 0.983 | 0.961 |
| Without leakage | 0.823 | 0.514 |

`closure_request_logged` is logged while a subscriber is leaving, and
`next_cycle_recharge_inr` is known only after the next cycle, so neither is
available when the retention desk needs to make its decision. Their use leaks
future/outcome information into validation, so the high leaky score would not
be reproducible at prediction time and is not a model that can be shipped.

The script writes the safe feature table and reproducible split labels to
`data/clean/churn_modeling_table.csv`, test-set probabilities and labels to
`data/clean/churn_test_scores.csv`. It saves the selected pipeline to
`outputs/churn_model.joblib`, its decision threshold to
`outputs/churn_threshold.json`, and the requested 480-row score file to
`outputs/test_scores.csv`. The full validation cost sweep and both models'
test metrics are saved to
`data/clean/retention_validation_threshold_costs.csv` and
`data/clean/retention_test_costs.csv`.

#### Validation baselines and tree depth

| Model | Training accuracy | Validation accuracy | Validation precision | Validation recall | Validation churn F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline (always stays) | — | 0.785 | — | — | 0.000 |
| `LogisticRegression(max_iter=1000)` | — | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted `DecisionTreeClassifier(random_state=42)` | 1.000 | — | — | — | 0.459 |
| `RandomForestClassifier(n_estimators=100, random_state=42)` | 1.000 | — | — | — | 0.514 |

Decision tree depth sweep:

| `max_depth` | Training accuracy | Validation churn F1 |
| ---: | ---: | ---: |
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

As `max_depth` increases, training accuracy keeps rising while validation F1
peaks at depth 6 and then falls, showing a widening generalization gap and
overfitting. A greedy tree repeatedly chooses the split that best improves the
current node, so deeper trees can memorize noise and small training-specific
patterns instead of learning rules that generalize.

#### Training-only cross-validation grid search

Both searches use `GridSearchCV(scoring="f1")` with
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and receive only the
training rows. Each fold fits its pipeline preprocessing on that fold's training
portion; `refit=False` avoids an additional full-training-set fit so the fit
counts below are exactly combinations multiplied by five folds.

| Model | Combinations | Model fits | Best parameters | Mean CV F1 | CV F1 std |
| --- | ---: | ---: | --- | ---: | ---: |
| `LogisticRegression(max_iter=1000)` | 5 | 25 | `C=100` | 0.507 | 0.035 |
| `RandomForestClassifier(random_state=42)` | 45 | 225 | `n_estimators=100, max_depth=8, max_features=5` | 0.439 | 0.061 |

The logistic regression is more consistent across folds because its F1 standard
deviation (0.035) is lower than the forest's (0.061). Lower fold-to-fold
variation means its estimated performance is less sensitive to which training
examples land in a fold, making that estimate more reliable.

#### Cost-based thresholds and held-out test results

After tuning, each model is refit on the training rows, and its validation
`predict_proba` scores are evaluated at every threshold from 0.10 to 0.90 in
0.05 increments. The cost is INR 1,200 per missed churner plus INR 300 per
needless offer; the minimum-cost validation threshold is selected separately
for each model before either model is scored on the test set.

| Model | Validation threshold | Minimum validation cost |
| --- | ---: | ---: |
| Random forest | 0.30 | INR 53,100 |
| Logistic regression | 0.20 | INR 56,400 |

| Model | Threshold | TN | FP | FN | TP | Precision | Recall | Churn F1 | Test cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random forest | 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | INR 54,900 |
| Logistic regression | 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | INR 51,000 |

The test-set reference policies cost INR 123,600 for no action and INR 113,100
for offering everyone. The selected model's test cost must be at most INR
74,160, with recall at least 0.55 and churn F1 at least 0.50; the selected
random forest meets all three (INR 54,900, recall 0.718, F1 0.607).

The random forest is selected because its validation cost (INR 53,100) is lower
than logistic regression's (INR 56,400), despite logistic regression's higher
cross-validated F1 and simpler coefficient-based explanation for the retention
desk. The forest can capture nonlinear effects and interactions, but its
individual decisions are less transparent than logistic regression's additive
feature weights. The test results are reported only after the validation
threshold and model choice are fixed; the random forest's test result confirms
the required cost, recall, and F1 bars without influencing selection.

#### Feature importance, coefficients, and saved predictions

The tuned random forest's top five `feature_importances_`, named with its
pipeline preprocessor's `get_feature_names_out()`, are:

| Feature | Importance |
| --- | ---: |
| `numeric__support_calls_90d` | 0.196 |
| `numeric__recency_days` | 0.091 |
| `numeric__tenure_months` | 0.082 |
| `numeric__n_success_6m` | 0.079 |
| `numeric__hd_hours_per_week` | 0.067 |

Logistic-regression coefficients below are for the standardized numeric
features; a one-standard-deviation change is interpreted with other features
held fixed.

| Feature | Coefficient | Business reading |
| --- | ---: | --- |
| `numeric__support_calls_90d` | +1.075 | More recent support calls increase the model's estimated churn odds, flagging possible unresolved service friction. |
| `numeric__tenure_months` | -0.511 | Longer tenure decreases the estimated churn odds, consistent with an established subscriber relationship. |
| `numeric__n_failed_6m` | +0.211 | More failed recharges increase estimated churn odds, indicating possible payment or recharge difficulty. |

The selected pipeline is dumped to `outputs/churn_model.joblib`, reloaded, and
checked in the script to reproduce the original test predictions exactly. The
file `outputs/test_scores.csv` has one row per test subscriber and the columns
`subscriber_id`, `churn_probability`, and `churned`; `churned` is the actual
held-out target label.

No imputer, scaler, encoder, or threshold search was fitted or selected using
test rows. The sets were used in this order:

1. **Train (1,440 rows):** fit preprocessing and models; run the stratified
   cross-validation hyperparameter searches using training rows only.
2. **Validation (480 rows):** compare models, sweep thresholds, and select the
   model and decision threshold by minimum cost.
3. **Test (480 rows):** only after those choices were fixed, evaluate both
   thresholded models, verify the saved-model reload, and write final scores.

## Part C: Subscriber segmentation

Run `python modeling\cluster_subscribers.py` to standardize
`tenure_months`, `hours_watched_per_week`, and `monthly_recharge_inr` across all
2,400 clean subscribers, then fit
`KMeans(n_clusters=K, n_init=10, random_state=42)` for each K from 2 to 8.
The script writes the metrics to `outputs/clustering_metrics.csv` and the
selected K=4 labels keyed by subscriber ID to `outputs/subscriber_segments.csv`.
The named segment file is `outputs/segments.csv`.

| K | Inertia | Silhouette score |
| ---: | ---: | ---: |
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| 4 | 2,193.9 | 0.340 |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

The inertia curve bends gradually around K=3–5: the reduction from K=3 to 4
is about 619, and from K=4 to 5 about 413, with smaller subsequent reductions.
I choose **K=4**: its silhouette of 0.340 is close to K=3's 0.346 and K=5's
0.343, while the four profiles separate newer, low-use, established mid-use,
and high-use/high-recharge subscribers without adding a fifth group.

| Segment ID | Business name | Subscribers | Mean tenure (months) | Mean viewing (hours/week) | Mean monthly recharge (INR) | Churn rate | Recommended action |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | Low-Use | 593 | 23.6 | 7.1 | 301.3 | 22.43% | Suggest relevant channels or viewing options to improve engagement. |
| 1 | Established | 543 | 34.2 | 22.2 | 559.7 | 13.44% | Offer a loyalty benefit to maintain engagement. |
| 2 | **Premium** | 480 | 34.2 | 33.6 | 942.3 | 10.62% | Provide priority support and retain high-value plan benefits. |
| 3 | **At-Risk** | 784 | 6.3 | 14.9 | 513.5 | 32.78% | Proactively contact newer subscribers and address onboarding issues. |

Premium has the highest mean monthly recharge, while At-Risk has the highest
observed churn rate. Churn labels are used only to describe and name segments,
not as clustering inputs; segment IDs are arbitrary labels, not an ordering or
ranking. Each row in `outputs/segments.csv` contains `subscriber_id`,
`segment_id`, and `segment_name`.

K=8 has lower measured inertia than K=2 because more centroids can fit the data
more closely; the globally optimal inertia cannot increase as K grows. K=2
has the highest silhouette here because its broad groups are more separated
relative to their internal spread than the finer partitions. Neither fact
alone picks K: inertia favors adding clusters, while silhouette favors broad
separation that may miss actionable business distinctions.

### Assigning a new subscriber

For tenure 4 months, 15 weekly hours, and INR 520 monthly recharge, use the
fitted scaler's means `(22.4600, 18.3592, 557.3013)` and standard deviations
`(15.3034, 10.4135, 261.0459)`. Applying `(value - mean) / standard deviation`
gives approximately `(-1.2063, -0.3226, -0.1429)`, in the same feature order.
The Euclidean distances below use
`sqrt(sum((standardized value - standardized centroid)^2))`:

| Segment | Standardized centroid (tenure, hours, recharge) | Distance |
| ---: | --- | ---: |
| 0 | `(0.0734, -1.0834, -0.9806)` | 1.7083 |
| 1 | `(0.7629, 0.3727, 0.0075)` | 2.0937 |
| 2 | `(0.7673, 1.4673, 1.4749)` | 3.1170 |
| 3 | `(-1.0560, -0.3379, -0.1667)` | 0.1529 |

The nearest centroid is segment 3, **At-Risk**, and `kmeans.predict` agrees;
the script checks this equality using unrounded values.

### Collinearity and next-cycle spend

Run `python modeling\spend_regression.py` to reproduce this analysis. The
correlation matrix uses all 2,400 clean subscribers:

| | `hours_watched_per_week` | `hd_hours_per_week` | `sports_hours_per_week` | `channels_watched` |
| --- | ---: | ---: | ---: | ---: |
| `hours_watched_per_week` | 1.000 | 0.979 | 0.947 | 0.938 |
| `hd_hours_per_week` | 0.979 | 1.000 | 0.927 | 0.921 |
| `sports_hours_per_week` | 0.947 | 0.927 | 1.000 | 0.891 |
| `channels_watched` | 0.938 | 0.921 | 0.891 | 1.000 |

The five pairs with absolute correlation strictly above 0.9 are hours–HD
(0.979), hours–sports (0.947), hours–channels (0.938), HD–sports (0.927), and
HD–channels (0.921). Sports–channels (0.891) is below the cutoff.

The spend target is `next_cycle_recharge_inr` for the 1,886 non-churners
(`churned = 0`). The seven predictors are `monthly_recharge_inr`,
`tenure_months`, `hours_watched_per_week`, `hd_hours_per_week`,
`sports_hours_per_week`, `channels_watched`, and `support_calls_90d`. The
`train_test_split(test_size=0.2, random_state=42)` split has 1,508 training
and 378 test rows; each pipeline fits its own `StandardScaler` on training
data only. Ridge and Lasso use `GridSearchCV(cv=5, scoring="r2")` on the
training rows with alpha values `{0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100}`;
the linear regression CV R² is from five-fold cross-validation on the same
training rows.

| Model | Best alpha | Mean CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear regression | — | 0.994115 | 0.992995 | 20.157 | 24.701 |
| Ridge | 0.01 | 0.994115 | 0.992995 | 20.156 | 24.701 |
| Lasso | 0.1 | 0.994121 | 0.993025 | 20.113 | 24.649 |

Lasso sets the coefficients of `tenure_months`, `hours_watched_per_week`, and
`channels_watched` exactly to zero. When correlated features provide similar
information, Lasso's L1 penalty can retain one and shrink a redundant
alternative to zero rather than paying for both; the selected feature is not
necessarily uniquely important or stable across samples.

For the stability experiment, five 80% subsamples of the training rows use
seeds 0–4; each refits the scaler and model, and the table reports the
population standard deviation (`np.std`, `ddof=0`) of the standardized
`hours_watched_per_week` coefficient.

| Model | Coefficient standard deviation |
| --- | ---: |
| Linear regression | 1.945 |
| Ridge (`alpha=30`) | 0.896 |

With correlated predictors, ordinary least squares can redistribute their
shared signal across coefficients when the sample changes, so individual
coefficients should not be treated as stable isolated effects. Ridge shrinkage
reduces that variability here, although it introduces bias and does not
establish causation.

### Revenue at risk

Run `python modeling\retention_priority.py` to refit the best Ridge pipeline
from the spend analysis (alpha 0.01) on its non-churner training split, predict
next-cycle recharge for all 480 Part B test subscribers, and multiply each
prediction by that subscriber's Part B churn probability. The 15 highest
products are written to `outputs/retention_priority.csv` with subscriber ID,
churn probability, predicted recharge, revenue at risk, segment name, and
actual churn label.

The top 15 have **INR 8,716.53** in combined predicted revenue at risk; **12
of 15** actually churned. This list uses test-set subscribers whose outcomes are
already known, so it illustrates the method and is not a forward-looking
evaluation. The spend-model training split includes 377 of those test
subscribers (all of the test-set non-churners), so its spend predictions are
not independent test predictions for those subscribers.

## Part D: Offline-first chat client

`llm_client.call_llm(messages, temperature=0.0, max_tokens=300)` uses
`mock_llm.post` by default, sends the OpenRouter-style chat payload, and
returns response text only for HTTP 200. It retries only HTTP 429, at most
three times, with waits of 0.05, 0.10, and 0.20 seconds; other HTTP errors
raise immediately, and a response with `finish_reason="length"` issues a
`RuntimeWarning`.

For optional live use, install dependencies with
`python -m pip install -r requirements.txt`, set `LLM_MODE=live` and
`OPENROUTER_API_KEY` in the environment, and optionally set `LLM_API_URL`
(default: `https://openrouter.ai/api/v1/chat/completions`). Live mode uses
`requests.post`, sends the supplied messages to that endpoint, and requires a
key from the environment; no key is stored in the code and no live request is
made by the tests.

The following offline demonstration resets the mock before each case:

```python
import os
from unittest.mock import patch

import mock_llm
from llm_client import call_llm

os.environ["LLM_MODE"] = "mock"
messages = [{"role": "user", "content": "Hello"}]
payload = {"model": "openai/gpt-4o-mini", "messages": messages}
headers = {"Authorization": "Bearer offline", "Content-Type": "application/json"}

mock_llm.reset()
print(mock_llm.post(mock_llm.URL, headers={}, json=payload).status_code)  # 401
mock_llm.reset()
print(mock_llm.post("https://example.invalid/chat", headers=headers, json=payload).status_code)  # 404

mock_llm.reset()
short = mock_llm.post(mock_llm.URL, headers=headers, json={**payload, "max_tokens": 3})
print(short.json()["choices"][0]["finish_reason"])  # length

mock_llm.reset()
question = {"role": "user", "content": "What is my name?"}
print(call_llm([question]))  # I do not know your name.
mock_llm.reset()
history = [
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Hello, Asha."},
    question,
]
print(call_llm(history))  # Your name is Asha.

mock_llm.reset()
original_post = mock_llm.post
statuses = []

def record_post(*args, **kwargs):
    """Record response statuses without changing mock behavior."""
    response = original_post(*args, **kwargs)
    statuses.append(response.status_code)
    return response

with patch.object(mock_llm, "post", side_effect=record_post):
    for _ in range(30):
        call_llm(messages)
print(statuses.count(429), len(statuses))  # 3 33
```

### Prompt design and ticket classification

Run `python ticket_classifier.py` to evaluate the 146 readable tickets in
`data/raw/tickets.csv` (the four `...` tickets are excluded). A
`ChatPromptTemplate` is piped through a plain function that maps LangChain's
`system`/`human`/`ai` messages to API roles and calls `call_llm`, then through
`StrOutputParser`; the benchmark requires mock mode and disables tracing so
ticket text is not sent to an external service. Each run resets the mock.

| Prompt | Valid labels | Correct | Accuracy | Recovered 429s |
| --- | ---: | ---: | ---: | ---: |
| Weak | 0 / 146 | 0 / 146 | 0.00% | 18 |
| Strong zero-shot | 146 / 146 | 123 / 146 | 84.25% | 18 |
| Few-shot | 146 / 146 | 142 / 146 | 97.26% | 18 |

The weak prompt returns explanatory text rather than an allowed label. The
strong prompt specifies the support-classifier role, four allowed labels,
label-only output, and no new labels; the few-shot prompt adds all 13
examples as `Ticket: ...` followed by `Label: ...`. Predictions are saved to
`outputs/ticket_classification.csv` with columns `ticket_id`, `true_category`,
`zero_shot`, and `few_shot`.

The four remaining few-shot errors are:

| Ticket | Text | True category | Few-shot |
| --- | --- | --- | --- |
| T0041 | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. | plan_change | billing |
| T0094 | I want to cancel my subscription because the picture keeps freezing. | cancellation | signal |
| T0110 | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. | signal | cancellation |
| T0136 | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. | signal | cancellation |

Each mentions two intents, including negated or background intent. Add
examples and explicit rules for negation and identifying the customer's
primary request. Use a multi-label workflow when both issues need action.

Chain-of-thought prompting can be worth the extra tokens for complex cases
requiring several dependent reasoning steps or trade-off analysis. It is not
needed for this short, fixed-label classification task, where concise
instructions and examples already give strong results.

### Validated ticket extraction

Run `python ticket_extraction.py` to process all 150 tickets in file order with
the offline mock. `TicketRecord` validates an optional `subscriber_id`,
`category` (`billing`, `signal`, `plan_change`, `cancellation`, or `other`),
`urgency` (1–5), and boolean `wants_refund`. The three hand-made examples give:

| Input | Result |
| --- | --- |
| `urgency="3"` | Converted to integer `3` |
| `urgency=9` | `ValidationError`: field `urgency`, type `less_than_equal` |
| `category="refund"` | `ValidationError`: field `category`, type `literal_error` |

The LangChain prompt starts with `TICKET EXTRACTOR`, inserts
`PydanticOutputParser` format instructions using `partial`, and sends the
unmodified ticket text as the human message. On a parser error, the pipeline
appends the exact bad response as an assistant message and a human correction
request starting with `VALIDATION ERROR:`, for at most two retries.

| Outcome | Tickets |
| --- | ---: |
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| `manual_review` after two retries | 4 |

The 32 first-attempt failures comprise 16 invalid JSON replies (12 chatty
wrappers and 4 unreadable tickets) and 16 schema violations (6 urgency
values of 7 and 10 invalid categories). The client recovered **23** rate
limits; among the 146 valid records, **31** request a refund and **75** have a
null subscriber ID.

`outputs/ticket_extractions.jsonl` has one line per ticket with `ticket_id`,
`status`, `attempts`, and `record` (a validated object or `null`). In
production, `manual_review` tickets would be routed to a human support agent
rather than treated as valid extracted data.

### Retrieval-augmented policy assistant

Run `python policy_assistant.py` to evaluate the 16 policy questions. It uses
an in-memory `chromadb.Client()` collection with cosine distance and
`SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")`;
similarity is `1 - distance`. The embedding model is downloaded on first use
and runs locally. `chunk_text` uses 400 characters with 60-character overlap
and includes a start only while `start + overlap < len(text)`.

| Policy file | 400/60 chunks |
| --- | ---: |
| `cancellation_policy.txt` | 2 |
| `plan_change_policy.txt` | 3 |
| `recharge_and_refund_policy.txt` | 3 |
| `retention_offers_policy.txt` | 3 |
| `technical_support_policy.txt` | 2 |
| **Total** | **13** |

| Retrieval measure | Result |
| --- | ---: |
| Correct source in top 3, answerable | 12 / 12 |
| Correct top-1 source, answerable | 12 / 12 |
| Keyword baseline top-1, answerable | 9 / 12 |
| Answerable top-1 similarity range | 0.334–0.637 (mean 0.514) |

The four unanswerable top-1 similarities are 0.069 for the cricket question,
-0.047 for the recipe, 0.295 for the student discount, and 0.304 for
international roaming. Meaning-based retrieval can match paraphrases such as
“cheaper pack” and “downgrade” even when the exact words differ, whereas the
keyword baseline depends on shared words. The international-roaming question
is closest to being mistaken for answerable (0.304), apparently because its
availability wording resembles the retrieved regional-pack policy even though
that policy does not address roaming.

A rejection threshold of **0.32** lies between the lowest answerable similarity
(0.334) and the highest unanswerable similarity (0.304). The gap between those
ranges is only about **0.030**, leaving roughly 0.014 above and 0.016 below the
threshold; another embedding build could move a borderline question across it.
Below the threshold, `answer` returns exactly
`I don't have enough information to answer that.` without calling the model;
otherwise it sends the three source-labelled chunks as context and asks the
model to use only that context.

All **12/12** answerable grounded replies contain their expected fact, and
**4/4** unanswerable questions receive the fallback. Without grounding, all
16 questions get the same invented answer: “As of my last update, this is
usually processed within 3 working days and the fee is typically INR 500.”
The per-question results are saved to `outputs/rag_eval.csv`.

| Chunk size / overlap | Chunks | Expected fact in top 3 | Grounded answer contains fact |
| --- | ---: | ---: | ---: |
| 400 / 60 | 13 | 12 / 12 | 12 / 12 |
| 200 / 30 | 25 | 11 / 12 | 8 / 12 |

Smaller chunks can cut a policy sentence apart or separate a fact from the
context that makes it relevant. Even when the fact is retrieved, fragmented
or competing chunks can cause the mock to return a different or incomplete
sentence.

### Retention Copilot

Run `python copilot.py` to generate a brief for each of the 15 subscribers in
`outputs/retention_priority.csv`. Part B's `build_modeling_table` now lives in
`modeling/features.py` and is imported by both the Part B trainer and
`copilot.py`, so recharge features are constructed consistently. The Copilot
reads subscriber tenure and the six-month failed-recharge count from
`data/tataplay.db` with SQL; the SQL count uses `COALESCE(..., 0)` for
subscribers with no matching recharge rows. It re-scores the complete feature
row with `outputs/churn_model.joblib`, converts SQLite `None` values to
`NaN` before prediction, and checks its probability against the saved score
rounded to four decimal places.

Each brief retrieves three policy chunks, asks the offline model for one JSON
object, and validates the reply with Pydantic. Parse and consistency failures
are sent back with the previous response for up to two retries. The brief must
match the requested subscriber and risk band and cite the real
`retention_offers_policy.txt` file. The validated facts and brief are saved
one per line in `outputs/retention_briefs.jsonl`.

All **15** briefs were valid and consistent. Risk-band counts reflect the
probabilities in the current priority file:

| Risk band | Subscribers |
| --- | ---: |
| High | 14 |
| Medium | 1 |
| Low | 0 |

The generated actions follow this rule, verified against the retention policy:

| Risk band and condition | Recommended action |
| --- | --- |
| High, at least 3 failed recharges in six months | Auto-renew setup call and 7-day grace extension |
| High, fewer than 3 failed recharges and tenure of at least 12 months | Loyalty discount of 15 percent |
| High, fewer than 3 failed recharges and tenure below 12 months | Free add-on pack for 2 months |
| Medium or Low | No retention offer |

| Recommended action | Briefs |
| --- | ---: |
| Auto-renew setup call and 7-day grace extension | 4 |
| Loyalty discount of 15 percent | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer applies | 1 |

Every generated brief cites `retention_offers_policy.txt`. The action counts
depend on this model's probabilities and the subscriber tenure and failed
recharge counts; in particular, a probability near 0.40 can change a
subscriber's band and recommended action.

## Limitations and Next Steps

- The subscriber, recharge, ticket, and policy-evaluation data are synthetic;
  results may not reflect real subscriber behavior or operational constraints.
- Churn features and labels describe one as-of date and one prediction window,
  so the model has not been validated across seasons or later time periods.
- The chat client uses a deterministic offline mock, not a deployed language
  model; its extraction and brief-writing behavior does not establish real
  model quality or reliability.
- The revenue-at-risk priority list uses held-out test subscribers whose
  outcomes are already known, so it demonstrates the calculation rather than
  measuring forward-looking retention impact.
- The RAG rejection threshold separates answerable and unanswerable examples
  by only about 0.03 similarity points; small embedding changes could alter a
  borderline decision.
- The policy states that offers require desk approval and that recent offer
  acceptance can make a subscriber ineligible. Those eligibility and approval
  checks are not part of this brief-generation task and must be completed
  before any offer is made.

Next steps are to validate the model and retrieval threshold on later,
representative data; assess real-model outputs with human reviewers; and
connect offer eligibility, recent acceptance, and retention-desk approval
checks before operational use.
