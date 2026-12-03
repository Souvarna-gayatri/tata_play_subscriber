
import json
import os
import sqlite3
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import mock_llm
from llm_client import call_llm
from modeling.features import (
    AS_OF_DATE,
    ID_COLUMN,
    MODEL_FEATURES,
    WINDOW_START,
    build_modeling_table,
)
from policy_assistant import POLICIES_DIR, retrieve


ROOT = Path(__file__).resolve().parent
DATABASE_PATH = ROOT / "data" / "tataplay.db"
PRIORITY_PATH = ROOT / "outputs" / "retention_priority.csv"
SEGMENTS_PATH = ROOT / "outputs" / "segments.csv"
MODEL_PATH = ROOT / "outputs" / "churn_model.joblib"
OUTPUT_PATH = ROOT / "outputs" / "retention_briefs.jsonl"


class RetentionBrief(BaseModel):
    """Validate the structured retention action returned by the language model."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def _read_subscriber_and_recharge_rows(
    subscriber_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Read one subscriber, their recharges, and their failed count using SQLite."""
    window_start = WINDOW_START.strftime("%Y-%m-%d")
    as_of_date = AS_OF_DATE.strftime("%Y-%m-%d")
    with sqlite3.connect(DATABASE_PATH) as connection:
        subscribers = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?",
            connection,
            params=(subscriber_id,),
        )
        failed_count = pd.read_sql_query(
            """
            SELECT s.tenure_months,
                   COALESCE(
                       SUM(
                           CASE
                               WHEN r.status = 'failed'
                                AND date(r.recharge_date) BETWEEN date(?) AND date(?)
                               THEN 1
                               ELSE 0
                           END
                       ),
                       0
                   ) AS n_failed_6m
            FROM subscribers AS s
            LEFT JOIN recharges AS r
              ON r.subscriber_id = s.subscriber_id
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id
            """,
            connection,
            params=(window_start, as_of_date, subscriber_id),
        )
        recharges = pd.read_sql_query(
            """
            SELECT subscriber_id, recharge_date, status
            FROM recharges
            WHERE subscriber_id = ?
            """,
            connection,
            params=(subscriber_id,),
            parse_dates=["recharge_date"],
        )
    if len(subscribers) != 1 or len(failed_count) != 1:
        raise ValueError(f"Expected exactly one database row for {subscriber_id}.")
    return subscribers, recharges, int(failed_count.loc[0, "n_failed_6m"])


def _risk_band(probability: float) -> str:
    """Map a churn probability to the requested retention risk band."""
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def _generate_validated_brief(
    facts: dict[str, object], chunks: list[dict[str, object]]
) -> RetentionBrief:
    """Request a brief and retry parsing or consistency failures up to twice."""
    context = "\n\n".join(
        f"[{chunk['source']}]\n{chunk['text']}" for chunk in chunks
    )
    user_message = (
        f"FACTS:\n"
        f"subscriber_id: {facts['subscriber_id']}\n"
        f"risk_band: {facts['risk_band']}\n"
        f"tenure_months: {int(facts['tenure_months'])}\n"
        f"failed_recharges_6m: {int(facts['failed_recharges_6m'])}\n"
        f"segment: {facts['segment']}\n"
        f"\nPOLICY CONTEXT:\n{context}"
    )
    system_message = (
        "RETENTION BRIEF. Reply with one JSON object only. Use only the policy "
        "context to select the recommended action and its policy source."
    )
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    history: list[dict[str, str]] = []
    for attempt in range(3):
        reply = call_llm(
            [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message},
                *history,
            ]
        )
        try:
            brief = parser.parse(reply)
            if brief.subscriber_id != facts["subscriber_id"]:
                raise ValueError("Returned subscriber_id does not match the request.")
            if brief.risk_band != facts["risk_band"]:
                raise ValueError("Returned risk_band does not match the request.")
            if brief.policy_source not in {
                path.name for path in POLICIES_DIR.glob("*.txt")
            }:
                raise ValueError("Returned policy_source is not a policy file.")
            if brief.policy_source != "retention_offers_policy.txt":
                raise ValueError("Retention brief must cite the retention offers policy.")
            return brief
        except (OutputParserException, ValueError) as exc:
            if attempt == 2:
                raise RuntimeError(
                    f"Could not validate retention brief for {facts['subscriber_id']} "
                    "after three attempts."
                ) from exc
            history.extend(
                [
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": f"VALIDATION ERROR: {exc}"},
                ]
            )
    raise RuntimeError("Retention brief retry loop ended unexpectedly.")


def build_brief(subscriber_id: str) -> dict[str, object]:
    """Build and validate a policy-grounded retention brief for one subscriber."""
    scores = pd.read_csv(PRIORITY_PATH)
    score_rows = scores.loc[scores[ID_COLUMN] == subscriber_id]
    if len(score_rows) != 1:
        raise ValueError(f"Expected exactly one priority-score row for {subscriber_id}.")
    saved_probability = float(score_rows.iloc[0]["churn_probability"])

    subscribers, recharges, failed_count = _read_subscriber_and_recharge_rows(
        subscriber_id
    )
    modeling_row = build_modeling_table(subscribers, recharges)
    if int(modeling_row.iloc[0]["n_failed_6m"]) != failed_count:
        raise ValueError(f"SQL and shared feature counts disagree for {subscriber_id}.")
    model_features = modeling_row[MODEL_FEATURES].replace({None: np.nan})
    model = joblib.load(MODEL_PATH)
    positive_class = list(model.classes_).index(1)
    model_probability = float(model.predict_proba(model_features)[0, positive_class])
    if round(model_probability, 4) != round(saved_probability, 4):
        raise ValueError(
            f"Saved and re-scored probabilities disagree for {subscriber_id}: "
            f"{saved_probability:.6f} vs {model_probability:.6f}."
        )

    band = _risk_band(saved_probability)
    segments = pd.read_csv(SEGMENTS_PATH)
    segment_rows = segments.loc[segments[ID_COLUMN] == subscriber_id]
    if len(segment_rows) != 1:
        raise ValueError(f"Expected exactly one segment row for {subscriber_id}.")
    tenure_months = int(subscribers.iloc[0]["tenure_months"])
    query = (
        f"retention offer for a {band} risk subscriber with {tenure_months} "
        f"months tenure and {failed_count} failed recharges"
    )
    chunks = retrieve(query, k=3)
    if len(chunks) != 3:
        raise ValueError(f"Expected three policy chunks for {subscriber_id}.")
    facts: dict[str, object] = {
        "subscriber_id": subscriber_id,
        "churn_probability": saved_probability,
        "risk_band": band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": failed_count,
        "segment": str(segment_rows.iloc[0]["segment_name"]),
    }
    brief = _generate_validated_brief(facts, chunks)
    return {**facts, "brief": brief.model_dump()}


def main() -> None:
    """Generate JSONL retention briefs for the 15 priority-list subscribers."""
    if os.environ.get("LLM_MODE", "mock").lower() != "mock":
        raise ValueError("Retention brief generation requires LLM_MODE=mock.")
    priorities = pd.read_csv(PRIORITY_PATH)
    if len(priorities) != 15 or priorities[ID_COLUMN].duplicated().any():
        raise ValueError("The priority list must contain 15 unique subscribers.")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    mock_llm.reset()
    records = [build_brief(value) for value in priorities[ID_COLUMN]]
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    bands = pd.Series([record["risk_band"] for record in records]).value_counts()
    actions = pd.Series(
        [record["brief"]["recommended_action"] for record in records]
    ).value_counts()
    print(f"Valid briefs: {len(records)}")
    print("Risk bands:", bands.to_dict())
    print("Recommended actions:", actions.to_dict())
    print("Saved retention briefs:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
