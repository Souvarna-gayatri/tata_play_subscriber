"""Extract and validate structured ticket records with offline retries."""

import json
import logging
import os
from collections import Counter
from pathlib import Path
from typing import Literal

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompt_values import PromptValue
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langsmith import tracing_context
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import LOGGER
from ticket_classifier import RetryCounter, prompt_to_llm


ROOT = Path(__file__).resolve().parent
TICKETS_PATH = ROOT / "data" / "raw" / "tickets.csv"
OUTPUT_PATH = ROOT / "outputs" / "ticket_extractions.jsonl"


class TicketRecord(BaseModel):
    """Validated fields extracted from one support ticket."""

    subscriber_id: str | None = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def demonstrate_validation() -> None:
    """Show Pydantic coercion and field-specific validation errors."""
    data = {
        "subscriber_id": None,
        "category": "billing",
        "urgency": "3",
        "wants_refund": False,
    }
    valid = TicketRecord.model_validate(data)
    print(f"urgency '3' -> {valid.urgency} ({type(valid.urgency).__name__})")
    for field, value in (("urgency", 9), ("category", "refund")):
        try:
            TicketRecord.model_validate({**data, field: value})
        except ValidationError as exc:
            for error in exc.errors():
                print(f"{field} error: field={error['loc'][0]}, type={error['type']}")


def classify_first_failure(reply: str, counts: Counter[str]) -> None:
    """Count first-attempt JSON and schema failure kinds."""
    try:
        data = json.loads(reply)
    except json.JSONDecodeError:
        counts["invalid_json"] += 1
        if reply.startswith("Sure! Here is the extracted record:"):
            counts["chatty"] += 1
        elif reply == "I am unable to extract anything from this ticket.":
            counts["unreadable"] += 1
        return
    try:
        TicketRecord.model_validate(data)
    except ValidationError as exc:
        counts["invalid_schema"] += 1
        for error in exc.errors():
            if error["loc"] == ("urgency",):
                counts["urgency"] += 1
            elif error["loc"] == ("category",):
                counts["category"] += 1
        return
    raise ValueError("Parser rejected a response that passes JSON and schema validation.")


def main() -> None:
    """Extract all tickets in order and save valid records or manual-review cases."""
    if os.environ.get("LLM_MODE", "mock").lower() != "mock":
        raise ValueError("Ticket extraction evaluation requires LLM_MODE=mock.")
    tickets = pd.read_csv(TICKETS_PATH)
    if tickets[["ticket_id", "text"]].isna().any().any():
        raise ValueError("Ticket IDs and text must not be missing.")
    if tickets["ticket_id"].duplicated().any():
        raise ValueError("Ticket IDs must be unique.")

    demonstrate_validation()
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "TICKET EXTRACTOR. Extract the ticket fields.\n{format_instructions}",
            ),
            ("human", "{ticket}"),
            MessagesPlaceholder("history"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    last_reply: str | None = None

    def request(prompt_value: PromptValue) -> str:
        """Call the chat client and retain the exact reply for possible retries."""
        nonlocal last_reply
        last_reply = prompt_to_llm(prompt_value)
        return last_reply

    chain = prompt | request | parser
    outcomes: list[dict] = []
    failures: Counter[str] = Counter()
    retry_counter = RetryCounter()
    original_level = LOGGER.level
    LOGGER.setLevel(logging.INFO)
    LOGGER.addHandler(retry_counter)
    mock_llm.reset()
    try:
        with tracing_context(enabled=False):
            for row in tickets.itertuples(index=False):
                history: list[BaseMessage] = []
                record = None
                for attempt in range(1, 4):
                    last_reply = None
                    try:
                        record = chain.invoke({"ticket": row.text, "history": history})
                        break
                    except OutputParserException as exc:
                        if last_reply is None:
                            raise RuntimeError("Parser failed without an LLM reply.") from exc
                        if attempt == 1:
                            classify_first_failure(last_reply, failures)
                        if attempt < 3:
                            history.extend(
                                [
                                    AIMessage(content=last_reply),
                                    HumanMessage(content=f"VALIDATION ERROR: {exc}"),
                                ]
                            )
                outcomes.append(
                    {
                        "ticket_id": row.ticket_id,
                        "status": "valid" if record is not None else "manual_review",
                        "attempts": attempt,
                        "record": json.loads(record.model_dump_json()) if record else None,
                    }
                )
    finally:
        LOGGER.removeHandler(retry_counter)
        LOGGER.setLevel(original_level)
        retry_counter.close()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="\n") as output:
        for outcome in outcomes:
            output.write(json.dumps(outcome, ensure_ascii=False) + "\n")

    valid = [outcome for outcome in outcomes if outcome["record"] is not None]
    print(
        "Outcomes:",
        "first attempt=", sum(o["status"] == "valid" and o["attempts"] == 1 for o in outcomes),
        "after one retry=", sum(o["status"] == "valid" and o["attempts"] == 2 for o in outcomes),
        "manual review=", sum(o["status"] == "manual_review" for o in outcomes),
    )
    print("First-attempt failures:", dict(failures))
    print("Recovered rate limits:", retry_counter.count)
    print("Valid records:", len(valid))
    print("Want refund:", sum(o["record"]["wants_refund"] for o in valid))
    print("Null subscriber ID:", sum(o["record"]["subscriber_id"] is None for o in valid))
    print("Saved extractions:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
