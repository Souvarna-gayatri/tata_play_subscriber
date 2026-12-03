"""Evaluate ticket classification prompts against the offline chat mock."""

import logging
import os
from pathlib import Path

import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompt_values import PromptValue
from langchain_core.prompts import ChatPromptTemplate
from langsmith import tracing_context

import mock_llm
from llm_client import LOGGER, ChatMessage, call_llm


ROOT = Path(__file__).resolve().parent
TICKETS_PATH = ROOT / "data" / "raw" / "tickets.csv"
EXAMPLES_PATH = ROOT / "data" / "raw" / "few_shot_examples.csv"
OUTPUT_PATH = ROOT / "outputs" / "ticket_classification.csv"
LABELS = ("billing", "signal", "plan_change", "cancellation")
WEAK_PROMPT = "TICKET CLASSIFIER. Classify the ticket."
STRONG_PROMPT = (
    "TICKET CLASSIFIER. You are a support ticket classifier. "
    "Classify the ticket into exactly one of these four labels: "
    "billing, signal, plan_change, cancellation. "
    "Respond with only the label. Do not create new labels."
)
PROMPT = ChatPromptTemplate.from_messages(
    [("system", "{instructions}"), ("human", "{ticket}")]
)


class RetryCounter(logging.Handler):
    """Count rate-limit retries issued by the chat client."""

    def __init__(self) -> None:
        """Create an empty counter."""
        super().__init__()
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        """Count rate-limit retry log records."""
        if getattr(record, "event", None) == "rate_limit_retry":
            self.count += 1


def prompt_to_llm(prompt_value: PromptValue) -> str:
    """Convert LangChain messages to chat API roles and return the response."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    messages: list[ChatMessage] = []
    for message in prompt_value.to_messages():
        if message.type not in role_map:
            raise ValueError(f"Unsupported prompt message type: {message.type}")
        if not isinstance(message.content, str):
            raise TypeError("Only text prompt messages are supported.")
        messages.append({"role": role_map[message.type], "content": message.content})
    return call_llm(messages)


def few_shot_prompt(examples: pd.DataFrame) -> str:
    """Append the example ticket-label pairs in the mock's expected format."""
    if len(examples) != 13 or examples[["text", "label"]].isna().any().any():
        raise ValueError("Expected 13 nonmissing few-shot examples.")
    if not examples["label"].isin(LABELS).all():
        raise ValueError("Few-shot examples contain an unsupported label.")
    formatted = "\n\n".join(
        f"Ticket: {row.text}\nLabel: {row.label}"
        for row in examples.itertuples(index=False)
    )
    return f"{STRONG_PROMPT}\n\n{formatted}"


def evaluate_prompt(
    tickets: pd.DataFrame, instructions: str
) -> tuple[list[str], int]:
    """Classify tickets offline after resetting the mock and count recovered 429s."""
    if os.environ.get("LLM_MODE", "mock").lower() != "mock":
        raise ValueError("Ticket evaluation requires LLM_MODE=mock.")
    mock_llm.reset()
    counter = RetryCounter()
    original_level = LOGGER.level
    LOGGER.setLevel(logging.INFO)
    LOGGER.addHandler(counter)
    try:
        chain = PROMPT | prompt_to_llm | StrOutputParser()
        with tracing_context(enabled=False):
            predictions = [
                chain.invoke({"instructions": instructions, "ticket": text})
                for text in tickets["text"]
            ]
    finally:
        LOGGER.removeHandler(counter)
        LOGGER.setLevel(original_level)
        counter.close()
    return predictions, counter.count


def main() -> None:
    """Run the three prompt experiments and save zero- and few-shot outputs."""
    tickets = pd.read_csv(TICKETS_PATH)
    examples = pd.read_csv(EXAMPLES_PATH)
    if tickets[["ticket_id", "text", "true_category"]].isna().any().any():
        raise ValueError("Ticket IDs, text, and true categories must not be missing.")
    readable = tickets.loc[tickets["text"].str.strip() != "..."].copy()
    if len(readable) != 146:
        raise ValueError(f"Expected 146 readable tickets, found {len(readable)}.")
    if readable["ticket_id"].duplicated().any():
        raise ValueError("Readable ticket IDs must be unique.")

    experiments = {
        "weak": WEAK_PROMPT,
        "zero_shot": STRONG_PROMPT,
        "few_shot": few_shot_prompt(examples),
    }
    results = readable[["ticket_id", "true_category"]].reset_index(drop=True)
    for name, instructions in experiments.items():
        predictions, retries = evaluate_prompt(readable, instructions)
        results[name] = predictions
        valid = results[name].isin(LABELS).sum()
        correct = (results[name] == results["true_category"]).sum()
        print(
            f"{name}: valid={valid}/{len(results)}, correct={correct}/{len(results)}, "
            f"accuracy={correct / len(results) * 100:.2f}%, "
            f"recovered_429={retries}"
        )

    wrong = results.loc[results["few_shot"] != results["true_category"]]
    print("\nFew-shot errors:")
    print(
        wrong.merge(readable[["ticket_id", "text"]], on="ticket_id")[
            ["ticket_id", "text", "true_category", "few_shot"]
        ].to_string(index=False)
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results[["ticket_id", "true_category", "zero_shot", "few_shot"]].to_csv(
        OUTPUT_PATH, index=False
    )
    print(f"\nSaved classification results: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
