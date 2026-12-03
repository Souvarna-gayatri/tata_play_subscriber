"""Offline-first client for OpenRouter-style chat completion requests."""

import logging
import os
import time
import warnings
from typing import TypedDict

import mock_llm


BASE_DELAY = 0.05
MAX_RETRIES = 3
MODEL = "openai/gpt-4o-mini"
LOGGER = logging.getLogger(__name__)


class ChatMessage(TypedDict):
    """A chat message in the request conversation."""

    role: str
    content: str


def call_llm(
    messages: list[ChatMessage],
    temperature: float = 0.0,
    max_tokens: int = 300,
) -> str:
    """Return chat text, retrying rate limits and warning on truncated output."""
    mode = os.environ.get("LLM_MODE", "mock").lower()
    if mode == "mock":
        url = mock_llm.URL
        token = "offline"
        post = mock_llm.post
    elif mode == "live":
        token = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not token:
            raise ValueError("OPENROUTER_API_KEY must be set when LLM_MODE=live.")
        try:
            import requests
        except ImportError as exc:
            raise RuntimeError(
                "Live mode requires requests; install requirements.txt."
            ) from exc
        url = os.environ.get("LLM_API_URL", mock_llm.URL)
        post = requests.post
    else:
        raise ValueError(f"Unsupported LLM_MODE: {mode!r}; use 'mock' or 'live'.")

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):
        response = post(url, headers=headers, json=payload, timeout=30)
        if response.status_code == 200:
            choice = response.json()["choices"][0]
            if choice["finish_reason"] == "length":
                warnings.warn(
                    "LLM response was truncated because the token limit was reached.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return choice["message"]["content"]
        if response.status_code != 429:
            raise RuntimeError(
                f"LLM API returned HTTP {response.status_code}: {response.text}"
            )
        if attempt == MAX_RETRIES:
            raise RuntimeError(
                f"LLM API rate limit persisted after {MAX_RETRIES} retries (HTTP 429)."
            )
        LOGGER.info("LLM request rate limited; retrying.", extra={"event": "rate_limit_retry"})
        time.sleep(BASE_DELAY * 2**attempt)

    raise RuntimeError("LLM request ended without a response.")
