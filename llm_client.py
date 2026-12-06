import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
MODEL_NAME = "openai/gpt-4o-mini"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-20b"

STATS = {
    "rate_limits_recovered": 0,
    "last_finish_reason": None,
}


def reset_stats():
    """Reset rate limit and finish reason tracking counters."""
    STATS["rate_limits_recovered"] = 0
    STATS["last_finish_reason"] = None


def resolve_endpoint():
    """Return (url, api_key, post_fn) for mock_llm by default or a live endpoint when LLM_MODE=live."""
    if os.environ.get("LLM_MODE", "").strip().lower() == "live":
        openrouter_or_generic = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("LLM_API_KEY")
        key = openrouter_or_generic or os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("Set OPENROUTER_API_KEY, LLM_API_KEY, or GROQ_API_KEY when LLM_MODE=live.")
        default_url = mock_llm.URL if openrouter_or_generic else GROQ_URL
        return os.environ.get("LLM_URL") or default_url, key, requests.post
    return mock_llm.URL, "mock-offline-token", mock_llm.post


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send messages to the LLM API, retry on HTTP 429 rate limits, and return the reply."""
    url, api_key, post_fn = resolve_endpoint()
    is_live = os.environ.get("LLM_MODE", "").strip().lower() == "live"
    default_model = GROQ_MODEL if (is_live and url == GROQ_URL) else MODEL_NAME
    headers = {
        "Authorization": "Bearer " + api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "model": os.environ.get("LLM_MODEL") or default_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for retry in range(MAX_RETRIES + 1):
        resp = post_fn(url, headers=headers, json=payload, timeout=30)

        if resp.status_code == 200:
            if retry > 0:
                STATS["rate_limits_recovered"] += retry
            choice = resp.json()["choices"][0]
            reason = choice.get("finish_reason")
            STATS["last_finish_reason"] = reason
            if reason == "length":
                print("Warning: response truncated (finish_reason='length', max_tokens=", max_tokens, ").")
            return choice["message"]["content"]

        if resp.status_code == 429:
            if retry < MAX_RETRIES:
                time.sleep(BASE_DELAY * (2 ** retry))
                continue
            raise RuntimeError("Exceeded max retries (3) after HTTP 429 rate limits.")

        raise RuntimeError("LLM request failed with HTTP ", resp.status_code, ": ", resp.text)
