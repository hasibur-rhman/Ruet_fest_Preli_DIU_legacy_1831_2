"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the Night Watch API."""

    llm_provider: str
    llm_api_key: str
    llm_model: str
    llm_base_url: str | None
    compiler_total_timeout_s: float
    compiler_call_timeout_s: float
    compiler_max_retries: int
    log_level: str


def get_settings() -> Settings:
    """Load and return current runtime settings from environment variables."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    default_model = "gemini-2.5-flash" if provider == "gemini" else "gpt-4o-mini"
    model = os.getenv("LLM_MODEL", "").strip() or default_model
    base_url = os.getenv("LLM_BASE_URL", "").strip() or None

    return Settings(
        llm_provider=provider,
        llm_api_key=api_key,
        llm_model=model,
        llm_base_url=base_url,
        compiler_total_timeout_s=float(os.getenv("COMPILER_TOTAL_TIMEOUT_S", "5.5")),
        compiler_call_timeout_s=float(os.getenv("COMPILER_CALL_TIMEOUT_S", "3.5")),
        compiler_max_retries=int(os.getenv("COMPILER_MAX_RETRIES", "1")),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
    )
