"""
Unified LLM Factory for VeriSight.

Supports Anthropic (Claude), OpenAI (GPT-4o), and Google (Gemini).
Auto-detects active provider based on environment variables or explicit configuration.
"""

from __future__ import annotations

import os
import logging
from typing import Any, Optional

from src.config import get_config

logger = logging.getLogger(__name__)


def get_llm():
    """
    Instantiate and return a LangChain chat model instance based on configuration/env.

    Supported providers:
      - 'anthropic' (default if ANTHROPIC_API_KEY set)
      - 'openai' (default if OPENAI_API_KEY set)
      - 'google' / 'gemini' (default if GEMINI_API_KEY or GOOGLE_API_KEY set)
    """
    config = get_config()
    provider = os.getenv("LLM_PROVIDER", "").lower()

    anthropic_key = config.llm.api_key or os.getenv("ANTHROPIC_API_KEY", "")
    openai_key = os.getenv("OPENAI_API_KEY", "")
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")

    # Auto-detect provider if not explicitly set
    if not provider:
        if anthropic_key and anthropic_key != "your-anthropic-api-key-here":
            provider = "anthropic"
        elif openai_key:
            provider = "openai"
        elif gemini_key:
            provider = "google"
        else:
            provider = "anthropic"

    if provider == "openai":
        if not openai_key:
            logger.warning("LLM Provider is set to 'openai' but OPENAI_API_KEY is not set.")
            return None
        from langchain_openai import ChatOpenAI

        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        logger.info(f"🤖 Initializing OpenAI model: {model_name}")
        return ChatOpenAI(
            model=model_name,
            api_key=openai_key,
            timeout=config.llm.timeout,
            max_retries=config.llm.max_retries,
        )

    elif provider in ("google", "gemini"):
        if not gemini_key:
            logger.warning("LLM Provider is set to 'google' but GEMINI_API_KEY is not set.")
            return None
        from langchain_google_genai import ChatGoogleGenerativeAI

        model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        logger.info(f"🤖 Initializing Gemini model: {model_name}")
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=gemini_key,
            timeout=config.llm.timeout,
            max_retries=config.llm.max_retries,
        )

    else:  # Default: Anthropic
        if not anthropic_key or anthropic_key == "your-anthropic-api-key-here":
            logger.warning("No Anthropic API key configured.")
            return None
        from langchain_anthropic import ChatAnthropic

        model_name = config.llm.model
        logger.info(f"🤖 Initializing Anthropic model: {model_name}")
        return ChatAnthropic(
            model=model_name,
            api_key=anthropic_key,
            timeout=config.llm.timeout,
            max_retries=config.llm.max_retries,
        )
