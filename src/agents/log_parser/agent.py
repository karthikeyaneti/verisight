"""
Log Parser Agent Node — LangGraph node implementation.

This agent:
1. Reads the raw UVM simulation log file
2. Runs 5 regex extractors to pull structured error entries
3. Uses Claude LLM to classify each error into categories
4. Writes ParsedError objects into the TriageState
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict
from uuid import uuid4

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_config
from src.agents.log_parser.parsers import parse_all, RawLogEntry
from src.agents.log_parser.prompts import (
    CLASSIFICATION_SYSTEM_PROMPT,
    CLASSIFY_ERRORS_PROMPT,
)
from src.state import ErrorCategory, ParsedError

logger = logging.getLogger(__name__)


def _raw_to_dict(entry: RawLogEntry) -> Dict[str, Any]:
    """Convert a RawLogEntry to a dict for LLM classification."""
    return {
        "error_id": f"ERR-{entry.line_number:04d}",
        "line_number": entry.line_number,
        "severity": entry.severity,
        "message": entry.message,
        "component": entry.component,
        "sim_time": entry.sim_time,
        "signal_names": entry.signal_names,
        "raw_text": entry.raw_text[:300],  # Truncate for token efficiency
    }


def _classify_with_llm(
    raw_entries: list[RawLogEntry],
) -> list[Dict[str, Any]]:
    """
    Use Claude to classify raw log entries into error categories.

    Falls back to regex-only classification if LLM call fails.
    """
    config = get_config()

    if not config.llm.api_key or config.llm.api_key == "your-anthropic-api-key-here":
        logger.warning("No Anthropic API key configured — using regex-only classification")
        return []

    entry_dicts = [_raw_to_dict(e) for e in raw_entries]

    try:
        llm = ChatAnthropic(
            model=config.llm.model,
            api_key=config.llm.api_key,
            timeout=config.llm.timeout,
            max_retries=config.llm.max_retries,
        )

        prompt = CLASSIFY_ERRORS_PROMPT.format(
            errors_json=json.dumps(entry_dicts, indent=2)
        )

        response = llm.invoke([
            SystemMessage(content=CLASSIFICATION_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])

        # Parse LLM response as JSON
        content = response.content
        # Strip markdown code fences if present
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        return json.loads(content.strip())

    except Exception as e:
        logger.error(f"LLM classification failed: {e}. Using regex-only fallback.")
        return []


def _guess_category_from_regex(entry: RawLogEntry) -> ErrorCategory:
    """Fallback category assignment based on regex patterns and keywords."""
    msg_lower = entry.message.lower()
    raw_lower = entry.raw_text.lower()

    if "x-prop" in msg_lower or "x_prop" in msg_lower or "unknown" in msg_lower:
        return ErrorCategory.X_PROPAGATION
    elif "assertion" in msg_lower or "assert" in raw_lower:
        return ErrorCategory.ASSERTION_FAILURE
    elif "tlm" in msg_lower or "port" in msg_lower or "socket" in msg_lower:
        return ErrorCategory.TLM_SOCKET_ERROR
    elif "timeout" in msg_lower or "timed out" in msg_lower:
        return ErrorCategory.TIMEOUT
    elif "phase" in msg_lower or "objection" in msg_lower:
        return ErrorCategory.UVM_PHASE_ERROR
    elif "config_db" in msg_lower or "config" in msg_lower:
        return ErrorCategory.CONFIG_DB_ERROR
    elif "mismatch" in msg_lower or "scoreboard" in msg_lower:
        return ErrorCategory.SCOREBOARD_MISMATCH
    else:
        return ErrorCategory.UNKNOWN


def _to_dict(state) -> Dict[str, Any]:
    """Normalize state to a dict — handles both dict and Pydantic model."""
    if isinstance(state, dict):
        return state
    return state.model_dump()


def log_parser_node(state) -> Dict[str, Any]:
    """
    LangGraph node: Parse UVM simulation log and extract structured errors.

    Reads:  state["log_path"]
    Writes: state["parsed_errors"]
    """
    state = _to_dict(state)
    log_path = state.get("log_path", "")
    logger.info(f"🔍 Log Parser Agent: reading {log_path}")

    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            log_text = f.read()
    except FileNotFoundError:
        logger.error(f"Log file not found: {log_path}")
        return {
            "parsed_errors": [],
            "pipeline_errors": state.get("pipeline_errors", [])
            + [f"Log file not found: {log_path}"],
        }

    # ── Step 1: Regex extraction ───────────────────────────
    raw_entries = parse_all(log_text)
    logger.info(f"   Regex extracted {len(raw_entries)} raw entries")

    if not raw_entries:
        logger.warning("   No errors found in log file")
        return {"parsed_errors": []}

    # ── Step 2: LLM classification ─────────────────────────
    llm_classifications = _classify_with_llm(raw_entries)
    llm_map = {c.get("error_id", ""): c for c in llm_classifications}

    # ── Step 3: Build ParsedError objects ──────────────────
    parsed_errors = []
    for entry in raw_entries:
        error_id = f"ERR-{entry.line_number:04d}"
        llm_data = llm_map.get(error_id, {})

        # Prefer LLM category, fall back to regex guess
        category_str = llm_data.get("category", "")
        try:
            category = ErrorCategory(category_str)
        except ValueError:
            category = _guess_category_from_regex(entry)

        # Merge signal names from regex + LLM
        llm_signals = llm_data.get("signal_names", [])
        all_signals = list(set(entry.signal_names + llm_signals))

        parsed_errors.append(ParsedError(
            error_id=error_id,
            category=category,
            message=entry.message,
            uvm_component=entry.component or llm_data.get("related_module"),
            timestamp_sim=entry.sim_time,
            timestamp_log_line=entry.line_number,
            severity=entry.severity,
            signal_names=all_signals,
            raw_text=entry.raw_text,
        ))

    logger.info(f"   ✅ Classified {len(parsed_errors)} errors")

    # Log severity breakdown
    sevs = {}
    for e in parsed_errors:
        sevs[e.severity] = sevs.get(e.severity, 0) + 1
    for sev, count in sorted(sevs.items()):
        logger.info(f"      {sev}: {count}")

    return {
        "parsed_errors": [e.model_dump() for e in parsed_errors],
    }
