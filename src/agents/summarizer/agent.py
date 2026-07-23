"""
Root Cause Summarizer Agent Node — LangGraph node implementation.

This agent:
1. Aggregates evidence from all upstream agents (Log Parser, RTL Correlator,
   Waveform Reasoner, RAG)
2. Uses Claude LLM to synthesize a 3-sentence root cause diagnosis
3. Produces a fix suggestion with confidence score
4. Writes the final summary into the TriageState
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.summarizer.prompts import (
    SUMMARIZER_SYSTEM_PROMPT,
    ROOT_CAUSE_SYNTHESIS_PROMPT,
    FALLBACK_SUMMARY_TEMPLATE,
)
from src.config import get_config

logger = logging.getLogger(__name__)


def _format_errors_summary(parsed_errors: list) -> str:
    """Format parsed errors for the synthesis prompt."""
    if not parsed_errors:
        return "No errors extracted from log."

    lines = []
    for e in parsed_errors[:15]:  # Limit to top 15 for token efficiency
        if isinstance(e, dict):
            lines.append(
                f"- [{e.get('error_id')}] {e.get('severity')} | "
                f"{e.get('category')} | {e.get('message', '')[:150]}"
            )
        else:
            lines.append(
                f"- [{e.error_id}] {e.severity} | "
                f"{e.category} | {e.message[:150]}"
            )
    return "\n".join(lines)


def _format_rtl_summary(rtl_correlations: list) -> str:
    """Format RTL correlations for the synthesis prompt."""
    if not rtl_correlations:
        return "No RTL correlations found."

    lines = []
    for c in rtl_correlations[:10]:
        if isinstance(c, dict):
            lines.append(
                f"- {c.get('module_name')}:{c.get('line_number')} "
                f"({c.get('file_path')}) — confidence: {c.get('confidence', 0):.0%}\n"
                f"  ```\n  {c.get('code_snippet', '')[:200]}\n  ```"
            )
        else:
            lines.append(
                f"- {c.module_name}:{c.line_number} "
                f"({c.file_path}) — confidence: {c.confidence:.0%}\n"
                f"  ```\n  {c.code_snippet[:200]}\n  ```"
            )
    return "\n".join(lines)


def _format_waveform_summary(waveform_evidence: list) -> str:
    """Format waveform evidence for the synthesis prompt."""
    if not waveform_evidence:
        return "No waveform evidence available."

    lines = []
    for w in waveform_evidence[:5]:
        if isinstance(w, dict):
            anomalies = w.get("anomalies_detected", [])
            n_signals = len(w.get("signals", []))
            lines.append(
                f"- Error {w.get('error_id')}: {n_signals} signals analyzed, "
                f"{len(anomalies)} anomalies: {', '.join(anomalies[:3])}"
            )
        else:
            lines.append(
                f"- Error {w.error_id}: {len(w.signals)} signals analyzed, "
                f"{len(w.anomalies_detected)} anomalies: "
                f"{', '.join(w.anomalies_detected[:3])}"
            )
    return "\n".join(lines)


def _format_rag_summary(rag_matches: list) -> str:
    """Format RAG matches for the synthesis prompt."""
    if not rag_matches:
        return "No similar past bugs found in knowledge base."

    lines = []
    for r in rag_matches[:5]:
        if isinstance(r, dict):
            lines.append(
                f"- [{r.get('bug_id')}] ({r.get('similarity', 0):.0%} match) "
                f"{r.get('description', '')[:150]}\n"
                f"  Fix pattern: {r.get('fix_pattern', 'N/A')[:100]}"
            )
        else:
            lines.append(
                f"- [{r.bug_id}] ({r.similarity:.0%} match) "
                f"{r.description[:150]}\n"
                f"  Fix pattern: {r.fix_pattern[:100]}"
            )
    return "\n".join(lines)


def _generate_fallback_summary(state: Dict[str, Any]) -> Dict[str, Any]:
    """Generate a non-LLM summary when API key is unavailable."""
    parsed_errors = state.get("parsed_errors", [])
    rtl_correlations = state.get("rtl_correlations", [])
    waveform_evidence = state.get("waveform_evidence", [])
    rag_matches = state.get("rag_matches", [])

    # Top errors by severity
    top_errors = ""
    for e in parsed_errors[:5]:
        if isinstance(e, dict):
            top_errors += f"- {e.get('severity')}: {e.get('message', '')[:100]}\n"

    # RTL locations
    rtl_locations = ""
    for c in rtl_correlations[:5]:
        if isinstance(c, dict):
            rtl_locations += (
                f"- {c.get('module_name')}:{c.get('line_number')} "
                f"in {c.get('file_path')}\n"
            )

    summary = FALLBACK_SUMMARY_TEMPLATE.format(
        n_errors=len(parsed_errors),
        n_correlations=len(rtl_correlations),
        n_waveform=len(waveform_evidence),
        n_rag=len(rag_matches),
        top_errors=top_errors or "None",
        rtl_locations=rtl_locations or "None",
    )

    return {
        "root_cause_summary": summary,
        "fix_suggestion": "Review top-severity errors and correlated RTL locations.",
        "confidence_score": 0.3,
    }


def summarizer_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph node: Synthesize all evidence into a root-cause diagnosis.

    Reads:  state["parsed_errors"], state["rtl_correlations"],
            state["waveform_evidence"], state["rag_matches"]
    Writes: state["root_cause_summary"], state["fix_suggestion"],
            state["confidence_score"]
    """
    logger.info("📝 Root Cause Summarizer Agent: synthesizing evidence")

    parsed_errors = state.get("parsed_errors", [])
    rtl_correlations = state.get("rtl_correlations", [])
    waveform_evidence = state.get("waveform_evidence", [])
    rag_matches = state.get("rag_matches", [])

    config = get_config()

    # ── Fallback if no API key ────────────────────────────
    if not config.llm.api_key or config.llm.api_key == "your-anthropic-api-key-here":
        logger.warning("   No API key — generating fallback summary")
        return _generate_fallback_summary(state)

    # ── Build synthesis prompt ────────────────────────────
    prompt = ROOT_CAUSE_SYNTHESIS_PROMPT.format(
        n_errors=len(parsed_errors),
        errors_summary=_format_errors_summary(parsed_errors),
        n_correlations=len(rtl_correlations),
        rtl_summary=_format_rtl_summary(rtl_correlations),
        n_waveform=len(waveform_evidence),
        waveform_summary=_format_waveform_summary(waveform_evidence),
        n_rag=len(rag_matches),
        rag_summary=_format_rag_summary(rag_matches),
    )

    # ── LLM Synthesis ─────────────────────────────────────
    try:
        llm = ChatAnthropic(
            model=config.llm.model,
            api_key=config.llm.api_key,
            timeout=config.llm.timeout,
            max_retries=config.llm.max_retries,
        )

        response = llm.invoke([
            SystemMessage(content=SUMMARIZER_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])

        content = response.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        result = json.loads(content.strip())

        logger.info(f"   ✅ Diagnosis generated (confidence: {result.get('confidence_score', 0):.0%})")

        return {
            "root_cause_summary": result.get("root_cause_summary", ""),
            "fix_suggestion": result.get("fix_suggestion", ""),
            "confidence_score": result.get("confidence_score", 0.5),
        }

    except Exception as e:
        logger.error(f"   LLM synthesis failed: {e}")
        return _generate_fallback_summary(state)
