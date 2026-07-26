"""
Waveform Reasoning Agent Node — LangGraph node implementation.

This agent:
1. Loads VCD/FST waveform using pywellen (Rust-accelerated)
2. Extracts signal states at failure timestamps from parsed errors
3. Detects anomalies (X-values, stuck signals, glitches)
4. Uses Claude LLM to reason about signal behavior and diagnose issues
5. Writes WaveformEvidence objects into the TriageState
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.waveform_reasoner.waveform_adapter import WaveformEngine
from src.config import get_config
from src.state import ParsedError, WaveformEvidence

logger = logging.getLogger(__name__)


WAVEFORM_REASONING_PROMPT = """\
You are an expert VLSI Verification Engineer analyzing waveform data from a \
failed simulation. Given the signal states and detected anomalies around a \
failure point, provide a concise analysis.

For each failure point, identify:
1. Which signals show abnormal behavior
2. The likely cause (X-propagation, timing violation, protocol error, etc.)
3. Temporal relationships between signal changes

Signal data at failure time {failure_time}ns (±{window}ns window):
{signal_data}

Detected anomalies:
{anomalies}

Error context:
{error_context}

Respond with a JSON object:
{{
  "analysis": "1-2 sentence description of waveform evidence",
  "anomalies_confirmed": ["list of confirmed anomaly descriptions"],
  "suspected_root_signal": "signal most likely at fault",
  "confidence": 0.0-1.0
}}
"""


def _to_dict(state) -> Dict[str, Any]:
    """Normalize state to a dict — handles both dict and Pydantic model."""
    if isinstance(state, dict):
        return state
    return state.model_dump()


def waveform_reasoner_node(state) -> Dict[str, Any]:
    """
    LangGraph node: Analyze waveform data at failure points.

    Reads:  state["vcd_path"], state["parsed_errors"]
    Writes: state["waveform_evidence"]
    """
    state = _to_dict(state)
    vcd_path = state.get("vcd_path")
    raw_errors = state.get("parsed_errors", [])

    if not vcd_path:
        logger.warning("📊 Waveform Reasoner: no VCD file provided, skipping")
        return {"waveform_evidence": []}

    logger.info(f"📊 Waveform Reasoner Agent: analyzing {vcd_path}")

    # ── Step 1: Load waveform ─────────────────────────────
    engine = WaveformEngine(vcd_path)
    if not engine.loaded:
        logger.error("   Failed to load waveform — skipping waveform analysis")
        return {
            "waveform_evidence": [],
            "pipeline_errors": state.get("pipeline_errors", [])
            + [f"Failed to load waveform: {vcd_path}"],
        }

    # ── Step 2: Convert raw errors to ParsedError objects ─
    errors = []
    for e in raw_errors:
        if isinstance(e, dict):
            errors.append(ParsedError(**e))
        else:
            errors.append(e)

    # Filter to errors with simulation timestamps
    timed_errors = [e for e in errors if e.timestamp_sim is not None]
    if not timed_errors:
        logger.warning("   No errors with simulation timestamps — using all errors")
        timed_errors = errors

    # ── Step 3: Extract signals at each failure point ─────
    config = get_config()
    evidence_list: List[WaveformEvidence] = []
    window_ns = 100

    for error in timed_errors:
        failure_time = error.timestamp_sim or 0
        signal_paths = error.signal_names

        if not signal_paths:
            logger.info(f"   {error.error_id}: no signal names to query")
            continue

        # Get signal snapshots
        snapshots = engine.get_signals_at_failure(
            signal_paths, failure_time, window_ns
        )

        # Detect anomalies
        anomalies = engine.detect_anomalies(
            signal_paths, failure_time, window_ns
        )

        anomaly_descriptions = [a.description for a in anomalies]

        # ── Step 4: LLM reasoning (optional) ─────────────
        if config.llm.api_key and config.llm.api_key != "your-anthropic-api-key-here":
            try:
                llm_anomalies = _llm_reason_about_waveform(
                    snapshots, anomalies, error, failure_time, window_ns, config
                )
                if llm_anomalies:
                    anomaly_descriptions = llm_anomalies
            except Exception as e:
                logger.warning(f"   LLM waveform reasoning failed: {e}")

        evidence_list.append(WaveformEvidence(
            error_id=error.error_id,
            signals=[
                {
                    "path": s.path,
                    "value": s.value,
                    "timestamp": s.timestamp,
                    "transitions": s.transitions_in_window,
                    "is_x": s.is_x,
                }
                for s in snapshots
            ],
            anomalies_detected=anomaly_descriptions,
            failure_window_ns=window_ns,
        ))

    logger.info(f"   ✅ Analyzed {len(evidence_list)} failure points")

    return {
        "waveform_evidence": [e.model_dump() for e in evidence_list],
    }


def _llm_reason_about_waveform(
    snapshots, anomalies, error, failure_time, window_ns, config
) -> List[str]:
    """Use Claude to provide deeper reasoning about waveform anomalies."""
    llm = ChatAnthropic(
        model=config.llm.model,
        api_key=config.llm.api_key,
        timeout=config.llm.timeout,
        max_retries=config.llm.max_retries,
    )

    signal_data = json.dumps(
        [{"path": s.path, "value": s.value, "transitions": len(s.transitions_in_window)}
         for s in snapshots],
        indent=2,
    )
    anomaly_text = "\n".join(
        f"- {a.anomaly_type}: {a.description}" for a in anomalies
    ) or "No anomalies detected by heuristic analysis."

    prompt = WAVEFORM_REASONING_PROMPT.format(
        failure_time=failure_time,
        window=window_ns,
        signal_data=signal_data,
        anomalies=anomaly_text,
        error_context=f"{error.severity}: {error.message}",
    )

    response = llm.invoke([
        SystemMessage(content="You are a VLSI waveform analysis expert."),
        HumanMessage(content=prompt),
    ])

    content = response.content
    if "```json" in content:
        content = content.split("```json")[1].split("```")[0]
    elif "```" in content:
        content = content.split("```")[1].split("```")[0]

    result = json.loads(content.strip())
    return result.get("anomalies_confirmed", [])
