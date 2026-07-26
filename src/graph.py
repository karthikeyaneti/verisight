"""
VeriSight LangGraph Orchestration.

Builds the triage pipeline as a LangGraph StateGraph with:
  START → Log Parser → [RTL Correlator → Waveform Reasoner] → RAG Lookup → Summarizer → END

Supports graceful degradation: if VCD is missing, the waveform branch is skipped;
if RTL files are missing, the RTL correlator branch is skipped.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal

from langgraph.graph import StateGraph, START, END

from src.state import TriageState
from src.agents.log_parser.agent import log_parser_node
from src.agents.rtl_correlator.agent import rtl_correlator_node
from src.agents.waveform_reasoner.agent import waveform_reasoner_node
from src.agents.summarizer.agent import summarizer_node
from src.rag.store import rag_lookup_node

logger = logging.getLogger(__name__)


def _to_dict(state) -> dict:
    """Normalize state to a dict — handles both dict and Pydantic model."""
    if isinstance(state, dict):
        return state
    return state.model_dump()


def route_after_log_parser(state) -> str:
    """
    Determine the first downstream agent based on available inputs.

    The pipeline runs sequentially:
      log_parser → rtl_correlator (if RTL) → waveform_reasoner (if VCD) → rag_lookup

    This router decides the FIRST step after log_parser.
    """
    state = _to_dict(state)
    has_rtl = len(state.get("rtl_paths", [])) > 0
    has_vcd = state.get("vcd_path") is not None

    if has_rtl:
        logger.info("Routing: log_parser → rtl_correlator")
        return "rtl_correlator"
    elif has_vcd:
        logger.info("Routing: log_parser → waveform_reasoner (no RTL)")
        return "waveform_reasoner"
    else:
        logger.warning("Routing: log_parser → rag_lookup (no RTL or VCD)")
        return "rag_lookup"


def route_after_rtl(state) -> str:
    """
    Decide whether to run waveform analysis after RTL correlation.
    """
    state = _to_dict(state)
    has_vcd = state.get("vcd_path") is not None

    if has_vcd:
        logger.info("Routing: rtl_correlator → waveform_reasoner")
        return "waveform_reasoner"
    else:
        logger.info("Routing: rtl_correlator → rag_lookup (no VCD)")
        return "rag_lookup"


def build_triage_graph():
    """
    Construct and compile the full triage LangGraph pipeline.

    Architecture:
        START
          ↓
        log_parser
          ↓ (conditional)
        rtl_correlator  ← skipped if no RTL
          ↓ (conditional)
        waveform_reasoner  ← skipped if no VCD
          ↓
        rag_lookup
          ↓
        summarizer
          ↓
        END
    """
    graph = StateGraph(TriageState)

    # ── Add Nodes ───────────────────────────────────────────
    graph.add_node("log_parser", log_parser_node)
    graph.add_node("rtl_correlator", rtl_correlator_node)
    graph.add_node("waveform_reasoner", waveform_reasoner_node)
    graph.add_node("rag_lookup", rag_lookup_node)
    graph.add_node("summarizer", summarizer_node)

    # ── Edges ───────────────────────────────────────────────

    # START → Log Parser (always)
    graph.add_edge(START, "log_parser")

    # Log Parser → conditional routing
    graph.add_conditional_edges(
        "log_parser",
        route_after_log_parser,
        {
            "rtl_correlator": "rtl_correlator",
            "waveform_reasoner": "waveform_reasoner",
            "rag_lookup": "rag_lookup",
        },
    )

    # RTL Correlator → conditional (waveform or straight to RAG)
    graph.add_conditional_edges(
        "rtl_correlator",
        route_after_rtl,
        {
            "waveform_reasoner": "waveform_reasoner",
            "rag_lookup": "rag_lookup",
        },
    )

    # Waveform Reasoner → RAG (always)
    graph.add_edge("waveform_reasoner", "rag_lookup")

    # RAG → Summarizer → END
    graph.add_edge("rag_lookup", "summarizer")
    graph.add_edge("summarizer", END)

    return graph.compile()
