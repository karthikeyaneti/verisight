"""
VeriSight LangGraph Orchestration.

Builds the triage pipeline as a LangGraph StateGraph with:
  START → Log Parser → [RTL Correlator ‖ Waveform Reasoner] → RAG Lookup → Summarizer → END

Supports graceful degradation: if VCD is missing, the waveform branch is skipped;
if RTL files are missing, the RTL correlator branch is skipped.
"""

from __future__ import annotations

import logging
from typing import Literal

from langgraph.graph import StateGraph, START, END

from src.state import TriageState
from src.agents.log_parser.agent import log_parser_node
from src.agents.rtl_correlator.agent import rtl_correlator_node
from src.agents.waveform_reasoner.agent import waveform_reasoner_node
from src.agents.summarizer.agent import summarizer_node
from src.rag.store import rag_lookup_node

logger = logging.getLogger(__name__)


def fan_out_router(state: TriageState) -> Literal["both", "rtl_only", "waveform_only", "direct"]:
    """
    Determine which downstream agents to invoke based on available inputs.

    Returns:
        "both"          – RTL files and VCD waveform are both available.
        "rtl_only"      – Only RTL files provided, skip waveform analysis.
        "waveform_only" – Only VCD provided, skip RTL correlation.
        "direct"        – Neither RTL nor VCD available, go straight to RAG.
    """
    has_rtl = len(state.rtl_paths) > 0
    has_vcd = state.vcd_path is not None

    if has_rtl and has_vcd:
        logger.info("Fan-out: routing to BOTH rtl_correlator and waveform_reasoner")
        return "both"
    elif has_rtl:
        logger.info("Fan-out: routing to rtl_correlator only (no VCD)")
        return "rtl_only"
    elif has_vcd:
        logger.info("Fan-out: routing to waveform_reasoner only (no RTL)")
        return "waveform_only"
    else:
        logger.warning("Fan-out: no RTL or VCD provided, skipping to RAG lookup")
        return "direct"


def build_triage_graph() -> StateGraph:
    """
    Construct and compile the full triage LangGraph pipeline.

    Architecture:
        ┌─────────────────────────────────────────┐
        │  START                                   │
        │    ↓                                     │
        │  log_parser                              │
        │    ↓ (conditional fan-out)               │
        │  ┌──────────────┬───────────────────┐   │
        │  │rtl_correlator│waveform_reasoner  │   │
        │  └──────┬───────┴────────┬──────────┘   │
        │         └───────┬────────┘              │
        │                 ↓                        │
        │           rag_lookup                     │
        │                 ↓                        │
        │           summarizer                     │
        │                 ↓                        │
        │               END                        │
        └─────────────────────────────────────────┘
    """
    graph = StateGraph(TriageState)

    # ── Add Nodes ───────────────────────────────────────────
    graph.add_node("log_parser", log_parser_node)
    graph.add_node("rtl_correlator", rtl_correlator_node)
    graph.add_node("waveform_reasoner", waveform_reasoner_node)
    graph.add_node("rag_lookup", rag_lookup_node)
    graph.add_node("summarizer", summarizer_node)

    # ── Edges ───────────────────────────────────────────────

    # Sequential: START → Log Parser
    graph.add_edge(START, "log_parser")

    # Conditional fan-out from Log Parser
    graph.add_conditional_edges(
        "log_parser",
        fan_out_router,
        {
            "both": ["rtl_correlator", "waveform_reasoner"],
            "rtl_only": ["rtl_correlator"],
            "waveform_only": ["waveform_reasoner"],
            "direct": ["rag_lookup"],
        },
    )

    # Fan-in: both analysis branches converge at RAG Lookup
    graph.add_edge("rtl_correlator", "rag_lookup")
    graph.add_edge("waveform_reasoner", "rag_lookup")

    # RAG → Summarizer → END
    graph.add_edge("rag_lookup", "summarizer")
    graph.add_edge("summarizer", END)

    return graph.compile()
