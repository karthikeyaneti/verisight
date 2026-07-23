"""
VeriSight Shared Triage State Schema.

Defines the TriageState that flows through the LangGraph pipeline,
along with all intermediate data models populated by each agent.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ErrorCategory(str, Enum):
    """Classification categories for parsed UVM/simulation errors."""

    UVM_PHASE_ERROR = "uvm_phase_error"
    ASSERTION_FAILURE = "assertion_failure"
    TLM_SOCKET_ERROR = "tlm_socket_error"
    TIMEOUT = "timeout"
    X_PROPAGATION = "x_propagation"
    CONFIG_DB_ERROR = "config_db_error"
    SCOREBOARD_MISMATCH = "scoreboard_mismatch"
    UNKNOWN = "unknown"


class Severity(str, Enum):
    """UVM severity levels."""

    UVM_FATAL = "UVM_FATAL"
    UVM_ERROR = "UVM_ERROR"
    UVM_WARNING = "UVM_WARNING"
    UVM_INFO = "UVM_INFO"


# ---------------------------------------------------------------------------
# Agent-Produced Data Models
# ---------------------------------------------------------------------------

class ParsedError(BaseModel):
    """A single error extracted from the UVM simulation log."""

    error_id: str
    category: ErrorCategory
    message: str
    uvm_component: Optional[str] = None
    timestamp_sim: Optional[int] = None  # Simulation time in ns
    timestamp_log_line: int
    severity: str  # UVM_FATAL, UVM_ERROR, UVM_WARNING
    signal_names: List[str] = Field(default_factory=list)
    raw_text: Optional[str] = None  # Original log line(s)


class RTLCorrelation(BaseModel):
    """Mapping of an error to a specific RTL source location."""

    error_id: str
    module_name: str
    file_path: str
    line_number: int
    code_snippet: str
    confidence: float = Field(ge=0.0, le=1.0)  # 0.0–1.0
    x_trace_path: Optional[List[str]] = None  # From x-tracer (post-MVP)


class WaveformEvidence(BaseModel):
    """Signal-level evidence from waveform analysis at failure time."""

    error_id: str
    signals: List[Dict[str, Any]]  # SignalSnapshot dicts
    anomalies_detected: List[str]
    failure_window_ns: int


class RAGMatch(BaseModel):
    """A similar past bug retrieved from the RAG vector store."""

    bug_id: str
    similarity: float = Field(ge=0.0, le=1.0)
    description: str
    fix_pattern: str
    category: Optional[str] = None
    tags: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Pipeline State — flows through LangGraph
# ---------------------------------------------------------------------------

class TriageState(BaseModel):
    """
    Shared state passed through the LangGraph triage pipeline.

    Each agent reads its required inputs and writes its outputs
    into this state object. The state accumulates evidence as it
    flows from Log Parser → RTL Correlator / Waveform Reasoner
    → RAG Lookup → Summarizer.
    """

    # ── Inputs ──────────────────────────────────────────────
    log_path: str
    rtl_paths: List[str] = Field(default_factory=list)
    vcd_path: Optional[str] = None

    # ── Agent Outputs (populated progressively) ─────────────
    parsed_errors: List[ParsedError] = Field(default_factory=list)
    rtl_correlations: List[RTLCorrelation] = Field(default_factory=list)
    waveform_evidence: List[WaveformEvidence] = Field(default_factory=list)
    rag_matches: List[RAGMatch] = Field(default_factory=list)

    # ── Final Output ────────────────────────────────────────
    root_cause_summary: Optional[str] = None
    fix_suggestion: Optional[str] = None
    confidence_score: Optional[float] = None
    html_report_path: Optional[str] = None
    json_report: Optional[Dict[str, Any]] = None

    # ── Metadata ────────────────────────────────────────────
    pipeline_errors: List[str] = Field(default_factory=list)
    execution_time_seconds: Optional[float] = None
