"""
Pydantic Models for VeriSight Data Validation.

These models define the JSON output schema for the triage report
and are used for validation of the final pipeline output. They
complement the TriageState (which is the internal pipeline state)
with a clean, API-friendly output format.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Output Report Models
# ---------------------------------------------------------------------------

class ErrorSummary(BaseModel):
    """Summary of a parsed error for the final report."""

    error_id: str
    severity: str
    category: str
    message: str
    uvm_component: Optional[str] = None
    timestamp_sim: Optional[int] = None
    timestamp_log_line: int
    signal_names: List[str] = Field(default_factory=list)


class RTLCorrelationSummary(BaseModel):
    """Summary of an RTL correlation for the final report."""

    error_id: str
    module_name: str
    file_path: str
    line_number: int
    code_snippet: str
    confidence: float


class WaveformSummary(BaseModel):
    """Summary of waveform evidence for the final report."""

    error_id: str
    n_signals_analyzed: int
    anomalies: List[str]
    failure_window_ns: int


class RAGMatchSummary(BaseModel):
    """Summary of a RAG match for the final report."""

    bug_id: str
    similarity: float
    description: str
    fix_pattern: str
    category: Optional[str] = None


class DiagnosisSummary(BaseModel):
    """The AI-generated root cause diagnosis."""

    root_cause_summary: Optional[str] = None
    fix_suggestion: Optional[str] = None
    confidence_score: Optional[float] = None


class PipelineInputs(BaseModel):
    """Record of pipeline input files."""

    log_path: str
    rtl_paths: List[str] = Field(default_factory=list)
    vcd_path: Optional[str] = None


class TriageReport(BaseModel):
    """
    Complete triage report — the validated JSON output schema.

    This is the final output format of the VeriSight pipeline,
    suitable for API responses, storage, and downstream consumption.
    """

    verisight_version: str = "0.1.0"
    generated_at: datetime = Field(default_factory=datetime.now)
    execution_time_seconds: Optional[float] = None

    inputs: PipelineInputs
    diagnosis: DiagnosisSummary

    errors: List[ErrorSummary] = Field(default_factory=list)
    rtl_correlations: List[RTLCorrelationSummary] = Field(default_factory=list)
    waveform_evidence: List[WaveformSummary] = Field(default_factory=list)
    rag_matches: List[RAGMatchSummary] = Field(default_factory=list)

    pipeline_warnings: List[str] = Field(default_factory=list)

    class Config:
        json_schema_extra = {
            "example": {
                "verisight_version": "0.1.0",
                "generated_at": "2026-07-23T10:30:00",
                "execution_time_seconds": 34.2,
                "inputs": {
                    "log_path": "tests/fixtures/sample_uvm.log",
                    "rtl_paths": ["tests/fixtures/sample_design.v"],
                    "vcd_path": "tests/fixtures/sample_dump.vcd",
                },
                "diagnosis": {
                    "root_cause_summary": "The ALU pipeline register stage_2_reg is not reset-initialized, causing X-propagation through the datapath when the processor exits reset.",
                    "fix_suggestion": "Add async reset to stage_2_reg in alu_pipeline.v:47 — `always_ff @(posedge clk or negedge rst_n)`",
                    "confidence_score": 0.87,
                },
                "errors": [],
                "rtl_correlations": [],
                "waveform_evidence": [],
                "rag_matches": [],
                "pipeline_warnings": [],
            }
        }
