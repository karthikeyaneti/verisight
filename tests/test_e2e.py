"""
End-to-End Integration Tests for VeriSight Pipeline.

Validates:
- Full pipeline execution with sample fixtures
- Graceful degradation with missing inputs
- State propagation through LangGraph nodes
- Report generation (HTML + JSON)
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from src.state import TriageState, ParsedError, ErrorCategory
from src.report.generator import ReportGenerator

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SAMPLE_LOG = FIXTURES_DIR / "sample_uvm.log"
SAMPLE_RTL = FIXTURES_DIR / "sample_design.v"
SAMPLE_VCD = FIXTURES_DIR / "sample_dump.vcd"


class TestTriageState:
    """Test the TriageState Pydantic model."""

    def test_create_minimal_state(self):
        state = TriageState(log_path="test.log")
        assert state.log_path == "test.log"
        assert state.parsed_errors == []
        assert state.rtl_paths == []
        assert state.vcd_path is None

    def test_create_full_state(self):
        state = TriageState(
            log_path="test.log",
            rtl_paths=["design.v"],
            vcd_path="dump.vcd",
        )
        assert len(state.rtl_paths) == 1
        assert state.vcd_path == "dump.vcd"

    def test_state_serialization(self):
        state = TriageState(log_path="test.log")
        d = state.model_dump()
        assert isinstance(d, dict)
        assert d["log_path"] == "test.log"

        # Roundtrip
        restored = TriageState(**d)
        assert restored.log_path == state.log_path

    def test_parsed_error_model(self):
        error = ParsedError(
            error_id="ERR-0001",
            category=ErrorCategory.X_PROPAGATION,
            message="X-propagation on ALU result",
            timestamp_log_line=42,
            severity="UVM_ERROR",
            signal_names=["tb.dut.alu.result"],
        )
        assert error.category == ErrorCategory.X_PROPAGATION
        assert len(error.signal_names) == 1


class TestLogParserNode:
    """Test the log parser LangGraph node."""

    def test_log_parser_with_sample_log(self):
        if not SAMPLE_LOG.exists():
            pytest.skip("Sample log fixture not found")

        from src.agents.log_parser.agent import log_parser_node

        state = {"log_path": str(SAMPLE_LOG), "pipeline_errors": []}
        result = log_parser_node(state)

        assert "parsed_errors" in result
        assert len(result["parsed_errors"]) > 0

    def test_log_parser_missing_file(self):
        from src.agents.log_parser.agent import log_parser_node

        state = {"log_path": "/nonexistent/file.log", "pipeline_errors": []}
        result = log_parser_node(state)

        assert len(result["parsed_errors"]) == 0
        assert len(result["pipeline_errors"]) > 0


class TestRTLCorrelatorNode:
    """Test the RTL correlator LangGraph node."""

    def test_rtl_correlator_with_sample(self):
        if not SAMPLE_RTL.exists():
            pytest.skip("Sample RTL fixture not found")

        from src.agents.rtl_correlator.agent import rtl_correlator_node

        # Create some parsed errors with signal names
        parsed_errors = [
            {
                "error_id": "ERR-0001",
                "category": "x_propagation",
                "message": "X on result",
                "timestamp_log_line": 1,
                "severity": "UVM_ERROR",
                "signal_names": ["result"],
                "uvm_component": None,
                "timestamp_sim": 1000,
                "raw_text": "test",
            }
        ]

        state = {
            "rtl_paths": [str(SAMPLE_RTL)],
            "parsed_errors": parsed_errors,
        }
        result = rtl_correlator_node(state)

        assert "rtl_correlations" in result

    def test_rtl_correlator_no_files(self):
        from src.agents.rtl_correlator.agent import rtl_correlator_node

        state = {"rtl_paths": [], "parsed_errors": []}
        result = rtl_correlator_node(state)

        assert result["rtl_correlations"] == []


class TestReportGenerator:
    """Test the HTML and JSON report generator."""

    def test_generate_json_report(self, tmp_path):
        state = TriageState(
            log_path="test.log",
            root_cause_summary="Test diagnosis",
            fix_suggestion="Test fix",
            confidence_score=0.85,
            execution_time_seconds=10.5,
        )

        gen = ReportGenerator(output_dir=tmp_path)
        json_path = gen.generate_json(state)

        assert json_path.exists()
        data = json.loads(json_path.read_text())
        assert data["diagnosis"]["root_cause_summary"] == "Test diagnosis"
        assert data["diagnosis"]["confidence_score"] == 0.85

    def test_generate_html_report(self, tmp_path):
        state = TriageState(
            log_path="test.log",
            root_cause_summary="Test diagnosis",
            fix_suggestion="Test fix",
            confidence_score=0.85,
            execution_time_seconds=10.5,
        )

        gen = ReportGenerator(output_dir=tmp_path)
        html_path = gen.generate_html(state)

        assert html_path.exists()
        html_content = html_path.read_text()
        assert "VeriSight" in html_content
        assert "Test diagnosis" in html_content
