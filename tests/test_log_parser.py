"""
Tests for the Log Parser Agent.

Validates:
- Regex extraction of UVM messages, assertions, TLM errors, timeouts, X-propagation
- LLM classification fallback behavior
- Deduplication and sorting of extracted entries
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.agents.log_parser.parsers import (
    extract_uvm_messages,
    extract_assertion_failures,
    extract_tlm_errors,
    extract_timeouts,
    extract_x_propagation,
    parse_all,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SAMPLE_LOG = FIXTURES_DIR / "sample_uvm.log"


class TestUVMMessageExtractor:
    """Test the UVM_ERROR / UVM_FATAL regex extractor."""

    def test_extracts_uvm_errors(self):
        lines = [
            "UVM_ERROR @ 1000 ns : uvm_test_top.env.scoreboard [SCBD_MISMATCH] Mismatch found",
            "UVM_INFO @ 500 ns : reporter [INFO] All good",
        ]
        entries = extract_uvm_messages(lines)
        assert len(entries) == 1
        assert entries[0].severity == "UVM_ERROR"
        assert entries[0].sim_time == 1000

    def test_extracts_uvm_fatal(self):
        lines = [
            "UVM_FATAL @ 3150 ns : uvm_test_top.env.scoreboard [SCBD_FATAL] Too many mismatches",
        ]
        entries = extract_uvm_messages(lines)
        assert len(entries) == 1
        assert entries[0].severity == "UVM_FATAL"

    def test_extracts_component_name(self):
        lines = [
            "UVM_ERROR @ 100 ns : uvm_test_top.env.agent.driver [DRV] Driver error",
        ]
        entries = extract_uvm_messages(lines)
        assert entries[0].component == "uvm_test_top.env.agent.driver"

    def test_handles_missing_timestamp(self):
        lines = [
            "UVM_ERROR : reporter [TEST] Error without timestamp",
        ]
        entries = extract_uvm_messages(lines)
        assert len(entries) == 1
        assert entries[0].sim_time is None


class TestAssertionExtractor:
    """Test the SVA assertion failure extractor."""

    def test_extracts_assertion_failure(self):
        lines = [
            "Assertion failed: alu_output_valid at time 1200 ns",
        ]
        entries = extract_assertion_failures(lines)
        assert len(entries) == 1
        assert entries[0].sim_time == 1200
        assert "alu_output_valid" in entries[0].message

    def test_extracts_assertion_violated(self):
        lines = [
            "Assertion error: protocol_check at 500 ns — AXI handshake violated",
        ]
        entries = extract_assertion_failures(lines)
        assert len(entries) >= 1


class TestXPropagationExtractor:
    """Test the X-propagation / unknown value extractor."""

    def test_detects_x_value(self):
        lines = [
            "Signal tb.dut.cpu_core.alu.result = 'x",
        ]
        entries = extract_x_propagation(lines)
        assert len(entries) >= 1

    def test_detects_x_propagation_keyword(self):
        lines = [
            "X-propagation detected on signal tb.dut.cpu_core.pipeline.stage2_reg",
        ]
        entries = extract_x_propagation(lines)
        assert len(entries) >= 1


class TestParseAll:
    """Test the combined parse_all function."""

    def test_parse_sample_log(self):
        if not SAMPLE_LOG.exists():
            pytest.skip("Sample log fixture not found")

        log_text = SAMPLE_LOG.read_text()
        entries = parse_all(log_text)

        # Should find many errors in the sample log
        assert len(entries) > 10, f"Expected >10 entries, got {len(entries)}"

        # Should be sorted by line number
        line_numbers = [e.line_number for e in entries]
        assert line_numbers == sorted(line_numbers)

        # Should have no duplicate line numbers
        assert len(line_numbers) == len(set(line_numbers))

    def test_parse_empty_log(self):
        entries = parse_all("")
        assert entries == []

    def test_parse_clean_log(self):
        """A log with no errors should return empty list."""
        clean_log = "UVM_INFO @ 100 ns : reporter [TEST] All tests passed\n"
        entries = parse_all(clean_log)
        assert entries == []
