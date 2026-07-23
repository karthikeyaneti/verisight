"""
Tests for the RTL Correlator Agent.

Validates:
- pyverilog / regex AST parsing of Verilog files
- Signal name → RTL source location mapping
- UVM component → module mapping
- x-tracer bridge availability check
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agents.rtl_correlator.ast_mapper import ASTMapper, ModuleInfo
from src.agents.rtl_correlator.xtracer_bridge import XTracerBridge

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SAMPLE_RTL = FIXTURES_DIR / "sample_design.v"


class TestASTMapper:
    """Test the pyverilog / regex AST mapper."""

    @pytest.fixture
    def mapper(self):
        if not SAMPLE_RTL.exists():
            pytest.skip("Sample RTL fixture not found")
        m = ASTMapper([str(SAMPLE_RTL)])
        m.parse()
        return m

    def test_finds_modules(self, mapper):
        """Should discover all modules in the sample design."""
        module_names = set(mapper.modules.keys())
        expected = {"alu", "pipeline_reg", "decode", "regfile", "hazard_unit", "cpu_core"}
        assert expected.issubset(module_names), (
            f"Missing modules: {expected - module_names}"
        )

    def test_module_has_file_path(self, mapper):
        mod = mapper.find_module("alu")
        assert mod is not None
        assert mod.file_path == str(SAMPLE_RTL)

    def test_module_has_line_numbers(self, mapper):
        mod = mapper.find_module("alu")
        assert mod is not None
        assert mod.start_line > 0

    def test_finds_signals(self, mapper):
        """Should find signals indexed from the RTL."""
        assert len(mapper.signal_index) > 0

    def test_find_signal_result(self, mapper):
        """Should find the 'result' signal in the ALU module."""
        locations = mapper.find_signal("result")
        assert len(locations) > 0
        assert any(loc.module_name == "alu" for loc in locations)

    def test_find_signal_hierarchical(self, mapper):
        """Should resolve leaf name from hierarchical path."""
        locations = mapper.find_signal("tb.dut.alu.result")
        assert len(locations) > 0

    def test_find_module_for_component(self, mapper):
        """Should map UVM component path to module."""
        mod = mapper.find_module_for_component("env.agent.decode")
        assert mod is not None
        assert mod.name == "decode"

    def test_nonexistent_module(self, mapper):
        mod = mapper.find_module("nonexistent_module")
        assert mod is None

    def test_nonexistent_signal(self, mapper):
        locations = mapper.find_signal("this_signal_does_not_exist")
        assert locations == []


class TestXTracerBridge:
    """Test the x-tracer subprocess bridge."""

    def test_not_available_by_default(self):
        """x-tracer should not be available in test environment."""
        bridge = XTracerBridge(xtracer_path="/nonexistent/path")
        assert bridge.available is False

    def test_trace_returns_empty_when_unavailable(self):
        bridge = XTracerBridge(xtracer_path="/nonexistent/path")
        result = bridge.trace_x_origin(
            netlist_path="test.v",
            signal_name="test_signal",
        )
        assert result["x_source_signal"] is None
        assert result["trace_path"] == []
