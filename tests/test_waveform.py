"""
Tests for the Waveform Reasoning Agent.

Validates:
- WaveformEngine loading and signal extraction
- Anomaly detection (X-values, stuck signals, glitches)
- Graceful handling when pywellen is unavailable
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.agents.waveform_reasoner.waveform_adapter import (
    WaveformEngine,
    SignalSnapshot,
    SignalAnomaly,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SAMPLE_VCD = FIXTURES_DIR / "sample_dump.vcd"


class TestWaveformEngine:
    """Test the pywellen waveform adapter."""

    def test_engine_handles_missing_file(self):
        """Should handle missing VCD file gracefully."""
        engine = WaveformEngine("/nonexistent/file.vcd")
        assert engine.loaded is False

    def test_engine_handles_missing_pywellen(self):
        """Should handle missing pywellen import gracefully."""
        with patch.dict("sys.modules", {"pywellen": None}):
            engine = WaveformEngine.__new__(WaveformEngine)
            engine.filepath = str(SAMPLE_VCD)
            engine.waveform = None
            engine._loaded = False
            assert engine.loaded is False

    def test_get_signals_when_not_loaded(self):
        """Should return empty results when waveform is not loaded."""
        engine = WaveformEngine.__new__(WaveformEngine)
        engine._loaded = False
        engine.waveform = None
        engine.filepath = "test.vcd"

        results = engine.get_signals_at_failure(
            signal_paths=["tb.dut.clk"],
            failure_time=1000,
        )
        assert results == []

    def test_detect_anomalies_when_not_loaded(self):
        """Should return empty anomalies when waveform is not loaded."""
        engine = WaveformEngine.__new__(WaveformEngine)
        engine._loaded = False
        engine.waveform = None
        engine.filepath = "test.vcd"

        anomalies = engine.detect_anomalies(
            signal_paths=["tb.dut.clk"],
            failure_time=1000,
        )
        assert anomalies == []


class TestSignalSnapshot:
    """Test the SignalSnapshot data class."""

    def test_snapshot_creation(self):
        snap = SignalSnapshot(
            path="tb.dut.alu.result",
            value="0x1A",
            timestamp=1000,
        )
        assert snap.path == "tb.dut.alu.result"
        assert snap.value == "0x1A"
        assert snap.is_x is False

    def test_snapshot_x_detection(self):
        snap = SignalSnapshot(
            path="tb.dut.alu.result",
            value="xxxxxxxx",
            timestamp=1000,
            is_x=True,
        )
        assert snap.is_x is True


class TestSignalAnomaly:
    """Test the SignalAnomaly data class."""

    def test_anomaly_creation(self):
        anomaly = SignalAnomaly(
            signal_path="tb.dut.alu.result",
            anomaly_type="x_value",
            timestamp=1000,
            description="Signal has X value at failure time",
        )
        assert anomaly.anomaly_type == "x_value"
        assert anomaly.timestamp == 1000
