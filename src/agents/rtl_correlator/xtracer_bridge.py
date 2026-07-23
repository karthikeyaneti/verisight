"""
x-tracer Bridge — Subprocess wrapper for X-value root cause tracing.

x-tracer (github.com/kuchlous/x-tracer) is a standalone Verilog netlist tool
that traces X (unknown) values backward through gate-level netlists to their
origin. This bridge wraps its CLI as a subprocess.

NOTE: This is a post-MVP enhancement. For the 11-day sprint, RTL correlation
primarily uses pyverilog for AST-based line mapping. x-tracer is integrated
as an optional enhancement when a gate-level netlist is available.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class XTracerBridge:
    """
    Subprocess wrapper for x-tracer X-value root cause analysis.

    Runs x-tracer as an external process and parses its text output
    into a structured JSON format consumable by the RTL Correlator Agent.
    """

    def __init__(self, xtracer_path: str = "./x-tracer"):
        """
        Args:
            xtracer_path: Path to the cloned x-tracer repository.
        """
        self.xtracer_path = xtracer_path
        self._available: Optional[bool] = None

    @property
    def available(self) -> bool:
        """Check if x-tracer is installed and accessible."""
        if self._available is None:
            script_path = os.path.join(self.xtracer_path, "x_tracer.py")
            self._available = os.path.exists(script_path)
            if not self._available:
                logger.info(
                    f"x-tracer not found at {script_path}. "
                    "X-value tracing will be skipped (post-MVP feature)."
                )
        return self._available

    def trace_x_origin(
        self,
        netlist_path: str,
        signal_name: str,
        lib_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run x-tracer to find the source of an X value.

        Args:
            netlist_path: Path to the gate-level Verilog netlist.
            signal_name: Hierarchical signal name to trace.
            lib_path: Optional path to the cell library.

        Returns:
            Structured trace result with source signal, trace path, and gate count.
        """
        if not self.available:
            return {
                "error": "x-tracer not available",
                "x_source_signal": None,
                "trace_path": [],
                "gate_count": 0,
            }

        cmd = [
            "python",
            os.path.join(self.xtracer_path, "x_tracer.py"),
            "--netlist", netlist_path,
            "--signal", signal_name,
        ]
        if lib_path:
            cmd.extend(["--lib", lib_path])

        logger.info(f"Running x-tracer: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
                cwd=self.xtracer_path,
            )
            return self._parse_output(result.stdout, result.stderr)
        except subprocess.TimeoutExpired:
            logger.error("x-tracer timed out after 30s")
            return {
                "error": "x-tracer timed out",
                "x_source_signal": None,
                "trace_path": [],
                "gate_count": 0,
            }
        except Exception as e:
            logger.error(f"x-tracer execution failed: {e}")
            return {
                "error": str(e),
                "x_source_signal": None,
                "trace_path": [],
                "gate_count": 0,
            }

    def _parse_output(self, stdout: str, stderr: str) -> Dict[str, Any]:
        """Parse x-tracer text output into structured JSON."""
        return {
            "x_source_signal": self._extract_source(stdout),
            "trace_path": self._extract_path(stdout),
            "gate_count": self._extract_depth(stdout),
            "raw_output": stdout,
            "errors": stderr if stderr else None,
        }

    def _extract_source(self, output: str) -> Optional[str]:
        """Extract the root source signal from x-tracer output."""
        # Look for patterns like "Root source: <signal_name>"
        patterns = [
            r"(?:root|source|origin)\s*:\s*(\S+)",
            r"X\s+originates?\s+(?:from|at)\s+(\S+)",
            r"traced\s+to\s+(\S+)",
        ]
        for pattern in patterns:
            m = re.search(pattern, output, re.IGNORECASE)
            if m:
                return m.group(1)
        return None

    def _extract_path(self, output: str) -> List[str]:
        """Extract the trace path (signal chain) from output."""
        # Look for arrow-separated signal paths: sig1 -> sig2 -> sig3
        path_match = re.search(r"([\w.]+(?:\s*->\s*[\w.]+)+)", output)
        if path_match:
            return [s.strip() for s in path_match.group(1).split("->")]

        # Look for numbered steps: 1. sig1, 2. sig2, etc.
        steps = re.findall(r"\d+\.\s*([\w.]+)", output)
        if steps:
            return steps

        return []

    def _extract_depth(self, output: str) -> int:
        """Extract the gate depth / count from output."""
        m = re.search(r"(?:depth|gates?|levels?)\s*:\s*(\d+)", output, re.IGNORECASE)
        return int(m.group(1)) if m else 0
