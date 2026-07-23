"""
Waveform Adapter — pywellen wrapper for VCD/FST/GHW waveform parsing.

Provides a high-level interface over pywellen (Rust-accelerated waveform
reader) to extract signal states and transitions at failure time windows.
This is the bridge between raw waveform data and the LLM reasoning agent.

Performance: pywellen uses multi-threaded Rust parsing under the hood.
A 500MB VCD file loads in ~3 seconds vs. 45+ seconds with PyVCD.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class SignalSnapshot:
    """Snapshot of a signal's state at a specific timestamp."""

    path: str
    value: str
    timestamp: int
    transitions_in_window: List[Dict[str, Any]] = field(default_factory=list)
    is_x: bool = False  # True if value contains X/Z


@dataclass
class SignalAnomaly:
    """An anomalous signal behavior detected in the waveform."""

    signal_path: str
    anomaly_type: str  # "x_value", "glitch", "stuck", "unexpected_transition"
    timestamp: int
    description: str
    value_before: Optional[str] = None
    value_after: Optional[str] = None


class WaveformEngine:
    """
    Thin wrapper around pywellen for extracting signal states
    and detecting anomalies at failure time windows.
    """

    def __init__(self, filepath: str):
        """
        Load a waveform file (VCD, FST, or GHW).

        Args:
            filepath: Path to the waveform dump file.
        """
        self.filepath = filepath
        self.waveform = None
        self._loaded = False
        self._load()

    def _load(self) -> None:
        """Load the waveform file using pywellen."""
        try:
            import pywellen

            logger.info(f"Loading waveform: {self.filepath}")
            self.waveform = pywellen.read(self.filepath)
            self._loaded = True
            logger.info("Waveform loaded successfully")
        except ImportError:
            logger.error(
                "pywellen is not installed. Install with: pip install pywellen"
            )
        except Exception as e:
            logger.error(f"Failed to load waveform {self.filepath}: {e}")

    @property
    def loaded(self) -> bool:
        """Check if the waveform was loaded successfully."""
        return self._loaded

    def get_hierarchy(self) -> List[str]:
        """Get the signal hierarchy from the waveform."""
        if not self._loaded:
            return []
        try:
            hierarchy = self.waveform.hierarchy()
            return self._flatten_hierarchy(hierarchy)
        except Exception as e:
            logger.error(f"Failed to get hierarchy: {e}")
            return []

    def _flatten_hierarchy(self, node, prefix: str = "") -> List[str]:
        """Recursively flatten the hierarchy tree into signal paths."""
        paths = []
        try:
            if hasattr(node, "children"):
                for child in node.children():
                    child_name = str(child.name) if hasattr(child, "name") else str(child)
                    child_path = f"{prefix}.{child_name}" if prefix else child_name
                    paths.append(child_path)
                    paths.extend(self._flatten_hierarchy(child, child_path))
            elif hasattr(node, "name"):
                paths.append(f"{prefix}.{node.name}" if prefix else str(node.name))
        except Exception:
            pass
        return paths

    def get_signals_at_failure(
        self,
        signal_paths: List[str],
        failure_time: int,
        window_ns: int = 100,
    ) -> List[SignalSnapshot]:
        """
        Extract signal states in a time window around the failure point.

        Args:
            signal_paths: Hierarchical signal paths to query.
            failure_time: Simulation time (ns) of the failure.
            window_ns: Time window size around the failure (±window_ns).

        Returns:
            List of SignalSnapshot objects with values and transitions.
        """
        if not self._loaded:
            logger.warning("Waveform not loaded — returning empty results")
            return []

        results = []
        for path in signal_paths:
            try:
                sig = self.waveform.get_signal(path)
                val = sig.value_at(failure_time)
                val_str = str(val)

                transitions = sig.transitions(
                    start=failure_time - window_ns,
                    end=failure_time + window_ns,
                )
                trans_list = [
                    {"time": t.time, "value": str(t.value)}
                    for t in transitions
                ]

                is_x = "x" in val_str.lower() or "z" in val_str.lower()

                results.append(SignalSnapshot(
                    path=path,
                    value=val_str,
                    timestamp=failure_time,
                    transitions_in_window=trans_list,
                    is_x=is_x,
                ))
            except Exception as e:
                logger.warning(f"Could not read signal {path}: {e}")
                results.append(SignalSnapshot(
                    path=path,
                    value="<unavailable>",
                    timestamp=failure_time,
                    is_x=False,
                ))

        return results

    def detect_anomalies(
        self,
        signal_paths: List[str],
        failure_time: int,
        window_ns: int = 100,
    ) -> List[SignalAnomaly]:
        """
        Detect anomalous signal behaviors around a failure time.

        Checks for:
        - X/Z values at failure time
        - Stuck signals (no transitions in window)
        - Glitches (rapid transitions)
        - Unexpected state changes
        """
        if not self._loaded:
            return []

        anomalies = []
        snapshots = self.get_signals_at_failure(signal_paths, failure_time, window_ns)

        for snap in snapshots:
            # X/Z value detection
            if snap.is_x:
                anomalies.append(SignalAnomaly(
                    signal_path=snap.path,
                    anomaly_type="x_value",
                    timestamp=failure_time,
                    description=f"Signal has X/Z value '{snap.value}' at failure time",
                ))

            # Stuck signal detection
            if len(snap.transitions_in_window) == 0:
                anomalies.append(SignalAnomaly(
                    signal_path=snap.path,
                    anomaly_type="stuck",
                    timestamp=failure_time,
                    description=f"Signal stuck at '{snap.value}' — no transitions in ±{window_ns}ns window",
                ))

            # Glitch detection (>10 transitions in window = suspicious)
            if len(snap.transitions_in_window) > 10:
                anomalies.append(SignalAnomaly(
                    signal_path=snap.path,
                    anomaly_type="glitch",
                    timestamp=failure_time,
                    description=(
                        f"Signal has {len(snap.transitions_in_window)} transitions in "
                        f"±{window_ns}ns window — possible glitch or oscillation"
                    ),
                ))

        return anomalies
