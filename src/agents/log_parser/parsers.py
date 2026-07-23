"""
Log Parser Agent — Regex extractors for UVM simulation logs.

Provides specialized regex-based parsers for extracting structured
error information from UVM/SystemVerilog simulation output. Five
core extractors cover the most common error categories:

1. UVM_ERROR / UVM_FATAL messages
2. SVA assertion failures
3. TLM socket / connectivity errors
4. Simulation timeout reports
5. X-propagation / unknown-value warnings
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class RawLogEntry:
    """A single parsed entry from the simulation log."""

    line_number: int
    severity: str
    message: str
    component: Optional[str] = None
    sim_time: Optional[int] = None
    signal_names: List[str] = None
    raw_text: str = ""

    def __post_init__(self):
        if self.signal_names is None:
            self.signal_names = []


# ---------------------------------------------------------------------------
# Regex Patterns
# ---------------------------------------------------------------------------

# UVM message format:  UVM_ERROR @ 12345 ns : component [ID] message
_UVM_MSG_PATTERN = re.compile(
    r"(?P<severity>UVM_(?:FATAL|ERROR|WARNING|INFO))\s+"
    r"(?:@\s*(?P<sim_time>\d+)\s*(?:ns|ps|us|fs)?\s*:\s*)?"
    r"(?:(?P<component>[\w.]+)\s+)?"
    r"(?:\[(?P<msg_id>\w+)\]\s*)?"
    r"(?P<message>.*)",
    re.IGNORECASE,
)

# SVA assertion: "Assertion failed: <name> at time <time>"
_ASSERTION_PATTERN = re.compile(
    r"(?:Assertion|assert(?:ion)?)\s+(?:failed|error|violated)"
    r"(?:\s*:\s*(?P<assertion_name>[\w.]+))?"
    r"(?:.*?(?:at|@)\s*(?:time\s*)?(?P<sim_time>\d+)\s*(?:ns|ps)?)?"
    r"(?:\s*(?P<message>.*))?",
    re.IGNORECASE,
)

# TLM connectivity: "port not connected", "TLM FIFO", etc.
_TLM_PATTERN = re.compile(
    r"(?:TLM|tlm|port|export|socket)"
    r".*?(?:not\s+connected|connection\s+error|binding\s+error|"
    r"FIFO\s+(?:overflow|underflow|full|empty))"
    r"(?:\s*(?P<message>.*))?",
    re.IGNORECASE,
)

# Timeout: "Timeout reached", "phase timeout"
_TIMEOUT_PATTERN = re.compile(
    r"(?:timeout|timed?\s*out)"
    r"(?:.*?(?:at|@)\s*(?P<sim_time>\d+)\s*(?:ns|ps)?)?"
    r"(?:\s*(?P<message>.*))?",
    re.IGNORECASE,
)

# X-propagation: signal names with X/x values
_X_PROP_PATTERN = re.compile(
    r"(?:(?P<signal>[\w.]+)\s*(?:=|:=|<=)\s*['\"]?[xXzZ]+['\"]?)"
    r"|(?:unknown|x[\s-]*(?:prop|value|state))"
    r"|(?:(?:signal|wire|reg)\s+(?P<signal2>[\w.]+)\s+.*\b[xXzZ]\b)",
    re.IGNORECASE,
)

# General signal name extractor (used as secondary pass)
_SIGNAL_NAME_PATTERN = re.compile(
    r"\b(?:(?:tb|dut|top|uut)\.[\w.]+)\b"
)


# ---------------------------------------------------------------------------
# Extractor Functions
# ---------------------------------------------------------------------------

def extract_uvm_messages(log_lines: List[str]) -> List[RawLogEntry]:
    """Extract UVM_ERROR / UVM_FATAL / UVM_WARNING messages."""
    entries = []
    for i, line in enumerate(log_lines):
        m = _UVM_MSG_PATTERN.search(line)
        if m and m.group("severity").upper() in ("UVM_FATAL", "UVM_ERROR", "UVM_WARNING"):
            sim_time = int(m.group("sim_time")) if m.group("sim_time") else None
            signals = _SIGNAL_NAME_PATTERN.findall(line)
            entries.append(RawLogEntry(
                line_number=i + 1,
                severity=m.group("severity").upper(),
                message=m.group("message").strip() if m.group("message") else "",
                component=m.group("component"),
                sim_time=sim_time,
                signal_names=signals,
                raw_text=line.strip(),
            ))
    return entries


def extract_assertion_failures(log_lines: List[str]) -> List[RawLogEntry]:
    """Extract SVA / assertion failure messages."""
    entries = []
    for i, line in enumerate(log_lines):
        m = _ASSERTION_PATTERN.search(line)
        if m:
            sim_time = int(m.group("sim_time")) if m.group("sim_time") else None
            signals = _SIGNAL_NAME_PATTERN.findall(line)
            name = m.group("assertion_name") or ""
            msg = m.group("message") or ""
            entries.append(RawLogEntry(
                line_number=i + 1,
                severity="UVM_ERROR",
                message=f"Assertion {name}: {msg}".strip(": "),
                sim_time=sim_time,
                signal_names=signals,
                raw_text=line.strip(),
            ))
    return entries


def extract_tlm_errors(log_lines: List[str]) -> List[RawLogEntry]:
    """Extract TLM connectivity / FIFO errors."""
    entries = []
    for i, line in enumerate(log_lines):
        m = _TLM_PATTERN.search(line)
        if m:
            entries.append(RawLogEntry(
                line_number=i + 1,
                severity="UVM_ERROR",
                message=m.group("message") or line.strip(),
                signal_names=_SIGNAL_NAME_PATTERN.findall(line),
                raw_text=line.strip(),
            ))
    return entries


def extract_timeouts(log_lines: List[str]) -> List[RawLogEntry]:
    """Extract simulation timeout messages."""
    entries = []
    for i, line in enumerate(log_lines):
        m = _TIMEOUT_PATTERN.search(line)
        if m:
            sim_time = int(m.group("sim_time")) if m.group("sim_time") else None
            entries.append(RawLogEntry(
                line_number=i + 1,
                severity="UVM_FATAL",
                message=m.group("message") or "Simulation timeout",
                sim_time=sim_time,
                signal_names=_SIGNAL_NAME_PATTERN.findall(line),
                raw_text=line.strip(),
            ))
    return entries


def extract_x_propagation(log_lines: List[str]) -> List[RawLogEntry]:
    """Extract X-propagation / unknown value errors."""
    entries = []
    for i, line in enumerate(log_lines):
        m = _X_PROP_PATTERN.search(line)
        if m:
            signal = m.group("signal") or m.group("signal2") or ""
            all_signals = _SIGNAL_NAME_PATTERN.findall(line)
            if signal and signal not in all_signals:
                all_signals.insert(0, signal)
            entries.append(RawLogEntry(
                line_number=i + 1,
                severity="UVM_ERROR",
                message=f"X-propagation detected: {line.strip()[:120]}",
                signal_names=all_signals,
                raw_text=line.strip(),
            ))
    return entries


def parse_all(log_text: str) -> List[RawLogEntry]:
    """
    Run all five extractors on the log text and return a
    deduplicated, line-number-sorted list of entries.
    """
    lines = log_text.splitlines()
    all_entries: List[RawLogEntry] = []

    all_entries.extend(extract_uvm_messages(lines))
    all_entries.extend(extract_assertion_failures(lines))
    all_entries.extend(extract_tlm_errors(lines))
    all_entries.extend(extract_timeouts(lines))
    all_entries.extend(extract_x_propagation(lines))

    # Deduplicate by line number (keep first occurrence)
    seen_lines = set()
    unique_entries = []
    for entry in sorted(all_entries, key=lambda e: e.line_number):
        if entry.line_number not in seen_lines:
            seen_lines.add(entry.line_number)
            unique_entries.append(entry)

    return unique_entries
