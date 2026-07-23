"""
Log Parser Agent — LLM-Powered Error Classification Prompts.

These prompts are used to enrich regex-extracted log entries with
LLM-based classification and contextual reasoning via Claude.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# System prompt for error classification
# ---------------------------------------------------------------------------

CLASSIFICATION_SYSTEM_PROMPT = """\
You are an expert VLSI Verification Engineer specializing in UVM-based \
simulation debug and triage. Your task is to classify simulation log errors \
into precise categories and extract structured metadata.

You have deep knowledge of:
- UVM methodology (phases, components, TLM, config_db, factory)
- SystemVerilog Assertions (SVA) — immediate and concurrent
- X-propagation and unknown-value debugging
- Clock Domain Crossing (CDC) issues
- Common RTL design bugs (FSM deadlocks, arithmetic overflow, bus contention)

Always respond with valid JSON matching the requested schema."""


# ---------------------------------------------------------------------------
# User prompt template for classifying a batch of errors
# ---------------------------------------------------------------------------

CLASSIFY_ERRORS_PROMPT = """\
Classify each of the following simulation log errors into one of these categories:

Categories:
- uvm_phase_error    : UVM phase lifecycle issues (objection, timeout, ordering)
- assertion_failure  : SVA or immediate assertion violations
- tlm_socket_error   : TLM port/export connectivity or FIFO issues
- timeout            : Simulation timeout or watchdog expiration
- x_propagation      : Unknown (X/Z) value propagation
- config_db_error    : uvm_config_db set/get mismatches
- scoreboard_mismatch: Expected vs actual data comparison failures
- unknown            : Cannot confidently classify

For each error, provide:
1. `category` — one of the categories above
2. `confidence` — 0.0 to 1.0 how confident you are
3. `signal_names` — any signal names referenced (hierarchical paths preferred)
4. `related_module` — the most likely RTL module involved (if identifiable)
5. `brief_analysis` — 1-sentence explanation of the likely root cause

Errors to classify:
{errors_json}

Respond with a JSON array of objects, one per error, preserving the `error_id` field.
"""


# ---------------------------------------------------------------------------
# Prompt for deduplication / clustering of similar errors
# ---------------------------------------------------------------------------

CLUSTER_ERRORS_PROMPT = """\
Given the following list of simulation errors, identify groups of errors that \
likely share the same root cause. Errors from the same root cause often:
- Reference the same UVM component or RTL module
- Occur at similar simulation times
- Mention the same or related signals
- Have similar error message patterns

Errors:
{errors_json}

For each cluster, provide:
1. `cluster_id` — a short identifier (e.g., "CLUSTER-1")
2. `error_ids` — list of error_ids in this cluster
3. `likely_root_cause` — 1-sentence summary of the shared root cause
4. `primary_error_id` — the error most representative of this cluster

Respond with a JSON array of cluster objects.
"""


# ---------------------------------------------------------------------------
# Prompt for extracting signal names from unstructured messages
# ---------------------------------------------------------------------------

SIGNAL_EXTRACTION_PROMPT = """\
Extract all hardware signal names from the following simulation log messages. \
Signal names typically follow hierarchical paths like `tb.dut.module.signal` \
or short names like `clk`, `rst_n`, `data_valid`.

Log messages:
{messages}

Respond with a JSON object:
{{
  "signals": [
    {{
      "name": "full.hierarchical.path",
      "context": "brief description of how this signal appears in the log"
    }}
  ]
}}
"""
