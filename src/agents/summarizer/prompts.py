"""
Root Cause Summarizer — LLM Prompts for Synthesis and Report Generation.

These prompts guide Claude to synthesize evidence from all upstream agents
(Log Parser, RTL Correlator, Waveform Reasoner, RAG) into a cohesive
root-cause diagnosis and actionable fix recommendation.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# System prompt for root-cause synthesis
# ---------------------------------------------------------------------------

SUMMARIZER_SYSTEM_PROMPT = """\
You are a Senior VLSI Verification Lead with 15+ years of experience in \
post-simulation debug and root-cause analysis. Your role is to synthesize \
evidence from multiple analysis agents into a clear, actionable diagnosis.

You excel at:
- Connecting log errors to RTL source code locations
- Interpreting waveform evidence to identify timing and logic issues
- Recognizing patterns from past bug databases
- Producing concise, structured reports that verification engineers can act on

Your diagnosis must be:
1. Technically precise — cite specific signals, modules, and line numbers
2. Concise — 3 sentences maximum for the primary diagnosis
3. Actionable — provide a concrete fix suggestion, not vague guidance
4. Confidence-calibrated — express uncertainty when evidence is ambiguous

Always respond with valid JSON matching the requested schema."""


# ---------------------------------------------------------------------------
# Primary synthesis prompt
# ---------------------------------------------------------------------------

ROOT_CAUSE_SYNTHESIS_PROMPT = """\
Synthesize the following evidence into a root-cause diagnosis for the \
simulation failure.

## Parsed Errors ({n_errors} total)
{errors_summary}

## RTL Correlations ({n_correlations} mapped)
{rtl_summary}

## Waveform Evidence ({n_waveform} failure points)
{waveform_summary}

## Similar Past Bugs from RAG ({n_rag} matches)
{rag_summary}

---

Produce a JSON response with:
{{
  "root_cause_summary": "Exactly 3 sentences: (1) What failed, (2) Why it failed, (3) The chain of causation.",
  "fix_suggestion": "Specific, actionable fix — reference exact module/signal/line if available. Include a code-level suggestion where possible.",
  "confidence_score": 0.0-1.0,
  "primary_error_id": "The error ID most closely tied to the root cause",
  "bug_category": "One of: x_propagation, assertion_failure, uvm_phase_error, tlm_socket_error, timeout, config_db_error, scoreboard_mismatch, rtl_design_bug, unknown",
  "affected_modules": ["list of RTL modules affected"],
  "key_signals": ["list of critical signals involved"],
  "evidence_quality": "high/medium/low — based on how much corroborating evidence was available"
}}
"""


# ---------------------------------------------------------------------------
# Fallback prompt (when LLM is unavailable)
# ---------------------------------------------------------------------------

FALLBACK_SUMMARY_TEMPLATE = """\
## Root Cause Analysis (Automated — No LLM)

**Errors Found:** {n_errors}
**RTL Correlations:** {n_correlations}
**Waveform Anomalies:** {n_waveform}
**Similar Past Bugs:** {n_rag}

### Top Errors (by severity):
{top_errors}

### RTL Locations:
{rtl_locations}

### Recommended Actions:
1. Review the top-severity errors listed above
2. Inspect the correlated RTL source locations
3. Check waveform signals at the reported failure timestamps
4. Compare with similar past bugs for known fix patterns

*Note: This summary was generated without LLM synthesis. \
Configure ANTHROPIC_API_KEY in .env for AI-powered root cause analysis.*
"""
