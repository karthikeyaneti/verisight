"""
RTL Correlator Agent Node — LangGraph node implementation.

This agent:
1. Parses Verilog/SystemVerilog RTL files using pyverilog AST
2. Maps parsed errors (from Log Parser) to RTL source locations
3. Optionally runs x-tracer for X-value root cause analysis (post-MVP)
4. Writes RTLCorrelation objects into the TriageState
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from src.agents.rtl_correlator.ast_mapper import ASTMapper
from src.agents.rtl_correlator.xtracer_bridge import XTracerBridge
from src.config import get_config
from src.state import ErrorCategory, ParsedError, RTLCorrelation

logger = logging.getLogger(__name__)


def _correlate_error_to_rtl(
    error: ParsedError,
    mapper: ASTMapper,
) -> List[RTLCorrelation]:
    """
    Attempt to map a single parsed error to RTL source locations.

    Strategy:
    1. Try matching signal names from the error to the AST index
    2. Try matching UVM component path to a module name
    3. Try matching error message keywords to module/signal names
    """
    correlations = []

    # Strategy 1: Signal name matching
    for signal_name in error.signal_names:
        locations = mapper.find_signal(signal_name)
        for loc in locations:
            correlations.append(RTLCorrelation(
                error_id=error.error_id,
                module_name=loc.module_name,
                file_path=loc.file_path,
                line_number=loc.line_number,
                code_snippet=loc.code_snippet,
                confidence=0.8 if loc.context == "assignment" else 0.6,
            ))

    # Strategy 2: UVM component → module mapping
    if error.uvm_component and not correlations:
        mod_info = mapper.find_module_for_component(error.uvm_component)
        if mod_info:
            correlations.append(RTLCorrelation(
                error_id=error.error_id,
                module_name=mod_info.name,
                file_path=mod_info.file_path,
                line_number=mod_info.start_line,
                code_snippet=mapper._get_snippet(mod_info.file_path, mod_info.start_line),
                confidence=0.5,
            ))

    # Strategy 3: Keyword matching in error message
    if not correlations:
        msg_words = set(error.message.lower().split())
        for mod_name, mod_info in mapper.modules.items():
            if mod_name.lower() in msg_words:
                correlations.append(RTLCorrelation(
                    error_id=error.error_id,
                    module_name=mod_info.name,
                    file_path=mod_info.file_path,
                    line_number=mod_info.start_line,
                    code_snippet=mapper._get_snippet(mod_info.file_path, mod_info.start_line),
                    confidence=0.4,
                ))

    return correlations


def _to_dict(state) -> Dict[str, Any]:
    """Normalize state to a dict — handles both dict and Pydantic model."""
    if isinstance(state, dict):
        return state
    return state.model_dump()


def rtl_correlator_node(state) -> Dict[str, Any]:
    """
    LangGraph node: Correlate parsed errors with RTL source locations.

    Reads:  state["rtl_paths"], state["parsed_errors"]
    Writes: state["rtl_correlations"]
    """
    state = _to_dict(state)
    rtl_paths = state.get("rtl_paths", [])
    raw_errors = state.get("parsed_errors", [])

    if not rtl_paths:
        logger.warning("🔗 RTL Correlator: no RTL files provided, skipping")
        return {"rtl_correlations": []}

    logger.info(f"🔗 RTL Correlator Agent: analyzing {len(rtl_paths)} RTL files")

    # ── Step 1: Parse RTL with pyverilog AST ──────────────
    mapper = ASTMapper(rtl_paths)
    mapper.parse()

    # ── Step 2: Convert raw error dicts to ParsedError objects ─
    errors = []
    for e in raw_errors:
        if isinstance(e, dict):
            errors.append(ParsedError(**e))
        else:
            errors.append(e)

    # ── Step 3: Correlate each error to RTL ───────────────
    all_correlations: List[RTLCorrelation] = []
    for error in errors:
        corrs = _correlate_error_to_rtl(error, mapper)
        all_correlations.extend(corrs)

    # ── Step 4: Optional x-tracer for X-propagation errors ─
    config = get_config()
    if config.xtracer.enabled:
        xtracer = XTracerBridge(config.xtracer.path)
        if xtracer.available:
            x_errors = [e for e in errors if e.category == ErrorCategory.X_PROPAGATION]
            for error in x_errors:
                for signal in error.signal_names[:3]:  # Limit to 3 signals
                    # x-tracer needs gate-level netlist (not RTL)
                    # This is a placeholder for post-MVP integration
                    logger.info(f"   x-tracer trace for {signal} (post-MVP)")

    logger.info(
        f"   ✅ Mapped {len(all_correlations)} correlations "
        f"for {len(errors)} errors"
    )

    return {
        "rtl_correlations": [c.model_dump() for c in all_correlations],
    }
