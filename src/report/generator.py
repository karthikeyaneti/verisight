"""
Report Generator — HTML and JSON triage report builder.

Produces:
1. A polished HTML infographic report using Jinja2 templating
2. A machine-readable JSON report validated against Pydantic schemas
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from jinja2 import Environment, FileSystemLoader

from src.state import TriageState

logger = logging.getLogger(__name__)

_TEMPLATES_DIR = Path(__file__).parent / "templates"


class ReportGenerator:
    """
    Generates HTML infographic and JSON reports from TriageState.
    """

    def __init__(self, output_dir: Path | str = "./output"):
        """
        Args:
            output_dir: Directory to write report files.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._jinja_env = Environment(
            loader=FileSystemLoader(str(_TEMPLATES_DIR)),
            autoescape=True,
        )

    def generate_html(
        self,
        state: TriageState,
        filename: str = "triage_report.html",
    ) -> Path:
        """
        Generate an HTML infographic triage report.

        Args:
            state: The final TriageState with all agent outputs.
            filename: Output filename.

        Returns:
            Path to the generated HTML file.
        """
        template = self._jinja_env.get_template("infographic.html.j2")

        # Prepare template context
        context = self._build_context(state)

        html_content = template.render(**context)

        output_path = self.output_dir / filename
        output_path.write_text(html_content, encoding="utf-8")
        logger.info(f"HTML report generated: {output_path}")

        return output_path

    def generate_json(
        self,
        state: TriageState,
        filename: str = "triage_report.json",
    ) -> Path:
        """
        Generate a JSON triage report.

        Args:
            state: The final TriageState with all agent outputs.
            filename: Output filename.

        Returns:
            Path to the generated JSON file.
        """
        report = {
            "verisight_version": "0.1.0",
            "generated_at": datetime.now().isoformat(),
            "execution_time_seconds": state.execution_time_seconds,
            "inputs": {
                "log_path": state.log_path,
                "rtl_paths": state.rtl_paths,
                "vcd_path": state.vcd_path,
            },
            "diagnosis": {
                "root_cause_summary": state.root_cause_summary,
                "fix_suggestion": state.fix_suggestion,
                "confidence_score": state.confidence_score,
            },
            "errors": [
                e if isinstance(e, dict) else e.model_dump()
                for e in state.parsed_errors
            ],
            "rtl_correlations": [
                c if isinstance(c, dict) else c.model_dump()
                for c in state.rtl_correlations
            ],
            "waveform_evidence": [
                w if isinstance(w, dict) else w.model_dump()
                for w in state.waveform_evidence
            ],
            "rag_matches": [
                r if isinstance(r, dict) else r.model_dump()
                for r in state.rag_matches
            ],
            "pipeline_errors": state.pipeline_errors,
        }

        output_path = self.output_dir / filename
        output_path.write_text(
            json.dumps(report, indent=2, default=str),
            encoding="utf-8",
        )
        logger.info(f"JSON report generated: {output_path}")

        return output_path

    def _build_context(self, state: TriageState) -> Dict[str, Any]:
        """Build the template context from TriageState."""
        # Severity breakdown
        severity_counts = {}
        category_counts = {}
        for e in state.parsed_errors:
            sev = e["severity"] if isinstance(e, dict) else e.severity
            cat = e["category"] if isinstance(e, dict) else e.category
            severity_counts[sev] = severity_counts.get(sev, 0) + 1
            category_counts[str(cat)] = category_counts.get(str(cat), 0) + 1

        # Error timeline (sorted by sim time)
        timeline = []
        for e in state.parsed_errors:
            if isinstance(e, dict):
                sim_time = e.get("timestamp_sim")
                if sim_time is not None:
                    timeline.append({
                        "time": sim_time,
                        "error_id": e.get("error_id"),
                        "severity": e.get("severity"),
                        "category": e.get("category", "General"),
                        "message": e.get("message", "")[:120],
                    })
            elif e.timestamp_sim is not None:
                timeline.append({
                    "time": e.timestamp_sim,
                    "error_id": e.error_id,
                    "severity": e.severity,
                    "category": e.category.value if hasattr(e.category, "value") else str(e.category),
                    "message": e.message[:120],
                })
        timeline.sort(key=lambda t: t["time"])

        # Timeline Ticks Calculation for clean non-overlapping axis ruler
        timeline_ticks = []
        if timeline:
            min_t = timeline[0]["time"]
            max_t = timeline[-1]["time"]
            if min_t == max_t:
                timeline_ticks = [min_t]
            else:
                step = max(1, (max_t - min_t) // 5)
                timeline_ticks = list(range(min_t, max_t + 1, step))
                if timeline_ticks[-1] < max_t:
                    timeline_ticks.append(max_t)

        raw_summary = state.root_cause_summary or "No analysis available"
        raw_fix = state.fix_suggestion or "No suggestion available"

        return {
            "title": f"VeriSight Triage Report",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "execution_time": f"{state.execution_time_seconds:.1f}s"
            if state.execution_time_seconds
            else "N/A",
            "log_path": state.log_path,
            "rtl_paths": state.rtl_paths,
            "vcd_path": state.vcd_path or "Not provided",
            "root_cause_summary": raw_summary,
            "formatted_root_cause": _format_text_to_html(raw_summary),
            "fix_suggestion": raw_fix,
            "formatted_fix": _format_text_to_html(raw_fix),
            "confidence_score": state.confidence_score,
            "confidence_pct": f"{(state.confidence_score or 0) * 100:.0f}",
            "errors": state.parsed_errors,
            "n_errors": len(state.parsed_errors),
            "severity_counts": severity_counts,
            "category_counts": category_counts,
            "rtl_correlations": state.rtl_correlations,
            "n_correlations": len(state.rtl_correlations),
            "waveform_evidence": state.waveform_evidence,
            "n_waveform": len(state.waveform_evidence),
            "rag_matches": state.rag_matches,
            "n_rag": len(state.rag_matches),
            "timeline": timeline,
            "timeline_ticks": timeline_ticks,
            "pipeline_errors": state.pipeline_errors,
        }


def _format_text_to_html(text: str) -> str:
    """Format plain text or markdown-style analysis into structured, highly readable HTML."""
    if not text:
        return ""

    import re

    # Escape raw html safety
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    # Re-enable allowed markup & inline code `code` -> <code>code</code>
    text = re.sub(r'`([^`]+)`', r'<code class="inline-code">\1</code>', text)

    # Highlight severity keywords
    text = re.sub(r'\b(UVM_FATAL|FATAL)\b', r'<span class="badge-fatal">\1</span>', text)
    text = re.sub(r'\b(UVM_ERROR|ERROR)\b', r'<span class="badge-error">\1</span>', text)
    text = re.sub(r'\b(UVM_WARNING|WARNING)\b', r'<span class="badge-warning">\1</span>', text)

    # Highlight file:line references like alu_pipeline.v:47
    text = re.sub(
        r'\b([a-zA-Z0-9_\-]+\.(?:v|sv|vh|cpp|h)):(\d+)\b',
        r'<span class="file-ref">📄 \1:\2</span>',
        text,
    )

    lines = text.strip().split("\n")
    formatted_blocks = []
    in_list = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if in_list:
                formatted_blocks.append("</ul>")
                in_list = False
            continue

        # Check if line is a bullet point or numbered item
        bullet_match = re.match(r'^(?:[\-\*\•]|\d+[\.\)])\s+(.*)', stripped)
        if bullet_match:
            item_text = bullet_match.group(1)
            # Bold key terms before colon (e.g. "Primary Cause: ...")
            item_text = re.sub(r'^([^:]+):', r'<strong>\1:</strong>', item_text)
            if not in_list:
                formatted_blocks.append('<ul class="analysis-list">')
                in_list = True
            formatted_blocks.append(f"<li>{item_text}</li>")
        else:
            if in_list:
                formatted_blocks.append("</ul>")
                in_list = False
            # Header-like line ending with colon or starting with hashtag
            if stripped.endswith(":") or stripped.startswith("#"):
                clean_hdr = stripped.lstrip("#").strip().rstrip(":")
                formatted_blocks.append(
                    f'<h4 class="analysis-subtitle">▸ {clean_hdr}</h4>'
                )
            else:
                formatted_blocks.append(
                    f'<p class="analysis-paragraph">{stripped}</p>'
                )

    if in_list:
        formatted_blocks.append("</ul>")

    return "".join(formatted_blocks)

