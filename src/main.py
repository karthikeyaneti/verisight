"""
VeriSight CLI Entry Point.

Usage:
    python -m src.main \\
        --log tests/fixtures/sample_uvm.log \\
        --rtl tests/fixtures/sample_design.v \\
        --vcd tests/fixtures/sample_dump.vcd \\
        --output-dir ./output/
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Optional

import typer

from src.config import get_config
from src.graph import build_triage_graph
from src.report.generator import ReportGenerator
from src.state import TriageState

app = typer.Typer(
    name="verisight",
    help="🔬 VeriSight — Multi-Agent AI VLSI Post-Simulation Triage System",
    add_completion=False,
)


def _setup_logging(level: str) -> None:
    """Configure structured logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s │ %(name)-28s │ %(levelname)-7s │ %(message)s",
        datefmt="%H:%M:%S",
    )


@app.command()
def triage(
    log: Path = typer.Option(
        ...,
        "--log",
        "-l",
        help="Path to the UVM simulation log file.",
        exists=True,
        readable=True,
    ),
    rtl: Optional[List[Path]] = typer.Option(
        None,
        "--rtl",
        "-r",
        help="Path(s) to Verilog/SystemVerilog RTL files.",
    ),
    vcd: Optional[Path] = typer.Option(
        None,
        "--vcd",
        "-w",
        help="Path to VCD/FST/GHW waveform dump file.",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Directory for report output. Defaults to ./output/",
    ),
) -> None:
    """
    Run the full VeriSight triage pipeline.

    Parses a UVM simulation log, correlates errors with RTL source code and
    waveform data, queries a RAG knowledge base of known bugs, and produces
    a comprehensive HTML triage report with root-cause analysis.
    """
    config = get_config()
    _setup_logging(config.log_level)
    logger = logging.getLogger("verisight")

    # ── Validate Inputs ────────────────────────────────────
    logger.info("🔬 VeriSight Triage Pipeline Starting")
    logger.info(f"   Log file : {log}")
    logger.info(f"   RTL files: {rtl or 'None (RTL correlation will be skipped)'}")
    logger.info(f"   VCD file : {vcd or 'None (waveform analysis will be skipped)'}")

    out = Path(output_dir) if output_dir else config.ensure_output_dir()
    out.mkdir(parents=True, exist_ok=True)

    # ── Build Initial State ────────────────────────────────
    initial_state = TriageState(
        log_path=str(log),
        rtl_paths=[str(p) for p in rtl] if rtl else [],
        vcd_path=str(vcd) if vcd else None,
    )

    # ── Execute Pipeline ───────────────────────────────────
    t_start = time.perf_counter()
    logger.info("─" * 60)

    pipeline = build_triage_graph()
    final_state = pipeline.invoke(initial_state.model_dump())

    elapsed = time.perf_counter() - t_start
    logger.info("─" * 60)

    # ── Generate Report ────────────────────────────────────
    result = TriageState(**final_state)
    result.execution_time_seconds = elapsed

    report_gen = ReportGenerator(output_dir=out)
    html_path = report_gen.generate_html(result)
    json_path = report_gen.generate_json(result)

    # ── Summary ────────────────────────────────────────────
    n_errors = len(result.parsed_errors)
    n_rtl = len(result.rtl_correlations)
    n_wave = len(result.waveform_evidence)
    n_rag = len(result.rag_matches)

    typer.echo("")
    typer.echo("═" * 60)
    typer.echo("  🔬 VeriSight Triage Complete")
    typer.echo("═" * 60)
    typer.echo(f"  ✅ Log Parser      : {n_errors} errors extracted")
    typer.echo(f"  ✅ RTL Correlator  : {n_rtl}/{n_errors} errors mapped to RTL lines")
    typer.echo(f"  ✅ Waveform Reasoner: Signal anomalies at {n_wave} failure points")
    typer.echo(f"  ✅ RAG             : {n_rag} similar past bugs found")
    typer.echo(f"  ✅ Report generated: {html_path}")
    typer.echo(f"  ✅ JSON output     : {json_path}")
    typer.echo(f"  ⏱️  Total time     : {elapsed:.1f}s")
    typer.echo("═" * 60)

    if result.pipeline_errors:
        typer.echo("")
        typer.echo("⚠️  Pipeline warnings:")
        for err in result.pipeline_errors:
            typer.echo(f"    • {err}")


if __name__ == "__main__":
    app()
