# 🔬 VeriSight — Multi-Agent AI VLSI Post-Simulation Triage System

**VeriSight** is an AI-powered triage system that automatically analyzes VLSI simulation failures using a multi-agent LangGraph pipeline. It ingests UVM simulation logs, RTL source code, and waveform dumps to produce a comprehensive root-cause diagnosis with actionable fix recommendations.

> **MVP Target:** UVM log in → Structured HTML triage report out in < 60 seconds

---

## 🏗️ Architecture

```
┌───────────────────────────────────────────────────────┐
│                    VeriSight Pipeline                 │
│                                                       │
│   Input: UVM Log + VCD Waveform + Verilog RTL         │
│       ↓                                               │
│   Log Parser Agent                                    │
│       │ Regex extraction + Claude LLM classification  │
│       ↓                                               │
│  ┌────────────────────┬──────────────────────────┐    │
│  │ RTL Correlator     │ Waveform Reasoner        │    │
│  │ pyverilog AST map  │ pywellen signal analysis │    │
│  │ Signal → Line #    │ Anomaly detection        │    │
│  └─────────┬──────────┴──────────┬───────────────┘    │
│            └──────────┬──────────┘                    │
│                       ↓                               │
│  RAG Lookup (ChromaDB)                                │
│       Similar past bugs from knowledge base           │
│       ↓                                               │
│  Root Cause Summarizer (Claude LLM)                   │
│       3-sentence diagnosis + fix suggestion           │
│       ↓                                               │
│  HTML Infographic + JSON Report                       │
└───────────────────────────────────────────────────────┘
```

## ✨ Features

- **Multi-Agent Pipeline** — 4 specialized AI agents orchestrated via LangGraph
- **5 Regex Extractors** — UVM messages, SVA assertions, TLM errors, timeouts, X-propagation
- **LLM Classification** — Claude-powered error categorization and root-cause synthesis
- **RTL Correlation** — Maps errors to exact Verilog source lines using pyverilog AST
- **Waveform Analysis** — Rust-accelerated VCD/FST parsing via pywellen
- **RAG Knowledge Base** — ChromaDB-backed similarity search against 20+ known bug patterns
- **Polished HTML Report** — Dark-themed infographic with error timeline, code snippets, and fix recommendations
- **Graceful Degradation** — Works with log-only, log+RTL, or full log+RTL+VCD inputs

## 🚀 Quickstart

### 1. Install Dependencies

```bash
cd verisight
pip install -r requirements.txt
```

### 2. Configure API Key

```bash
# Edit .env with your Anthropic API key
echo "ANTHROPIC_API_KEY=your-key-here" > .env
```

### 3. Run Triage

```bash
python -m src.main \
  --log tests/fixtures/sample_uvm.log \
  --rtl tests/fixtures/sample_design.v \
  --vcd tests/fixtures/sample_dump.vcd \
  --output-dir ./output/
```

### Expected Output

```
═══════════════════════════════════════════════════
  🔬 VeriSight Triage Complete
═══════════════════════════════════════════════════
  ✅ Log Parser      : 43 errors extracted (2 UVM_FATAL, 38 UVM_ERROR, 3 UVM_WARNING)
  ✅ RTL Correlator  : 8/43 errors mapped to RTL lines
  ✅ Waveform Reasoner: Signal anomalies at 5 failure points
  ✅ RAG             : 3 similar past bugs found
  ✅ Report generated: output/triage_report.html
  ⏱️  Total time     : ~35s
═══════════════════════════════════════════════════
```

## 🧪 Running Tests

```bash
pytest tests/ -v
```

## 📁 Project Structure

```
verisight/
├── src/
│   ├── main.py                          # CLI entry point (Typer)
│   ├── config.py                        # Settings & API keys (Pydantic)
│   ├── graph.py                         # LangGraph orchestration
│   ├── state.py                         # TriageState shared schema
│   ├── agents/
│   │   ├── log_parser/                  # Regex + LLM error extraction
│   │   ├── rtl_correlator/              # pyverilog AST mapping
│   │   ├── waveform_reasoner/           # pywellen signal analysis
│   │   └── summarizer/                  # Claude root-cause synthesis
│   ├── rag/                             # ChromaDB vector store + embeddings
│   ├── report/                          # Jinja2 HTML + JSON report generation
│   └── schemas/                         # Pydantic output models
├── tests/                               # pytest suite with fixtures
├── rag_corpus/known_bugs.json           # 20 seed bug patterns
├── x-tracer/                            # Optional: x-tracer repo (post-MVP)
├── .env                                 # API keys
├── requirements.txt
└── pyproject.toml
```

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Orchestration | LangGraph ≥0.3 |
| LLM | Claude Sonnet 4 (Anthropic) |
| RTL Parsing | pyverilog |
| Waveform | pywellen (Rust/PyO3) |
| Vector Store | ChromaDB |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Report | Jinja2 HTML templates |
| CLI | Typer |
| Validation | Pydantic ≥2.0 |

## 📄 License

MIT
