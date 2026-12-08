# 🔬 AI-Powered Research Paper Analyzer

A **multi-agent AI system** that automatically reads, analyzes, and summarizes academic research papers. Built with **LangChain + LangGraph + OpenAI**, it uses 6 specialized AI agents working together — each with its own role, identity, and LLM instance — to produce a comprehensive research brief with quality control.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Agent Details](#agent-details)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Sample Output](#sample-output)
- [Demo Video Script](#demo-video-script)
- [Technical Details](#technical-details)
- [Error Handling](#error-handling)

---

## Overview

Researchers often spend hours reading papers to decide relevance. This system automates that with a **production-grade, multi-agent pipeline**:

1. **Upload/paste** any research paper (PDF, URL, or text)
2. **6 AI agents** analyze it in parallel
3. **Review Agent** ensures quality with scoring and iteration
4. **Get a structured research brief** in seconds

### What makes it special?
- **True multi-agent**: Each agent is an independent Python class with its own LLM, prompts, and logic
- **Quality control**: Review Agent scores every output (1-10) and triggers retries if quality is low
- **Parallel execution**: Summary, Citations, and Insights agents run simultaneously (~50% faster)
- **Robust**: Auto-converts arXiv URLs, handles short/long papers, retries on API failures

---

## Features

| Feature | Description |
|---------|-------------|
| 🤖 **6 Specialized Agents** | Boss, Paper Analyzer, Summary Generator, Citation Extractor, Key Insights, Review Agent |
| 🔄 **Quality Review Loop** | Review Agent scores outputs (1-10), triggers retries with feedback if below threshold |
| ⚡ **Parallel Execution** | 3 agents run concurrently using ThreadPoolExecutor for speed |
| 📄 **Multiple Input Methods** | PDF upload, arXiv URL (auto-converts `/abs/` to `/pdf/`), paste text |
| 📊 **Structured Output** | Markdown research brief + downloadable JSON with all metadata |
| 🎯 **LangGraph Workflow** | State-based graph with 10 nodes, conditional edges, retry logic |
| 🛡️ **Error Handling** | API retries with exponential backoff, PDF fallback extractors, graceful failures |
| 🎨 **Streamlit UI** | Premium web interface with real-time agent progress tracking |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    USER INPUT                                │
│         (PDF Upload / arXiv URL / Pasted Text)               │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────┐
│                 🎯 BOSS AGENT (Orchestrator)                 │
│         Initializes agents, manages workflow, combines       │
└──────────────────────┬──────────────────────────────────────┘
                       │
           ┌───────────▼───────────┐
           │  📥 PDF PROCESSOR     │
           │  Extract & clean text │
           └───────────┬───────────┘
                       │
    ═══════════════════╪════════════════════════
    STEP 1 (Sequential — must complete first)
    ═══════════════════╪════════════════════════
                       │
           ┌───────────▼───────────┐
           │ 🔬 PAPER ANALYZER    │ ──→ 🔍 REVIEW AGENT
           │  AGENT               │      Score ≥ 7? ✅
           │  Methodology, findings│      Score < 7? 🔄 Retry
           └───────────┬───────────┘
                       │
    ═══════════════════╪════════════════════════
    STEP 2 (PARALLEL — 3 agents at once)
    ═══════════════════╪════════════════════════
                       │
        ┌──────────────┼──────────────┐
        │              │              │
        ▼              ▼              ▼
  ┌───────────┐  ┌───────────┐  ┌───────────┐
  │ 📝 SUMMARY│  │ 📚 CITATION│  │ 💡 KEY     │
  │ GENERATOR │  │ EXTRACTOR │  │ INSIGHTS  │
  │ AGENT     │  │ AGENT     │  │ AGENT     │
  └─────┬─────┘  └─────┬─────┘  └─────┬─────┘
        │              │              │
        ▼              ▼              ▼
   🔍 REVIEW      🔍 REVIEW     🔍 REVIEW
     AGENT          AGENT         AGENT
        │              │              │
        └──────────────┼──────────────┘
                       │
    ═══════════════════╪════════════════════════
    STEP 3 (Combine)
    ═══════════════════╪════════════════════════
                       │
           ┌───────────▼───────────┐
           │ 🎯 BOSS AGENT        │
           │  Combines all outputs │
           │  into Research Brief  │
           └───────────┬───────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────┐
│                📄 RESEARCH BRIEF                             │
│  • Paper Metadata    • Executive Summary                     │
│  • Research Analysis • Citations & References                │
│  • Key Insights      • Quality Scores                        │
└──────────────────────────────────────────────────────────────┘
```

---

## Agent Details

### 1. 🎯 Boss Agent — `BossAgent`
- **Type**: Programmatic orchestrator (not LLM-based)
- **Role**: Initializes all sub-agents, delegates tasks, manages review/retry cycles, combines final output
- **Key Logic**: Runs Paper Analyzer sequentially, then launches 3 agents in parallel using `ThreadPoolExecutor`

### 2. 🔬 Paper Analyzer Agent — `PaperAnalyzerAgent`
- **Temperature**: 0.2 (low — for factual extraction)
- **Input**: Full paper text
- **Output**: `PaperAnalysis` — metadata (title, authors, year), problem statement, methodology, experiments, key findings, limitations
- **System Prompt Identity**: "You are the Paper Analyzer Agent — a specialist at reading and dissecting academic research papers"

### 3. 📝 Summary Generator Agent — `SummaryGeneratorAgent`
- **Temperature**: 0.4 (slightly creative for good writing)
- **Input**: Paper text + Paper Analysis (from Agent 2)
- **Output**: `ExecutiveSummary` — 150-200 word summary with word count
- **System Prompt Identity**: "You are the Summary Generator Agent — a specialist at distilling complex research into clear summaries"

### 4. 📚 Citation Extractor Agent — `CitationExtractorAgent`
- **Temperature**: 0.1 (very low for precise extraction)
- **Input**: Paper text (optimized: first 5k + last 20k chars where references live)
- **Output**: `CitationExtraction` — total count, individual citations (authors, title, year, venue), key related work
- **System Prompt Identity**: "You are the Citation Extractor Agent — a specialist at identifying and organizing academic citations"

### 5. 💡 Key Insights Agent — `KeyInsightsAgent`
- **Temperature**: 0.5 (higher for creative insights)
- **Input**: Paper text + Paper Analysis (from Agent 2)
- **Output**: `KeyInsights` — practical takeaways, field implications, applications, future directions
- **System Prompt Identity**: "You are the Key Insights Agent — a specialist at identifying practical takeaways"

### 6. 🔍 Review Agent — `ReviewAgent`
- **Temperature**: 0.2 (low for consistent reviews)
- **Input**: Any agent's output + original paper text (8k chars for verification)
- **Output**: `ReviewResult` — score (1-10), is_approved, feedback, strengths, weaknesses
- **System Prompt Identity**: "You are the Review Agent — the quality controller for a multi-agent research analysis team"

---

## How It Works

### Step-by-step workflow:

1. **User provides input** → PDF file, arXiv URL, or pasted text
2. **PDF Processor** extracts and cleans text (pdfplumber primary, PyPDF2 fallback)
3. **Boss Agent** initializes all 5 sub-agents (each with own LLM instance)
4. **Paper Analyzer Agent** reads the paper → extracts structured data
5. **Review Agent** evaluates the analysis → scores 1-10
   - If score ≥ 7 (Quality Threshold) → ✅ approved
   - If score < 7 → 🔄 retry with feedback (up to Max Retries = 2)
6. **Three agents run IN PARALLEL**:
   - Summary Generator creates executive summary
   - Citation Extractor finds all references
   - Key Insights Agent generates takeaways
7. **Review Agent** evaluates ALL three outputs (each with same approve/retry logic)
8. **Boss Agent** combines all approved outputs into final Research Brief
9. **Output** rendered as Markdown + downloadable JSON

### Quality Threshold Explained

The **Quality Threshold** (default: 7/10) is the minimum score the Review Agent must give for an output to be approved:

```
Agent produces output
        ↓
Review Agent scores it (1-10)
        ↓
Score ≥ 7? → ✅ Approved, proceed
Score < 7? → 🔄 Review Agent provides specific feedback
        ↓
Agent retries with that feedback incorporated
        ↓
Review Agent scores again
        ↓
Still < 7 after max retries? → Accept best attempt
```

This ensures every section of the research brief meets a quality bar rather than accepting the first LLM response blindly.

---

## Project Structure

```
vilambo/
├── app.py                    # Streamlit web UI with real-time agent progress
├── main.py                   # CLI entry point using BossAgent
├── requirements.txt          # Python dependencies
├── .env                      # Environment variables (OPENAI_API_KEY)
├── .gitignore                # Git ignore rules
├── README.md                 # This file
│
└── src/                      # Core source code
    ├── __init__.py            # Package init
    ├── config.py              # Configuration (model, thresholds, logging)
    ├── models.py              # Pydantic models for all agent outputs
    ├── agents.py              # 6 agent classes (BaseAgent → each specialized agent)
    ├── workflow.py            # LangGraph state graph (10 nodes, conditional edges)
    ├── prompts.py             # Prompt templates for each agent
    └── pdf_processor.py       # PDF extraction (pdfplumber + PyPDF2 + URL handling)
```

### Key Files Explained

| File | Lines | What it does |
|------|-------|-------------|
| `agents.py` | ~850 | All 6 agent classes. `BaseAgent` provides shared LLM calling, JSON parsing, retry logic. Each agent subclass has its own `SYSTEM_PROMPT` and `execute()` method. `BossAgent` orchestrates with `ThreadPoolExecutor`. |
| `workflow.py` | ~450 | LangGraph `StateGraph` with 10 nodes (input, 4 agents, 4 reviewers, combiner). Conditional edges implement the retry logic. `format_research_brief()` produces the final Markdown. |
| `models.py` | ~120 | Pydantic v2 models: `PaperAnalysis`, `ExecutiveSummary`, `CitationExtraction`, `KeyInsights`, `ReviewResult`, `AgentState`. Ensures type safety across the pipeline. |
| `pdf_processor.py` | ~280 | Handles PDF/URL/text input. Auto-converts arXiv URLs (`/abs/` → `/pdf/`). Uses pdfplumber with PyPDF2 fallback. Cleans and truncates text. |
| `app.py` | ~390 | Streamlit UI with agent progress cards, parallel execution display, quality score metrics, downloadable outputs (Markdown + JSON). |

---

## Setup & Installation

### Prerequisites
- Python 3.9+
- OpenAI API key

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/vilambo.git
cd vilambo

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create .env file with your OpenAI API key
echo OPENAI_API_KEY=your-api-key-here > .env

# 4. Run the Streamlit app
python -m streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## Usage

### Option 1: Streamlit Web UI (Recommended)

```bash
python -m streamlit run app.py
```

1. Open `http://localhost:8501`
2. Choose input method: **Upload PDF**, **Paste URL**, or **Paste Text**
3. Click **🚀 Analyze Paper**
4. Watch agents work in real-time
5. Download the research brief (Markdown or JSON)

**Supported URLs:**
- `https://arxiv.org/abs/2405.03952` — auto-converts to PDF
- `https://arxiv.org/pdf/2405.03952` — direct PDF
- Any direct PDF URL

### Option 2: Command Line

```bash
# Analyze a local PDF
python main.py paper.pdf

# Analyze from URL
python main.py https://arxiv.org/abs/2405.03952

# Save output to file
python main.py --output brief.md paper.pdf

# JSON output
python main.py --json paper.pdf

# Verbose logging
python main.py -v paper.pdf
```

---

## Sample Output

The system produces a structured research brief like this:

```markdown
# 📄 Research Paper Analysis Brief

## 1. Paper Metadata
- **Title:** Attention Is All You Need
- **Authors:** Vaswani, Shazeer, Parmar, et al.
- **Year:** 2017
- **Venue:** NeurIPS

## 2. Research Analysis
### Problem Statement
Sequence modeling relies on recurrent networks which are slow...

### Methodology
Proposed the Transformer architecture using self-attention...

### Key Findings
Achieved state-of-the-art BLEU scores on machine translation...

## 3. Executive Summary
This paper introduces the Transformer, a novel architecture... (178 words)

## 4. Citations & References
**Total citations found:** 42
1. Bahdanau et al. *Neural Machine Translation by Jointly Learning...* (2014)
...

## 5. Key Insights
### Practical Takeaways
- Self-attention can replace recurrence for sequence modeling...

## Quality Metrics
| Agent             | Score | Iterations |
|-------------------|-------|------------|
| Paper Analyzer    | 9/10  | 1          |
| Summary Generator | 8/10  | 1          |
| Citation Extractor| 9/10  | 1          |
| Key Insights      | 8/10  | 1          |
```

---

## Demo Video Script

Use this script to record a ~3-5 minute demo video:

### Slide 1: Introduction (30 seconds)
> "This is an AI-Powered Research Paper Analyzer built using LangChain and LangGraph.
> It uses 6 specialized AI agents to automatically analyze research papers."

### Slide 2: Architecture (45 seconds)
> Show the sidebar's agent team table and workflow diagram.
> "We have a Boss Agent that orchestrates, a Paper Analyzer for methodology extraction,
> Summary Generator for executive summaries, Citation Extractor for references,
> Key Insights Agent for takeaways, and a Review Agent for quality control."

### Slide 3: Live Demo — PDF Upload (60 seconds)
> 1. Upload a research paper PDF
> 2. Click Analyze Paper
> 3. Show the agents running: "Paper Analyzer runs first, then three agents
>    run in parallel for speed"
> 4. Show the quality scores when done

### Slide 4: Live Demo — arXiv URL (45 seconds)
> 1. Switch to "Paste URL"
> 2. Paste `https://arxiv.org/abs/2405.03952`
> 3. "It auto-converts arXiv abstract URLs to PDF URLs"
> 4. Show results

### Slide 5: Results Walkthrough (60 seconds)
> Scroll through the research brief:
> - Paper metadata
> - Analysis (methodology, findings)
> - Executive summary
> - Citations list
> - Key insights
> - Quality metrics table
> - Workflow log showing agent communication

### Slide 6: Code Walkthrough (45 seconds)
> Show `src/agents.py`:
> "Each agent is an independent Python class with its own system prompt,
> temperature setting, and execute() method.
> The BossAgent runs them with review/retry cycles and parallel execution."

### Slide 7: Download & Close (15 seconds)
> Click Download Markdown and Download JSON buttons.
> "The system produces both human-readable Markdown and structured JSON output."

---

## Technical Details

### Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | LangGraph (state-based multi-agent workflow) |
| LLM | OpenAI gpt-4o-mini |
| Agent Framework | LangChain + custom Python classes |
| Data Validation | Pydantic v2 |
| PDF Extraction | pdfplumber (primary) + PyPDF2 (fallback) |
| Web UI | Streamlit |
| Parallelism | Python ThreadPoolExecutor |

### Design Decisions

1. **Class-based agents** — Each agent is a Python class inheriting from `BaseAgent`, not just a function. This gives each agent its own identity, LLM instance, temperature, and system prompt.

2. **Parallel execution** — After Paper Analysis (which others depend on), Summary/Citations/Insights run simultaneously. This cuts wait time from ~3-4 minutes to ~1-1.5 minutes.

3. **Smart text truncation** — Citation Extractor only gets first 5k + last 20k chars (references are at the end). Review Agent gets 8k chars. This dramatically speeds up LLM calls.

4. **arXiv URL auto-conversion** — Regex-based conversion from `/abs/` or `/html/` to `/pdf/` URLs so users don't need to find the PDF link manually.

5. **Review-driven iteration** — Instead of accepting the first LLM output, every agent's output goes through quality review. If the score is below threshold, the agent retries with the reviewer's specific feedback incorporated into its prompt.

---

## Error Handling

| Scenario | How it's handled |
|----------|-----------------|
| OpenAI API rate limit or timeout | Exponential backoff retry (up to 3 attempts) |
| PDF text extraction fails | Falls back from pdfplumber → PyPDF2 |
| Review Agent fails | Auto-approves with score 7 (prevents blocking) |
| Agent produces invalid JSON | Multi-strategy parsing: direct → markdown block → regex extraction |
| Paper text too long | Truncated to 80k chars at sentence boundaries |
| arXiv abstract URL given | Auto-converts `/abs/` to `/pdf/` |
| Very short PDF content | Accepted (min threshold: 10 chars) |
| Max retries exhausted | Best-scoring output is used |

---

## Configuration

All settings are in `src/config.py`:

```python
LLM_MODEL = "gpt-4o-mini"      # OpenAI model to use
LLM_TEMPERATURE = 0.3           # Default temperature
QUALITY_THRESHOLD = 7            # Min review score to approve (1-10)
MAX_RETRIES = 2                  # Max retry attempts per agent
MAX_PAPER_CHARS = 80000          # Max paper text length
```

---

## License

This project was built as part of the AI Agent Developer Assignment.

---

*Built with ❤️ using LangChain + LangGraph + OpenAI + Streamlit*
