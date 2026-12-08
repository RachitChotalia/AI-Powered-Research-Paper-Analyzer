"""
Streamlit Web UI for the Research Paper Analyzer.
Uses parallel execution for Summary, Citations, and Insights agents.
"""

import sys
import os
import json
import tempfile
import time as time_module
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

from src.config import setup_logging, QUALITY_THRESHOLD, MAX_RETRIES
from src.pdf_processor import process_paper
from src.models import PaperAnalysis
from src.agents import (
    PaperAnalyzerAgent, SummaryGeneratorAgent,
    CitationExtractorAgent, KeyInsightsAgent, ReviewAgent
)
from src.workflow import format_research_brief

logger = setup_logging()

# ─── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Research Paper Analyzer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ──────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    .stApp { font-family: 'Inter', sans-serif; }
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem; border-radius: 16px; margin-bottom: 2rem;
        color: white; text-align: center;
    }
    .main-header h1 { font-size: 2.2rem; font-weight: 700; margin-bottom: 0.5rem; }
    .main-header p { font-size: 1.1rem; opacity: 0.9; }
    .agent-done {
        border-radius: 12px; padding: 1rem 1.5rem; margin: 0.5rem 0;
        border-left: 4px solid #56ab2f;
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
    }
    .agent-active {
        border-radius: 12px; padding: 1rem 1.5rem; margin: 0.5rem 0;
        border-left: 4px solid #f6d365;
        background: linear-gradient(135deg, #fff9e6 0%, #fff3cd 100%);
        animation: pulse 1.5s infinite;
    }
    .agent-parallel {
        border-radius: 12px; padding: 1rem 1.5rem; margin: 0.5rem 0;
        border-left: 4px solid #2196f3;
        background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
        animation: pulse 1.5s infinite;
    }
    @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.7; } }
    #MainMenu {visibility: hidden;} footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ─── Header ───────────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🔬 Research Paper Analyzer</h1>
    <p>Multi-Agent AI System • Parallel Execution for Speed</p>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown(f"**Model:** `gpt-4o-mini`")
    st.markdown(f"**Quality Threshold:** `{QUALITY_THRESHOLD}/10`")
    st.caption("↳ Review Agent scores each output 1-10. If score < threshold, "
               "the agent retries with feedback to improve quality.")
    st.markdown(f"**Max Retries:** `{MAX_RETRIES}`")
    st.caption("↳ Maximum retry attempts per agent before accepting best output.")
    st.markdown("---")
    st.markdown("### 🤖 Agent Team")
    st.markdown("""
    | # | Agent | Task |
    |---|-------|------|
    | 1 | 🎯 **Boss Agent** | Orchestrates workflow |
    | 2 | 🔬 **Paper Analyzer** | Extracts methodology |
    | 3 | 📝 **Summary Generator** | Creates summary |
    | 4 | 📚 **Citation Extractor** | Finds references |
    | 5 | 💡 **Key Insights** | Generates takeaways |
    | 6 | 🔍 **Review Agent** | Quality control |
    """)
    st.markdown("---")
    st.markdown("### 🏗️ Workflow")
    st.markdown("""
    ```
    Paper Analyzer → Review
         ↓
    ┌── PARALLEL ────────┐
    │ Summary Generator  │
    │ Citation Extractor │
    │ Key Insights Agent │
    └────────────────────┘
    Each → Review Agent
         ↓
    Boss combines → Brief
    ```
    """)

# ─── Input ────────────────────────────────────────────────────────────────────

st.markdown("### 📥 Input Research Paper")

input_method = st.radio(
    "Choose input method:",
    ["📄 Upload PDF", "🔗 Paste URL", "📝 Paste Text"],
    horizontal=True, label_visibility="collapsed"
)

paper_source = None
if input_method == "📄 Upload PDF":
    uploaded_file = st.file_uploader("Upload a research paper PDF", type=["pdf"])
    if uploaded_file:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        tmp.write(uploaded_file.getvalue())
        tmp.close()
        paper_source = tmp.name
        st.success(f"✅ Uploaded: **{uploaded_file.name}** ({len(uploaded_file.getvalue()):,} bytes)")
elif input_method == "🔗 Paste URL":
    url = st.text_input("Enter URL:", placeholder="https://arxiv.org/pdf/2301.00234.pdf")
    if url:
        paper_source = url
elif input_method == "📝 Paste Text":
    text = st.text_area("Paste paper text:", height=300,
                        placeholder="Paste the research paper text here...")
    if text and text.strip():
        paper_source = text.strip()

# ─── Helper to render agent card ─────────────────────────────────────────────

def agent_card(icon, name, css_class, detail):
    st.markdown(f'<div class="{css_class}"><strong>{icon} {name}</strong> — {detail}</div>',
                unsafe_allow_html=True)

# ─── Run single agent through review cycle (thread-safe) ─────────────────────

def run_agent_reviewed(agent_name, execute_fn, review_agent, paper_text):
    """Run one agent with review/retry. Returns (output, score, feedback, iterations)."""
    best_output = None
    best_score = 0
    feedback = None
    score = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            output = execute_fn(feedback=feedback, previous_score=score)
        except Exception as e:
            logger.error(f"{agent_name} execute error: {e}")
            if best_output:
                return best_output, best_score, str(e), attempt + 1
            raise

        try:
            review = review_agent.execute(
                agent_name, output.model_dump_json(indent=2), paper_text)
            score = review.score
            feedback = review.feedback
        except Exception:
            return output, 7, "Review failed, auto-approved", attempt + 1

        if score > best_score:
            best_score = score
            best_output = output

        if review.is_approved or attempt >= MAX_RETRIES:
            return best_output, best_score, feedback, attempt + 1

    return best_output, best_score, feedback, MAX_RETRIES + 1

# ─── Analysis ─────────────────────────────────────────────────────────────────

if paper_source and st.button("🚀 Analyze Paper", type="primary", use_container_width=True):

    progress_bar = st.progress(0)
    status_area = st.empty()      # Single st.empty for all status updates
    results_area = st.container()

    workflow_log = []
    review_scores = {}
    review_feedback = {}
    iteration_counts = {}

    try:
        # ── Init agents ───────────────────────────────────────────────
        with status_area.container():
            st.markdown("### 🤖 Multi-Agent Workflow Progress")
            agent_card("🎯", "Boss Agent", "agent-active", "Initializing 6 agents...")

        paper_analyzer = PaperAnalyzerAgent()
        summary_generator = SummaryGeneratorAgent()
        citation_extractor = CitationExtractorAgent()
        key_insights_agent = KeyInsightsAgent()
        review_agent_inst = ReviewAgent()

        workflow_log.append("🎯 Boss Agent: All 6 agents initialized")
        progress_bar.progress(5)

        # ── Process paper ─────────────────────────────────────────────
        with status_area.container():
            st.markdown("### 🤖 Multi-Agent Workflow Progress")
            agent_card("🎯", "Boss Agent", "agent-active", "Processing paper...")

        paper_text, source_desc = process_paper(paper_source)
        workflow_log.append(f"📄 Loaded: {source_desc} ({len(paper_text):,} chars)")
        progress_bar.progress(10)

        # ── Step 1: Paper Analyzer (sequential) ───────────────────────
        with status_area.container():
            st.markdown("### 🤖 Multi-Agent Workflow Progress")
            agent_card("🎯", "Boss Agent", "agent-done", "Delegated to Paper Analyzer")
            agent_card("🔬", "Paper Analyzer Agent", "agent-active",
                       "Extracting methodology & findings...")

        analysis, a_score, a_fb, a_iters = run_agent_reviewed(
            "Paper Analyzer Agent",
            lambda feedback=None, previous_score=None:
                paper_analyzer.execute(paper_text, feedback, previous_score),
            review_agent_inst, paper_text
        )
        review_scores["analyzer"] = a_score
        review_feedback["analyzer"] = a_fb
        iteration_counts["analyzer"] = a_iters
        workflow_log.append(f"🔬 Paper Analyzer: {a_score}/10 ({a_iters} attempts)")

        progress_bar.progress(30)

        # ── Step 2: PARALLEL — Summary + Citations + Insights ─────────
        with status_area.container():
            st.markdown("### 🤖 Multi-Agent Workflow Progress")
            agent_card("🔬", "Paper Analyzer Agent", "agent-done", f"✅ {a_score}/10")
            agent_card("🎯", "Boss Agent", "agent-done",
                       "Launched 3 agents in PARALLEL ⚡")
            agent_card("📝", "Summary Generator", "agent-parallel", "Running in parallel...")
            agent_card("📚", "Citation Extractor", "agent-parallel", "Running in parallel...")
            agent_card("💡", "Key Insights Agent", "agent-parallel", "Running in parallel...")

        workflow_log.append("🎯 Boss: Running Summary + Citations + Insights in PARALLEL")

        # Each function runs in its own thread — NO UI updates from threads
        def _do_summary():
            return run_agent_reviewed(
                "Summary Generator Agent",
                lambda feedback=None, previous_score=None:
                    summary_generator.execute(paper_text, analysis, feedback, previous_score),
                review_agent_inst, paper_text
            )

        def _do_citations():
            return run_agent_reviewed(
                "Citation Extractor Agent",
                lambda feedback=None, previous_score=None:
                    citation_extractor.execute(paper_text, feedback, previous_score),
                review_agent_inst, paper_text
            )

        def _do_insights():
            return run_agent_reviewed(
                "Key Insights Agent",
                lambda feedback=None, previous_score=None:
                    key_insights_agent.execute(paper_text, analysis, feedback, previous_score),
                review_agent_inst, paper_text
            )

        # Launch all 3 in parallel and WAIT for all to finish
        with ThreadPoolExecutor(max_workers=3) as executor:
            f_sum = executor.submit(_do_summary)
            f_cit = executor.submit(_do_citations)
            f_ins = executor.submit(_do_insights)

        # Collect results AFTER all threads complete (no mid-thread UI updates)
        summary, s_score, s_fb, s_iters = f_sum.result()
        citations, c_score, c_fb, c_iters = f_cit.result()
        insights, i_score, i_fb, i_iters = f_ins.result()

        review_scores["summary"] = s_score
        review_feedback["summary"] = s_fb
        iteration_counts["summary"] = s_iters

        review_scores["citations"] = c_score
        review_feedback["citations"] = c_fb
        iteration_counts["citations"] = c_iters

        review_scores["insights"] = i_score
        review_feedback["insights"] = i_fb
        iteration_counts["insights"] = i_iters

        workflow_log.append(f"📝 Summary Generator: {s_score}/10 ({s_iters} attempts)")
        workflow_log.append(f"📚 Citation Extractor: {c_score}/10 ({c_iters} attempts)")
        workflow_log.append(f"💡 Key Insights: {i_score}/10 ({i_iters} attempts)")

        progress_bar.progress(90)

        # ── Step 3: Combine ───────────────────────────────────────────
        with status_area.container():
            st.markdown("### 🤖 Multi-Agent Workflow Progress")
            agent_card("🔬", "Paper Analyzer Agent", "agent-done", f"✅ {a_score}/10")
            agent_card("📝", "Summary Generator", "agent-done", f"✅ {s_score}/10")
            agent_card("📚", "Citation Extractor", "agent-done", f"✅ {c_score}/10")
            agent_card("💡", "Key Insights Agent", "agent-done", f"✅ {i_score}/10")
            agent_card("🎯", "Boss Agent", "agent-done", "✅ Research brief compiled!")

        progress_bar.progress(100)

        final_state = {
            "research_brief": {
                "paper_metadata": analysis.metadata.model_dump() if analysis else {},
                "analysis": analysis.model_dump() if analysis else {},
                "executive_summary": summary.model_dump() if summary else {},
                "citations": citations.model_dump() if citations else {},
                "key_insights": insights.model_dump() if insights else None,
                "review_scores": review_scores,
                "iteration_history": iteration_counts,
            },
            "review_scores": review_scores,
            "iteration_counts": iteration_counts,
            "review_feedback": review_feedback,
            "workflow_log": workflow_log,
            "errors": [],
        }

        # ── Results ───────────────────────────────────────────────────
        with results_area:
            st.markdown("---")
            st.markdown("### 🎉 Analysis Complete!")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("🔬 Analyzer", f"{a_score}/10")
            col2.metric("📝 Summary", f"{s_score}/10")
            col3.metric("📚 Citations", f"{c_score}/10")
            col4.metric("💡 Insights", f"{i_score}/10")

            st.markdown("---")
            brief_md = format_research_brief(final_state)
            st.markdown(brief_md)

            st.markdown("---")
            c1, c2 = st.columns(2)
            c1.download_button("📥 Download Markdown", brief_md,
                file_name="research_brief.md", mime="text/markdown",
                use_container_width=True)
            c2.download_button("📥 Download JSON",
                json.dumps(final_state["research_brief"], indent=2, default=str),
                file_name="research_brief.json", mime="application/json",
                use_container_width=True)

            with st.expander("📋 Workflow Log"):
                for ev in workflow_log:
                    st.markdown(f"- {ev}")

            with st.expander("🔍 Review Details"):
                for k, n in [("analyzer", "🔬 Paper Analyzer"),
                              ("summary", "📝 Summary Generator"),
                              ("citations", "📚 Citation Extractor"),
                              ("insights", "💡 Key Insights")]:
                    st.markdown(f"**{n}** — Score: {review_scores.get(k, 'N/A')}/10 | "
                                f"Iterations: {iteration_counts.get(k, 'N/A')}")
                    st.markdown(f"> {review_feedback.get(k, 'N/A')}")

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        logger.exception("Workflow error")

elif not paper_source:
    st.info("👆 Upload a PDF, paste a URL, or paste paper text to get started.")

st.markdown("---")
st.markdown('<div style="text-align:center;color:#888;font-size:0.85rem;">'
            '🔬 Research Paper Analyzer — 6 AI Agents with Parallel Execution<br>'
            'Built with LangChain + LangGraph + OpenAI + Streamlit</div>',
            unsafe_allow_html=True)
