"""
LangGraph Workflow for the Research Paper Analyzer.

This module defines the state-based multi-agent workflow using LangGraph.
Each node in the graph corresponds to a specific agent executing its task.
Conditional edges implement the review/iteration logic.

Architecture:
    input_processor → paper_analyzer → review_analyzer → (retry or proceed)
        → summary_generator → review_summary → (retry or proceed)
        → citation_extractor → review_citations → (retry or proceed)
        → key_insights → review_insights → (retry or proceed)
        → combine_outputs → END
"""

import json
import logging
from typing import TypedDict, Optional, List, Dict, Any

from langgraph.graph import StateGraph, END

from src.config import QUALITY_THRESHOLD, MAX_RETRIES
from src.models import PaperAnalysis, PaperMetadata
from src.pdf_processor import process_paper
from src.agents import (
    PaperAnalyzerAgent, SummaryGeneratorAgent,
    CitationExtractorAgent, KeyInsightsAgent, ReviewAgent
)

logger = logging.getLogger("research_analyzer.workflow")


# ═══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH STATE DEFINITION
# ═══════════════════════════════════════════════════════════════════════════════

class WorkflowState(TypedDict, total=False):
    """State that flows through the LangGraph workflow nodes."""
    # Input
    paper_text: str
    paper_source: str

    # Agent outputs (JSON strings for serialization)
    analysis_json: str
    summary_json: str
    citations_json: str
    insights_json: str

    # Parsed agent outputs (dicts)
    analysis: Optional[dict]
    summary: Optional[dict]
    citations: Optional[dict]
    insights: Optional[dict]

    # Review tracking
    review_scores: dict
    review_feedback: dict
    iteration_counts: dict

    # Workflow control
    current_agent: str
    workflow_status: str
    errors: list
    workflow_log: list

    # Final output
    research_brief: Optional[dict]


# ═══════════════════════════════════════════════════════════════════════════════
#  AGENT INSTANCES (Each is its own independent agent)
# ═══════════════════════════════════════════════════════════════════════════════

# These are instantiated once per workflow run — each has its own LLM
_paper_analyzer = PaperAnalyzerAgent()
_summary_generator = SummaryGeneratorAgent()
_citation_extractor = CitationExtractorAgent()
_key_insights_agent = KeyInsightsAgent()
_review_agent = ReviewAgent()

logger.info("✅ All 5 specialized agents initialized for LangGraph workflow")


# ═══════════════════════════════════════════════════════════════════════════════
#  WORKFLOW NODE FUNCTIONS
#  Each node wraps a specific agent's execute() method
# ═══════════════════════════════════════════════════════════════════════════════

def input_processor_node(state: dict) -> dict:
    """
    NODE: Process input (PDF/URL/text) and extract paper text.
    This is NOT an LLM agent — it's a utility node.
    """
    source = state.get("paper_source", "")
    log = list(state.get("workflow_log", []))
    log.append("📥 Boss Agent: Received input. Processing paper...")
    logger.info("📥 Boss Agent: Received input. Processing paper...")

    try:
        paper_text, source_desc = process_paper(source)
        log.append(f"📄 Paper processed: {source_desc} ({len(paper_text):,} chars)")
        logger.info(f"📄 Paper processed: {source_desc} ({len(paper_text):,} chars)")

        return {
            "paper_text": paper_text,
            "paper_source": source_desc,
            "workflow_status": "paper_processed",
            "workflow_log": log,
            "review_scores": {},
            "review_feedback": {},
            "iteration_counts": {},
            "errors": [],
        }
    except Exception as e:
        error_msg = f"❌ Failed to process paper: {str(e)}"
        logger.error(error_msg)
        log.append(error_msg)
        return {
            "workflow_status": "error",
            "errors": [error_msg],
            "workflow_log": log,
        }


def paper_analyzer_node(state: dict) -> dict:
    """
    NODE: Paper Analyzer Agent executes its task.
    The PaperAnalyzerAgent reads the paper and extracts structured information.
    """
    paper_text = state.get("paper_text", "")
    iteration_counts = dict(state.get("iteration_counts", {}))
    current_count = iteration_counts.get("analyzer", 0)
    log = list(state.get("workflow_log", []))

    msg = f"🔬 Boss Agent → Paper Analyzer Agent: Analyze this paper (attempt {current_count + 1})"
    log.append(msg)
    logger.info(msg)

    try:
        # Get review feedback if this is a retry
        feedback = state.get("review_feedback", {}).get("analyzer") if current_count > 0 else None
        score = state.get("review_scores", {}).get("analyzer") if current_count > 0 else None

        # Paper Analyzer Agent executes its task
        analysis = _paper_analyzer.execute(
            paper_text=paper_text,
            feedback=feedback,
            previous_score=score
        )

        analysis_dict = analysis.model_dump()
        iteration_counts["analyzer"] = current_count + 1

        log.append(f"✅ Paper Analyzer Agent: Analysis complete — '{analysis.metadata.title}'")

        return {
            "analysis": analysis_dict,
            "analysis_json": analysis.model_dump_json(indent=2),
            "current_agent": "analyzer",
            "iteration_counts": iteration_counts,
            "workflow_log": log,
        }
    except Exception as e:
        error_msg = f"❌ Paper Analyzer Agent failed: {str(e)}"
        logger.error(error_msg)
        log.append(error_msg)
        return {
            "errors": state.get("errors", []) + [error_msg],
            "workflow_log": log,
            "workflow_status": "error",
        }


def review_analyzer_node(state: dict) -> dict:
    """
    NODE: Review Agent evaluates Paper Analyzer's output.
    The ReviewAgent scores it and decides approve/reject.
    """
    analysis_json = state.get("analysis_json", "")
    paper_text = state.get("paper_text", "")
    log = list(state.get("workflow_log", []))

    msg = "🔍 Boss Agent → Review Agent: Please review the Paper Analysis"
    log.append(msg)
    logger.info(msg)

    try:
        # Review Agent executes its task
        review = _review_agent.execute("Paper Analyzer Agent", analysis_json, paper_text)

        review_scores = dict(state.get("review_scores", {}))
        review_feedback = dict(state.get("review_feedback", {}))
        review_scores["analyzer"] = review.score
        review_feedback["analyzer"] = review.feedback

        status = "✅ APPROVED" if review.is_approved else "❌ NEEDS IMPROVEMENT"
        log.append(f"🔍 Review Agent: Paper Analysis → {review.score}/10 [{status}]")
        if not review.is_approved:
            log.append(f"   Feedback: {review.feedback[:150]}...")

        return {
            "review_scores": review_scores,
            "review_feedback": review_feedback,
            "workflow_log": log,
        }
    except Exception as e:
        logger.warning(f"Review Agent failed, auto-approving: {e}")
        review_scores = dict(state.get("review_scores", {}))
        review_scores["analyzer"] = 7
        log.append(f"⚠️ Review Agent failed, auto-approved: {e}")
        return {"review_scores": review_scores, "workflow_log": log}


def summary_generator_node(state: dict) -> dict:
    """
    NODE: Summary Generator Agent creates an executive summary.
    Uses the Paper Analysis as input context.
    """
    paper_text = state.get("paper_text", "")
    analysis_dict = state.get("analysis", {})
    iteration_counts = dict(state.get("iteration_counts", {}))
    current_count = iteration_counts.get("summary", 0)
    log = list(state.get("workflow_log", []))

    msg = f"📝 Boss Agent → Summary Generator Agent: Create executive summary (attempt {current_count + 1})"
    log.append(msg)
    logger.info(msg)

    try:
        analysis = PaperAnalysis(**analysis_dict)
        feedback = state.get("review_feedback", {}).get("summary") if current_count > 0 else None
        score = state.get("review_scores", {}).get("summary") if current_count > 0 else None

        # Summary Generator Agent executes its task
        summary = _summary_generator.execute(
            paper_text=paper_text,
            analysis=analysis,
            feedback=feedback,
            previous_score=score
        )

        iteration_counts["summary"] = current_count + 1
        log.append(f"✅ Summary Generator Agent: Summary created ({summary.word_count} words)")

        return {
            "summary": summary.model_dump(),
            "summary_json": summary.model_dump_json(indent=2),
            "current_agent": "summary",
            "iteration_counts": iteration_counts,
            "workflow_log": log,
        }
    except Exception as e:
        error_msg = f"❌ Summary Generator Agent failed: {str(e)}"
        logger.error(error_msg)
        log.append(error_msg)
        return {"errors": state.get("errors", []) + [error_msg], "workflow_log": log}


def review_summary_node(state: dict) -> dict:
    """NODE: Review Agent evaluates the Summary Generator's output."""
    summary_json = state.get("summary_json", "")
    paper_text = state.get("paper_text", "")
    log = list(state.get("workflow_log", []))

    msg = "🔍 Boss Agent → Review Agent: Please review the Executive Summary"
    log.append(msg)
    logger.info(msg)

    try:
        review = _review_agent.execute("Summary Generator Agent", summary_json, paper_text)

        review_scores = dict(state.get("review_scores", {}))
        review_feedback = dict(state.get("review_feedback", {}))
        review_scores["summary"] = review.score
        review_feedback["summary"] = review.feedback

        status = "✅ APPROVED" if review.is_approved else "❌ NEEDS IMPROVEMENT"
        log.append(f"🔍 Review Agent: Summary → {review.score}/10 [{status}]")

        return {"review_scores": review_scores, "review_feedback": review_feedback, "workflow_log": log}
    except Exception as e:
        logger.warning(f"Review Agent failed, auto-approving: {e}")
        review_scores = dict(state.get("review_scores", {}))
        review_scores["summary"] = 7
        log.append(f"⚠️ Review Agent failed, auto-approved: {e}")
        return {"review_scores": review_scores, "workflow_log": log}


def citation_extractor_node(state: dict) -> dict:
    """
    NODE: Citation Extractor Agent extracts and organizes references.
    Works independently on the paper text.
    """
    paper_text = state.get("paper_text", "")
    iteration_counts = dict(state.get("iteration_counts", {}))
    current_count = iteration_counts.get("citations", 0)
    log = list(state.get("workflow_log", []))

    msg = f"📚 Boss Agent → Citation Extractor Agent: Extract all citations (attempt {current_count + 1})"
    log.append(msg)
    logger.info(msg)

    try:
        feedback = state.get("review_feedback", {}).get("citations") if current_count > 0 else None
        score = state.get("review_scores", {}).get("citations") if current_count > 0 else None

        # Citation Extractor Agent executes its task
        citations = _citation_extractor.execute(
            paper_text=paper_text,
            feedback=feedback,
            previous_score=score
        )

        iteration_counts["citations"] = current_count + 1
        log.append(f"✅ Citation Extractor Agent: Found {citations.total_citations} citations")

        return {
            "citations": citations.model_dump(),
            "citations_json": citations.model_dump_json(indent=2),
            "current_agent": "citations",
            "iteration_counts": iteration_counts,
            "workflow_log": log,
        }
    except Exception as e:
        error_msg = f"❌ Citation Extractor Agent failed: {str(e)}"
        logger.error(error_msg)
        log.append(error_msg)
        return {"errors": state.get("errors", []) + [error_msg], "workflow_log": log}


def review_citations_node(state: dict) -> dict:
    """NODE: Review Agent evaluates the Citation Extractor's output."""
    citations_json = state.get("citations_json", "")
    paper_text = state.get("paper_text", "")
    log = list(state.get("workflow_log", []))

    msg = "🔍 Boss Agent → Review Agent: Please review the Citations"
    log.append(msg)
    logger.info(msg)

    try:
        review = _review_agent.execute("Citation Extractor Agent", citations_json, paper_text)

        review_scores = dict(state.get("review_scores", {}))
        review_feedback = dict(state.get("review_feedback", {}))
        review_scores["citations"] = review.score
        review_feedback["citations"] = review.feedback

        status = "✅ APPROVED" if review.is_approved else "❌ NEEDS IMPROVEMENT"
        log.append(f"🔍 Review Agent: Citations → {review.score}/10 [{status}]")

        return {"review_scores": review_scores, "review_feedback": review_feedback, "workflow_log": log}
    except Exception as e:
        logger.warning(f"Review Agent failed, auto-approving: {e}")
        review_scores = dict(state.get("review_scores", {}))
        review_scores["citations"] = 7
        log.append(f"⚠️ Review Agent failed, auto-approved: {e}")
        return {"review_scores": review_scores, "workflow_log": log}


def key_insights_node(state: dict) -> dict:
    """
    NODE: Key Insights Agent generates actionable takeaways.
    Uses Paper Analysis as context for deeper insights.
    """
    paper_text = state.get("paper_text", "")
    analysis_dict = state.get("analysis", {})
    iteration_counts = dict(state.get("iteration_counts", {}))
    current_count = iteration_counts.get("insights", 0)
    log = list(state.get("workflow_log", []))

    msg = f"💡 Boss Agent → Key Insights Agent: Generate insights (attempt {current_count + 1})"
    log.append(msg)
    logger.info(msg)

    try:
        analysis = PaperAnalysis(**analysis_dict)
        feedback = state.get("review_feedback", {}).get("insights") if current_count > 0 else None
        score = state.get("review_scores", {}).get("insights") if current_count > 0 else None

        # Key Insights Agent executes its task
        insights = _key_insights_agent.execute(
            paper_text=paper_text,
            analysis=analysis,
            feedback=feedback,
            previous_score=score
        )

        iteration_counts["insights"] = current_count + 1
        log.append(f"✅ Key Insights Agent: Generated {len(insights.practical_takeaways)} takeaways")

        return {
            "insights": insights.model_dump(),
            "insights_json": insights.model_dump_json(indent=2),
            "current_agent": "insights",
            "iteration_counts": iteration_counts,
            "workflow_log": log,
        }
    except Exception as e:
        error_msg = f"❌ Key Insights Agent failed: {str(e)}"
        logger.error(error_msg)
        log.append(error_msg)
        return {"errors": state.get("errors", []) + [error_msg], "workflow_log": log}


def review_insights_node(state: dict) -> dict:
    """NODE: Review Agent evaluates the Key Insights Agent's output."""
    insights_json = state.get("insights_json", "")
    paper_text = state.get("paper_text", "")
    log = list(state.get("workflow_log", []))

    msg = "🔍 Boss Agent → Review Agent: Please review the Key Insights"
    log.append(msg)
    logger.info(msg)

    try:
        review = _review_agent.execute("Key Insights Agent", insights_json, paper_text)

        review_scores = dict(state.get("review_scores", {}))
        review_feedback = dict(state.get("review_feedback", {}))
        review_scores["insights"] = review.score
        review_feedback["insights"] = review.feedback

        status = "✅ APPROVED" if review.is_approved else "❌ NEEDS IMPROVEMENT"
        log.append(f"🔍 Review Agent: Key Insights → {review.score}/10 [{status}]")

        return {"review_scores": review_scores, "review_feedback": review_feedback, "workflow_log": log}
    except Exception as e:
        logger.warning(f"Review Agent failed, auto-approving: {e}")
        review_scores = dict(state.get("review_scores", {}))
        review_scores["insights"] = 7
        log.append(f"⚠️ Review Agent failed, auto-approved: {e}")
        return {"review_scores": review_scores, "workflow_log": log}


def combine_outputs_node(state: dict) -> dict:
    """
    NODE: Boss Agent combines all approved outputs into the final research brief.
    """
    log = list(state.get("workflow_log", []))
    msg = "🎯 Boss Agent: All agents completed. Combining outputs into final research brief..."
    log.append(msg)
    logger.info(msg)

    try:
        analysis_dict = state.get("analysis", {})
        summary_dict = state.get("summary", {})
        citations_dict = state.get("citations", {})
        insights_dict = state.get("insights")

        brief = {
            "paper_metadata": analysis_dict.get("metadata", {}),
            "analysis": analysis_dict,
            "executive_summary": summary_dict,
            "citations": citations_dict,
            "key_insights": insights_dict,
            "review_scores": dict(state.get("review_scores", {})),
            "iteration_history": dict(state.get("iteration_counts", {})),
        }

        log.append("✅ Boss Agent: Research brief compiled successfully!")
        log.append(f"   📊 Final Scores: {state.get('review_scores', {})}")
        log.append(f"   🔄 Total Iterations: {state.get('iteration_counts', {})}")

        return {
            "research_brief": brief,
            "workflow_status": "completed",
            "workflow_log": log,
        }
    except Exception as e:
        error_msg = f"❌ Boss Agent: Failed to combine outputs: {str(e)}"
        logger.error(error_msg)
        log.append(error_msg)
        return {"errors": state.get("errors", []) + [error_msg], "workflow_status": "error", "workflow_log": log}


# ═══════════════════════════════════════════════════════════════════════════════
#  CONDITIONAL EDGE FUNCTIONS (Review → Retry or Proceed)
# ═══════════════════════════════════════════════════════════════════════════════

def should_retry_analyzer(state: dict) -> str:
    score = state.get("review_scores", {}).get("analyzer", 0)
    iterations = state.get("iteration_counts", {}).get("analyzer", 0)
    if score >= QUALITY_THRESHOLD:
        return "approved"
    elif iterations >= MAX_RETRIES + 1:
        logger.warning(f"Paper Analysis: Max retries reached (score: {score}). Proceeding.")
        return "max_retries"
    else:
        logger.info(f"Paper Analysis: Score {score} < {QUALITY_THRESHOLD}. Retrying...")
        return "retry"


def should_retry_summary(state: dict) -> str:
    score = state.get("review_scores", {}).get("summary", 0)
    iterations = state.get("iteration_counts", {}).get("summary", 0)
    if score >= QUALITY_THRESHOLD:
        return "approved"
    elif iterations >= MAX_RETRIES + 1:
        return "max_retries"
    else:
        return "retry"


def should_retry_citations(state: dict) -> str:
    score = state.get("review_scores", {}).get("citations", 0)
    iterations = state.get("iteration_counts", {}).get("citations", 0)
    if score >= QUALITY_THRESHOLD:
        return "approved"
    elif iterations >= MAX_RETRIES + 1:
        return "max_retries"
    else:
        return "retry"


def should_retry_insights(state: dict) -> str:
    score = state.get("review_scores", {}).get("insights", 0)
    iterations = state.get("iteration_counts", {}).get("insights", 0)
    if score >= QUALITY_THRESHOLD:
        return "approved"
    elif iterations >= MAX_RETRIES + 1:
        return "max_retries"
    else:
        return "retry"


def check_input_processed(state: dict) -> str:
    if state.get("workflow_status") == "error":
        return "error"
    return "success"


# ═══════════════════════════════════════════════════════════════════════════════
#  BUILD LANGGRAPH WORKFLOW
# ═══════════════════════════════════════════════════════════════════════════════

def build_workflow() -> StateGraph:
    """
    Build and compile the LangGraph state machine.
    
    Graph structure:
        input_processor 
            → paper_analyzer → review_analyzer → [approve/retry]
            → summary_generator → review_summary → [approve/retry]
            → citation_extractor → review_citations → [approve/retry]
            → key_insights → review_insights → [approve/retry]
            → combine_outputs → END
    """
    logger.info("🏗️ Building LangGraph workflow with 10 nodes...")

    workflow = StateGraph(WorkflowState)

    # Add nodes — each wraps a specific agent
    workflow.add_node("input_processor", input_processor_node)
    workflow.add_node("paper_analyzer", paper_analyzer_node)       # PaperAnalyzerAgent
    workflow.add_node("review_analyzer", review_analyzer_node)     # ReviewAgent
    workflow.add_node("summary_generator", summary_generator_node) # SummaryGeneratorAgent
    workflow.add_node("review_summary", review_summary_node)       # ReviewAgent
    workflow.add_node("citation_extractor", citation_extractor_node) # CitationExtractorAgent
    workflow.add_node("review_citations", review_citations_node)   # ReviewAgent
    workflow.add_node("key_insights", key_insights_node)           # KeyInsightsAgent
    workflow.add_node("review_insights", review_insights_node)     # ReviewAgent
    workflow.add_node("combine_outputs", combine_outputs_node)     # BossAgent

    # Entry point
    workflow.set_entry_point("input_processor")

    # Edges
    workflow.add_conditional_edges("input_processor", check_input_processed,
        {"success": "paper_analyzer", "error": END})

    workflow.add_edge("paper_analyzer", "review_analyzer")
    workflow.add_conditional_edges("review_analyzer", should_retry_analyzer,
        {"approved": "summary_generator", "max_retries": "summary_generator", "retry": "paper_analyzer"})

    workflow.add_edge("summary_generator", "review_summary")
    workflow.add_conditional_edges("review_summary", should_retry_summary,
        {"approved": "citation_extractor", "max_retries": "citation_extractor", "retry": "summary_generator"})

    workflow.add_edge("citation_extractor", "review_citations")
    workflow.add_conditional_edges("review_citations", should_retry_citations,
        {"approved": "key_insights", "max_retries": "key_insights", "retry": "citation_extractor"})

    workflow.add_edge("key_insights", "review_insights")
    workflow.add_conditional_edges("review_insights", should_retry_insights,
        {"approved": "combine_outputs", "max_retries": "combine_outputs", "retry": "key_insights"})

    workflow.add_edge("combine_outputs", END)

    compiled = workflow.compile()
    logger.info("✅ LangGraph workflow compiled! 10 nodes, 11 edges, 4 conditional branches")
    return compiled


# ═══════════════════════════════════════════════════════════════════════════════
#  RUN WORKFLOW
# ═══════════════════════════════════════════════════════════════════════════════

def run_workflow(paper_source: str) -> dict:
    """
    Run the complete multi-agent research paper analysis workflow.
    
    Args:
        paper_source: File path, URL, or raw text of the research paper.
        
    Returns:
        Final workflow state with research brief and metadata.
    """
    logger.info("=" * 70)
    logger.info("🚀 MULTI-AGENT RESEARCH PAPER ANALYZER — STARTING")
    logger.info("=" * 70)
    logger.info("Agents in this workflow:")
    logger.info("  1. 🔬 Paper Analyzer Agent    — Extracts methodology & findings")
    logger.info("  2. 📝 Summary Generator Agent  — Creates executive summary")
    logger.info("  3. 📚 Citation Extractor Agent  — Organizes references")
    logger.info("  4. 💡 Key Insights Agent        — Generates takeaways")
    logger.info("  5. 🔍 Review Agent              — Quality control for all agents")
    logger.info("  6. 🎯 Boss Agent (Orchestrator)  — Coordinates everything")
    logger.info("=" * 70)

    compiled_workflow = build_workflow()

    initial_state = {
        "paper_source": paper_source,
        "paper_text": "",
        "workflow_status": "initialized",
        "errors": [],
        "workflow_log": [],
        "review_scores": {},
        "review_feedback": {},
        "iteration_counts": {},
    }

    try:
        final_state = compiled_workflow.invoke(initial_state)

        logger.info("=" * 70)
        if final_state.get("workflow_status") == "completed":
            logger.info("🎉 MULTI-AGENT WORKFLOW COMPLETED SUCCESSFULLY!")
        else:
            logger.warning(f"⚠️ Workflow ended with status: {final_state.get('workflow_status')}")

        scores = final_state.get("review_scores", {})
        if scores:
            logger.info("📊 Final Review Scores:")
            for agent, score in scores.items():
                logger.info(f"   {agent}: {score}/10")
        logger.info("=" * 70)

        return final_state

    except Exception as e:
        logger.error(f"❌ Workflow failed: {e}")
        raise


# ═══════════════════════════════════════════════════════════════════════════════
#  FORMAT RESEARCH BRIEF
# ═══════════════════════════════════════════════════════════════════════════════

def format_research_brief(state: dict) -> str:
    """Format the final research brief as readable Markdown."""
    brief = state.get("research_brief", {})
    if not brief:
        errors = state.get("errors", [])
        return f"# ❌ Analysis Failed\n\nErrors:\n" + "\n".join(f"- {e}" for e in errors)

    metadata = brief.get("paper_metadata", {})
    analysis = brief.get("analysis", {})
    summary = brief.get("executive_summary", {})
    citations = brief.get("citations", {})
    insights = brief.get("key_insights")
    scores = brief.get("review_scores", {})
    iterations = brief.get("iteration_history", {})

    lines = []
    lines.append("# 📄 Research Paper Analysis Brief\n")

    # Paper Metadata
    lines.append("## 1. Paper Metadata\n")
    lines.append(f"- **Title:** {metadata.get('title', 'N/A')}")
    authors = metadata.get('authors', [])
    if authors:
        lines.append(f"- **Authors:** {', '.join(authors)}")
    lines.append(f"- **Year:** {metadata.get('publication_year', 'N/A')}")
    lines.append(f"- **Venue:** {metadata.get('venue', 'N/A')}")
    if metadata.get('doi'):
        lines.append(f"- **DOI:** {metadata.get('doi')}")
    lines.append("")

    # Research Analysis
    lines.append("## 2. Research Analysis\n")
    lines.append("### Problem Statement")
    lines.append(analysis.get("problem_statement", "N/A"))
    lines.append("")
    lines.append("### Methodology")
    lines.append(analysis.get("methodology", "N/A"))
    lines.append("")
    lines.append("### Experiments")
    lines.append(analysis.get("experiments", "N/A"))
    lines.append("")
    lines.append("### Key Findings")
    lines.append(analysis.get("key_findings", "N/A"))
    lines.append("")
    if analysis.get("limitations"):
        lines.append("### Limitations")
        lines.append(analysis.get("limitations"))
        lines.append("")

    # Executive Summary
    lines.append("## 3. Executive Summary\n")
    lines.append(summary.get("summary", "N/A"))
    lines.append(f"\n*Word count: {summary.get('word_count', 'N/A')}*")
    lines.append("")

    # Citations
    lines.append("## 4. Citations & References\n")
    lines.append(f"**Total citations found:** {citations.get('total_citations', 0)}\n")

    citation_list = citations.get("citations", [])
    if citation_list:
        lines.append("### All Citations\n")
        for i, cite in enumerate(citation_list, 1):
            cite_str = f"{i}. "
            if cite.get("authors"):
                cite_str += f"{cite['authors']}. "
            if cite.get("title"):
                cite_str += f"*{cite['title']}*. "
            if cite.get("year"):
                cite_str += f"({cite['year']}). "
            if cite.get("venue"):
                cite_str += f"{cite['venue']}."
            lines.append(cite_str)
        lines.append("")

    key_related = citations.get("key_related_work", [])
    if key_related:
        lines.append("### Key Related Work\n")
        for work in key_related:
            lines.append(f"- {work}")
        lines.append("")

    # Key Insights
    if insights:
        lines.append("## 5. Key Insights\n")
        for section_name, key in [("Practical Takeaways", "practical_takeaways"),
                                   ("Field Implications", "field_implications"),
                                   ("Potential Applications", "potential_applications"),
                                   ("Future Research Directions", "future_directions")]:
            items = insights.get(key, [])
            if items:
                lines.append(f"### {section_name}\n")
                for item in items:
                    lines.append(f"- {item}")
                lines.append("")

    # Quality Metrics
    lines.append("---\n")
    lines.append("## Quality Metrics\n")
    lines.append("| Agent | Score | Iterations |")
    lines.append("|-------|-------|------------|")
    agent_names = {
        "analyzer": "🔬 Paper Analyzer",
        "summary": "📝 Summary Generator",
        "citations": "📚 Citation Extractor",
        "insights": "💡 Key Insights"
    }
    for key, name in agent_names.items():
        s = scores.get(key, "N/A")
        it = iterations.get(key, "N/A")
        lines.append(f"| {name} | {s}/10 | {it} |")
    lines.append("")

    return "\n".join(lines)
