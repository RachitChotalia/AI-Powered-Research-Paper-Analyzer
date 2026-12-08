"""
Pydantic models for structured agent outputs.
Ensures type-safe, validated responses from each agent.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


# ─── Paper Analyzer Agent Output ─────────────────────────────────────────────

class PaperMetadata(BaseModel):
    """Extracted metadata about the research paper."""
    title: str = Field(description="Title of the research paper")
    authors: List[str] = Field(default_factory=list, description="List of paper authors")
    publication_year: Optional[str] = Field(default=None, description="Year of publication")
    venue: Optional[str] = Field(default=None, description="Journal, conference, or venue")
    doi: Optional[str] = Field(default=None, description="DOI identifier if available")


class PaperAnalysis(BaseModel):
    """Structured output from the Paper Analyzer Agent."""
    metadata: PaperMetadata = Field(description="Paper metadata")
    problem_statement: str = Field(description="The research problem or question addressed")
    methodology: str = Field(description="Research methodology and approach used")
    experiments: str = Field(description="Key experiments or studies conducted")
    key_findings: str = Field(description="Main findings and results")
    limitations: Optional[str] = Field(default=None, description="Limitations mentioned by the authors")


# ─── Summary Generator Agent Output ──────────────────────────────────────────

class ExecutiveSummary(BaseModel):
    """Structured output from the Summary Generator Agent."""
    summary: str = Field(description="Executive summary of the paper (150-200 words)")
    word_count: int = Field(description="Word count of the summary")


# ─── Citation Extractor Agent Output ──────────────────────────────────────────

class Citation(BaseModel):
    """A single citation/reference extracted from the paper."""
    citation_id: Optional[str] = Field(default=None, description="Citation number or key")
    authors: str = Field(description="Author(s) of the cited work")
    title: str = Field(description="Title of the cited work")
    year: Optional[str] = Field(default=None, description="Year of publication")
    venue: Optional[str] = Field(default=None, description="Journal or conference")


class CitationExtraction(BaseModel):
    """Structured output from the Citation Extractor Agent."""
    total_citations: int = Field(description="Total number of citations found")
    citations: List[Citation] = Field(description="List of extracted citations")
    key_related_work: List[str] = Field(description="Most important related works mentioned")


# ─── Key Insights Agent Output ───────────────────────────────────────────────

class KeyInsights(BaseModel):
    """Structured output from the Key Insights Agent."""
    practical_takeaways: List[str] = Field(description="Actionable takeaways from the paper")
    field_implications: List[str] = Field(description="Implications for the research field")
    potential_applications: List[str] = Field(description="Potential real-world applications")
    future_directions: List[str] = Field(default_factory=list, description="Future research directions")


# ─── Review Agent Output ─────────────────────────────────────────────────────

class ReviewResult(BaseModel):
    """Structured output from the Review Agent."""
    score: int = Field(description="Quality score from 1 to 10", ge=1, le=10)
    is_approved: bool = Field(description="Whether the output meets quality threshold")
    feedback: str = Field(description="Detailed feedback and suggestions for improvement")
    strengths: List[str] = Field(default_factory=list, description="Strengths of the output")
    weaknesses: List[str] = Field(default_factory=list, description="Areas needing improvement")


# ─── Final Research Brief ────────────────────────────────────────────────────

class ResearchBrief(BaseModel):
    """The complete research brief combining all agent outputs."""
    paper_metadata: PaperMetadata = Field(description="Paper metadata")
    analysis: PaperAnalysis = Field(description="Detailed paper analysis")
    executive_summary: ExecutiveSummary = Field(description="Executive summary")
    citations: CitationExtraction = Field(description="Extracted citations")
    key_insights: Optional[KeyInsights] = Field(default=None, description="Key insights and takeaways")
    review_scores: Dict[str, int] = Field(default_factory=dict, description="Quality scores for each section")
    iteration_history: Dict[str, int] = Field(default_factory=dict, description="Number of iterations per agent")


# ─── LangGraph State ─────────────────────────────────────────────────────────

class AgentState(BaseModel):
    """State object that flows through the LangGraph workflow."""
    # Input
    paper_text: str = Field(default="", description="Raw text of the research paper")
    paper_source: str = Field(default="", description="Source of the paper (file path or URL)")

    # Agent outputs
    analysis: Optional[PaperAnalysis] = Field(default=None)
    summary: Optional[ExecutiveSummary] = Field(default=None)
    citations: Optional[CitationExtraction] = Field(default=None)
    insights: Optional[KeyInsights] = Field(default=None)

    # Review tracking
    review_scores: Dict[str, int] = Field(default_factory=dict)
    review_feedback: Dict[str, str] = Field(default_factory=dict)
    iteration_counts: Dict[str, int] = Field(default_factory=dict)

    # Workflow control
    current_agent: str = Field(default="", description="Currently active agent")
    workflow_status: str = Field(default="initialized", description="Current workflow status")
    errors: List[str] = Field(default_factory=list, description="Errors encountered during processing")
    workflow_log: List[str] = Field(default_factory=list, description="Log of workflow events")

    # Final output
    research_brief: Optional[ResearchBrief] = Field(default=None)
