"""
Multi-Agent System for Research Paper Analysis.

Each agent is a self-contained class with its own:
- Role & identity
- System prompt
- LLM instance  
- Processing logic
- Error handling

Agents:
1. BossAgent         — Orchestrates the entire workflow
2. PaperAnalyzerAgent — Extracts methodology, findings, metadata
3. SummaryGeneratorAgent — Creates executive summary
4. CitationExtractorAgent — Extracts and organizes references
5. KeyInsightsAgent   — Generates actionable takeaways
6. ReviewAgent        — Quality control, scoring, feedback
"""

import json
import re
import time
import logging
from typing import Optional, Dict, Any, List
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import (
    OPENAI_API_KEY, LLM_MODEL, LLM_TEMPERATURE,
    LLM_MAX_TOKENS, REVIEW_TEMPERATURE, QUALITY_THRESHOLD, MAX_RETRIES
)
from src.models import (
    PaperAnalysis, ExecutiveSummary, CitationExtraction,
    KeyInsights, ReviewResult, PaperMetadata
)

logger = logging.getLogger("research_analyzer.agents")


# ═══════════════════════════════════════════════════════════════════════════════
#  BASE AGENT CLASS
# ═══════════════════════════════════════════════════════════════════════════════

class BaseAgent(ABC):
    """
    Abstract base class for all agents.
    Each agent has its own identity, LLM instance, and processing logic.
    """

    def __init__(self, name: str, role: str, temperature: float = LLM_TEMPERATURE):
        self.name = name
        self.role = role
        self.temperature = temperature
        self.logger = logging.getLogger(f"research_analyzer.{name}")
        self.llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=temperature,
            max_tokens=LLM_MAX_TOKENS,
            api_key=OPENAI_API_KEY,
            model_kwargs={"response_format": {"type": "json_object"}},
        )
        self.logger.info(f"🤖 Agent initialized: {self.name} | Role: {self.role}")

    def _call_llm(self, system_prompt: str, user_prompt: str, max_retries: int = 3) -> str:
        """
        Call the LLM with system + user messages and retry on failure.
        Each agent sends messages through its own LLM instance.
        """
        last_error = None
        for attempt in range(max_retries):
            try:
                self.logger.info(f"📡 {self.name}: Calling LLM (attempt {attempt + 1})...")
                messages = [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ]
                response = self.llm.invoke(messages)
                self.logger.info(f"✅ {self.name}: LLM response received ({len(response.content)} chars)")
                return response.content
            except Exception as e:
                last_error = e
                self.logger.warning(
                    f"⚠️ {self.name}: LLM call failed (attempt {attempt + 1}/{max_retries}): {e}"
                )
                if attempt < max_retries - 1:
                    wait = 2 ** attempt
                    self.logger.info(f"⏳ {self.name}: Retrying in {wait}s...")
                    time.sleep(wait)

        raise Exception(f"{self.name}: LLM call failed after {max_retries} attempts: {last_error}")

    def _parse_json(self, text: str) -> Dict[str, Any]:
        """Safely parse JSON from LLM response with fallback strategies."""
        # Direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try extracting from markdown code blocks
        match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # Try finding JSON object
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        raise ValueError(f"{self.name}: Could not parse JSON: {text[:300]}...")

    @abstractmethod
    def execute(self, **kwargs) -> Any:
        """Execute the agent's primary task. Must be implemented by subclasses."""
        pass


# ═══════════════════════════════════════════════════════════════════════════════
#  AGENT 1: PAPER ANALYZER AGENT
# ═══════════════════════════════════════════════════════════════════════════════

class PaperAnalyzerAgent(BaseAgent):
    """
    Specialized agent for analyzing research papers.
    Extracts methodology, key findings, metadata, and research structure.
    """

    SYSTEM_PROMPT = """You are the Paper Analyzer Agent — a specialist at reading and dissecting academic research papers. 

Your identity: You are part of a multi-agent research analysis team. Your specific role is to extract structured, factual information from research papers. Other agents in the team will use YOUR output to generate summaries, insights, and citations.

Your responsibilities:
1. Extract paper metadata (title, authors, year, venue)
2. Identify the core research problem or question
3. Detail the methodology and approach
4. Describe key experiments or studies
5. Summarize the main findings and results
6. Note any limitations mentioned by the authors

Rules:
- Be precise and factual — ONLY extract information from the paper
- If a field is not stated, write "Not explicitly stated"
- Preserve technical terminology accurately
- Focus on WHAT the paper says, not your opinions"""

    def __init__(self):
        super().__init__(
            name="PaperAnalyzerAgent",
            role="Extracts research methodology, hypothesis, experiments, and key findings",
            temperature=0.2  # Low temperature for factual extraction
        )

    def execute(self, paper_text: str, feedback: Optional[str] = None, 
                previous_score: Optional[int] = None) -> PaperAnalysis:
        """
        Analyze a research paper and extract structured information.
        
        Args:
            paper_text: Full text of the research paper
            feedback: Optional feedback from Review Agent for retry
            previous_score: Optional score from previous review
            
        Returns:
            PaperAnalysis with extracted metadata, methodology, findings etc.
        """
        self.logger.info(f"🔬 {self.name}: Starting paper analysis...")

        if feedback and previous_score:
            user_prompt = f"""You previously analyzed this paper and received a score of {previous_score}/10.

REVIEW FEEDBACK TO ADDRESS:
{feedback}

Please re-analyze the paper and improve based on this feedback.

RESEARCH PAPER TEXT:
{paper_text}

Respond with a JSON object:
{{
    "metadata": {{
        "title": "...", "authors": ["..."], "publication_year": "YYYY or null",
        "venue": "... or null", "doi": "... or null"
    }},
    "problem_statement": "...",
    "methodology": "...",
    "experiments": "...",
    "key_findings": "...",
    "limitations": "... or null"
}}"""
        else:
            user_prompt = f"""Analyze the following research paper and extract structured information.

RESEARCH PAPER TEXT:
{paper_text}

Respond with a JSON object:
{{
    "metadata": {{
        "title": "...", "authors": ["..."], "publication_year": "YYYY or null",
        "venue": "... or null", "doi": "... or null"
    }},
    "problem_statement": "Clear description of the research problem...",
    "methodology": "Detailed description of the methodology...",
    "experiments": "Description of experiments/studies...",
    "key_findings": "Main findings and results...",
    "limitations": "Limitations noted by authors, or null"
}}"""

        response = self._call_llm(self.SYSTEM_PROMPT, user_prompt)
        data = self._parse_json(response)
        analysis = PaperAnalysis(**data)

        self.logger.info(f"✅ {self.name}: Analysis complete — Title: '{analysis.metadata.title}'")
        return analysis


# ═══════════════════════════════════════════════════════════════════════════════
#  AGENT 2: SUMMARY GENERATOR AGENT
# ═══════════════════════════════════════════════════════════════════════════════

class SummaryGeneratorAgent(BaseAgent):
    """
    Specialized agent for creating executive summaries.
    Takes the paper analysis and original text to produce a 150-200 word summary.
    """

    SYSTEM_PROMPT = """You are the Summary Generator Agent — a specialist at distilling complex research into clear, concise summaries.

Your identity: You are part of a multi-agent research analysis team. The Paper Analyzer Agent has already extracted the key information. Your job is to transform that analysis into a readable 150-200 word executive summary.

Your responsibilities:
1. Write a clear executive summary (150-200 words)
2. Cover the problem, approach, and results
3. Make it accessible while maintaining technical accuracy

Guidelines:
- Start with the research problem/motivation
- Describe the approach in 1-2 sentences
- Highlight the most important findings
- End with significance or impact
- Stay within 150-200 words strictly"""

    def __init__(self):
        super().__init__(
            name="SummaryGeneratorAgent",
            role="Creates clear executive summaries (150-200 words)",
            temperature=0.4  # Slightly creative for good writing
        )

    def execute(self, paper_text: str, analysis: PaperAnalysis,
                feedback: Optional[str] = None, 
                previous_score: Optional[int] = None) -> ExecutiveSummary:
        """
        Generate an executive summary from the paper analysis.
        
        Args:
            paper_text: Original paper text (for reference)
            analysis: Structured analysis from PaperAnalyzerAgent
            feedback: Optional feedback from ReviewAgent for retry
            previous_score: Optional score from previous review
            
        Returns:
            ExecutiveSummary with summary text and word count
        """
        self.logger.info(f"📝 {self.name}: Generating executive summary...")
        analysis_str = analysis.model_dump_json(indent=2)

        if feedback and previous_score:
            user_prompt = f"""Your previous summary scored {previous_score}/10.

FEEDBACK TO ADDRESS:
{feedback}

Re-write the executive summary addressing this feedback. Keep it 150-200 words.

PAPER ANALYSIS (from Paper Analyzer Agent):
{analysis_str}

PAPER TEXT (first 20000 chars for reference):
{paper_text[:20000]}

Respond with JSON: {{"summary": "...", "word_count": <number>}}"""
        else:
            user_prompt = f"""Create an executive summary (150-200 words) for this research paper.

PAPER ANALYSIS (from Paper Analyzer Agent):
{analysis_str}

PAPER TEXT (first 20000 chars for reference):
{paper_text[:20000]}

Respond with JSON: {{"summary": "...", "word_count": <number>}}"""

        response = self._call_llm(self.SYSTEM_PROMPT, user_prompt)
        data = self._parse_json(response)
        summary = ExecutiveSummary(**data)

        self.logger.info(f"✅ {self.name}: Summary generated — {summary.word_count} words")
        return summary


# ═══════════════════════════════════════════════════════════════════════════════
#  AGENT 3: CITATION EXTRACTOR AGENT
# ═══════════════════════════════════════════════════════════════════════════════

class CitationExtractorAgent(BaseAgent):
    """
    Specialized agent for extracting and organizing citations.
    Identifies all references, in-text citations, and key related work.
    """

    SYSTEM_PROMPT = """You are the Citation Extractor Agent — a specialist at identifying and organizing academic citations and references.

Your identity: You are part of a multi-agent research analysis team. Your specific job is to find every citation and reference in the paper and organize them clearly.

Your responsibilities:
1. Extract ALL citations/references from the paper
2. For each citation: identify authors, title, year, venue
3. Count the total number of citations
4. Identify the 5-10 most important related works

Guidelines:
- Check the References/Bibliography section first
- Also scan for in-text citations like [1], (Smith et al., 2020)
- If full details aren't available, extract what you can
- Be thorough — capture every reference you can find"""

    def __init__(self):
        super().__init__(
            name="CitationExtractorAgent",
            role="Identifies and organizes all citations, references, and key related papers",
            temperature=0.1  # Very low for precise extraction
        )

    def execute(self, paper_text: str, feedback: Optional[str] = None,
                previous_score: Optional[int] = None) -> CitationExtraction:
        """
        Extract and organize all citations from the paper.
        
        Optimized: sends first 5000 chars (for context) + last 20000 chars
        (where references/bibliography section lives) to speed up extraction.
        """
        self.logger.info(f"📚 {self.name}: Extracting citations...")

        # Optimization: references are at the END of papers.
        # Send first 5k chars (intro/context) + last 20k chars (references)
        if len(paper_text) > 25000:
            citation_text = (paper_text[:5000] 
                           + "\n\n[... middle of paper truncated for speed ...]\n\n" 
                           + paper_text[-20000:])
        else:
            citation_text = paper_text

        if feedback and previous_score:
            user_prompt = f"""Your previous citation extraction scored {previous_score}/10.

FEEDBACK TO ADDRESS:
{feedback}

Re-extract citations addressing the feedback.

PAPER TEXT:
{citation_text}

Respond with JSON:
{{
    "total_citations": <number>,
    "citations": [{{"citation_id": "...", "authors": "...", "title": "...", "year": "...", "venue": "..."}}],
    "key_related_work": ["Description of important related work..."]
}}"""
        else:
            user_prompt = f"""Extract all citations and references from this research paper.

PAPER TEXT:
{citation_text}

Respond with JSON:
{{
    "total_citations": <number>,
    "citations": [
        {{"citation_id": "1 or null", "authors": "...", "title": "...", "year": "YYYY or null", "venue": "... or null"}}
    ],
    "key_related_work": [
        "Brief description of important related work 1",
        "Brief description of important related work 2"
    ]
}}"""

        response = self._call_llm(self.SYSTEM_PROMPT, user_prompt)
        data = self._parse_json(response)
        citations = CitationExtraction(**data)

        self.logger.info(f"✅ {self.name}: Found {citations.total_citations} citations")
        return citations


# ═══════════════════════════════════════════════════════════════════════════════
#  AGENT 4: KEY INSIGHTS AGENT (Bonus)
# ═══════════════════════════════════════════════════════════════════════════════

class KeyInsightsAgent(BaseAgent):
    """
    Specialized agent for generating actionable insights and takeaways.
    Analyzes the paper's findings for practical implications.
    """

    SYSTEM_PROMPT = """You are the Key Insights Agent — a specialist at identifying practical takeaways and implications from research papers.

Your identity: You are part of a multi-agent research analysis team. The Paper Analyzer has already extracted the core findings. Your job is to think deeply about what these findings MEAN for practitioners and the field.

Your responsibilities:
1. Identify practical takeaways practitioners can act on
2. Assess implications for the broader research field
3. Suggest potential real-world applications
4. Note future research directions

Guidelines:
- Be specific and actionable, not vague
- Connect findings to practical applications
- Consider both short-term and long-term implications
- Provide 3-5 items per category"""

    def __init__(self):
        super().__init__(
            name="KeyInsightsAgent",
            role="Generates actionable takeaways, field implications, and applications",
            temperature=0.5  # Slightly higher for creative insights
        )

    def execute(self, paper_text: str, analysis: PaperAnalysis,
                feedback: Optional[str] = None,
                previous_score: Optional[int] = None) -> KeyInsights:
        """
        Generate key insights and actionable takeaways.
        
        Args:
            paper_text: Original paper text (for reference)
            analysis: Structured analysis from PaperAnalyzerAgent
            feedback: Optional feedback from ReviewAgent for retry
            previous_score: Optional score from previous review
            
        Returns:
            KeyInsights with takeaways, implications, applications
        """
        self.logger.info(f"💡 {self.name}: Generating insights...")
        analysis_str = analysis.model_dump_json(indent=2)

        if feedback and previous_score:
            user_prompt = f"""Your previous insights scored {previous_score}/10.

FEEDBACK TO ADDRESS:
{feedback}

Re-generate insights addressing this feedback.

PAPER ANALYSIS (from Paper Analyzer Agent):
{analysis_str}

PAPER TEXT (first 20000 chars):
{paper_text[:20000]}

Respond with JSON:
{{"practical_takeaways": ["..."], "field_implications": ["..."], "potential_applications": ["..."], "future_directions": ["..."]}}"""
        else:
            user_prompt = f"""Generate key insights and takeaways from this research paper.

PAPER ANALYSIS (from Paper Analyzer Agent):
{analysis_str}

PAPER TEXT (first 20000 chars):
{paper_text[:20000]}

Respond with JSON:
{{
    "practical_takeaways": ["Specific actionable takeaway 1...", "..."],
    "field_implications": ["Impact on the field 1...", "..."],
    "potential_applications": ["Real-world application 1...", "..."],
    "future_directions": ["Future direction 1...", "..."]
}}"""

        response = self._call_llm(self.SYSTEM_PROMPT, user_prompt)
        data = self._parse_json(response)
        insights = KeyInsights(**data)

        self.logger.info(f"✅ {self.name}: Generated {len(insights.practical_takeaways)} takeaways")
        return insights


# ═══════════════════════════════════════════════════════════════════════════════
#  REVIEW AGENT (Quality Control)
# ═══════════════════════════════════════════════════════════════════════════════

class ReviewAgent(BaseAgent):
    """
    Quality control agent that reviews output from other agents.
    Scores each output (1-10), provides feedback, and decides approve/reject.
    """

    SYSTEM_PROMPT = """You are the Review Agent — the quality controller for a multi-agent research analysis team.

Your identity: You review the outputs of other agents (Paper Analyzer, Summary Generator, Citation Extractor, Key Insights) to ensure high quality before the outputs are included in the final research brief.

Your evaluation criteria:
1. Accuracy — Does the output correctly reflect the paper's content?
2. Completeness — Are all important aspects covered?
3. Clarity — Is the output clear and well-organized?
4. Relevance — Is the information useful and on-topic?
5. Factual Consistency — Does it match the source paper?

Scoring rules:
- Score 1-10 (7 or above = approved)
- Be specific about strengths and weaknesses
- If rejecting (score < 7), provide actionable improvement feedback
- Don't be unnecessarily harsh, but maintain standards"""

    def __init__(self):
        super().__init__(
            name="ReviewAgent",
            role="Quality control — reviews, scores, and provides feedback on agent outputs",
            temperature=REVIEW_TEMPERATURE  # Low for consistent reviews
        )

    def execute(self, agent_name: str, agent_output: str, 
                paper_text: str) -> ReviewResult:
        """
        Review another agent's output for quality.
        
        Args:
            agent_name: Name of the agent being reviewed
            agent_output: JSON string of the agent's output
            paper_text: Original paper text for verification
            
        Returns:
            ReviewResult with score, approval status, and feedback
        """
        self.logger.info(f"🔍 {self.name}: Reviewing {agent_name}'s output...")

        user_prompt = f"""Review the following output from the {agent_name}.

AGENT OUTPUT TO REVIEW:
{agent_output}

ORIGINAL PAPER TEXT (for verification, first 8000 chars):
{paper_text[:8000]}

Evaluate on accuracy, completeness, clarity, relevance, and factual consistency.
Score from 1-10 (7+ means approved).

Respond with JSON:
{{
    "score": <1-10>,
    "is_approved": <true if score >= 7>,
    "feedback": "Detailed feedback...",
    "strengths": ["Strength 1", "Strength 2"],
    "weaknesses": ["Weakness 1 (if any)"]
}}"""

        response = self._call_llm(self.SYSTEM_PROMPT, user_prompt)
        data = self._parse_json(response)
        review = ReviewResult(**data)

        status = "✅ APPROVED" if review.is_approved else "❌ REJECTED"
        self.logger.info(f"🔍 {self.name}: {agent_name} → {review.score}/10 [{status}]")
        return review


# ═══════════════════════════════════════════════════════════════════════════════
#  BOSS AGENT (Orchestrator)
# ═══════════════════════════════════════════════════════════════════════════════

class BossAgent:
    """
    The Boss Agent orchestrates the entire research analysis workflow.
    
    Responsibilities:
    - Delegates tasks to specialized sub-agents
    - Manages the review/iteration cycle for each agent
    - Monitors progress and handles failures
    - Combines all approved outputs into a final research brief
    
    This is NOT an LLM-based agent — it's a programmatic orchestrator
    that coordinates the LLM-powered sub-agents.
    """

    def __init__(self):
        self.name = "BossAgent"
        self.logger = logging.getLogger("research_analyzer.BossAgent")
        
        # Initialize all sub-agents
        self.logger.info("=" * 60)
        self.logger.info("🎯 Boss Agent: Initializing multi-agent team...")
        self.logger.info("=" * 60)
        
        self.paper_analyzer = PaperAnalyzerAgent()
        self.summary_generator = SummaryGeneratorAgent()
        self.citation_extractor = CitationExtractorAgent()
        self.key_insights = KeyInsightsAgent()
        self.reviewer = ReviewAgent()
        
        self.logger.info("✅ Boss Agent: All 6 agents initialized and ready!")
        self.logger.info(f"   🔬 {self.paper_analyzer.name} — {self.paper_analyzer.role}")
        self.logger.info(f"   📝 {self.summary_generator.name} — {self.summary_generator.role}")
        self.logger.info(f"   📚 {self.citation_extractor.name} — {self.citation_extractor.role}")
        self.logger.info(f"   💡 {self.key_insights.name} — {self.key_insights.role}")
        self.logger.info(f"   🔍 {self.reviewer.name} — {self.reviewer.role}")
        self.logger.info("=" * 60)

        # Tracking
        self.workflow_log: List[str] = []
        self.review_scores: Dict[str, int] = {}
        self.review_feedback: Dict[str, str] = {}
        self.iteration_counts: Dict[str, int] = {}

    def _log(self, message: str):
        """Add a message to the workflow log."""
        self.logger.info(message)
        self.workflow_log.append(message)

    def _run_with_review(self, agent_key: str, agent_name: str, 
                          run_fn, review_output_fn) -> Any:
        """
        Run an agent with the review/iteration cycle.
        
        This implements the core review loop:
        1. Agent produces output
        2. ReviewAgent evaluates it
        3. If score < threshold and retries left → retry with feedback
        4. If score >= threshold or max retries → approve and move on
        
        Args:
            agent_key: Key for tracking (e.g., "analyzer")
            agent_name: Display name of the agent
            run_fn: Callable that runs the agent (receives feedback, score)
            review_output_fn: Callable that formats output for review
            
        Returns:
            The agent's approved (or best-effort) output
        """
        self._log(f"🎯 Boss Agent: Delegating task to {agent_name}...")
        
        best_output = None
        best_score = 0

        for attempt in range(MAX_RETRIES + 1):
            self._log(f"   ↳ {agent_name}: Attempt {attempt + 1}/{MAX_RETRIES + 1}")
            
            try:
                # Get feedback from previous attempt (if any)
                feedback = self.review_feedback.get(agent_key) if attempt > 0 else None
                score = self.review_scores.get(agent_key) if attempt > 0 else None

                # Run the agent
                output = run_fn(feedback=feedback, previous_score=score)
                self.iteration_counts[agent_key] = attempt + 1

                # Send output to Review Agent for quality check
                self._log(f"   ↳ Boss Agent: Sending {agent_name}'s output to Review Agent...")
                output_json = review_output_fn(output)
                
                try:
                    review = self.reviewer.execute(agent_name, output_json, self._paper_text)
                except Exception as e:
                    # If review fails, auto-approve
                    self._log(f"   ⚠️ Review Agent failed for {agent_name}: {e}. Auto-approving.")
                    self.review_scores[agent_key] = 7
                    return output

                self.review_scores[agent_key] = review.score
                self.review_feedback[agent_key] = review.feedback

                # Track best output
                if review.score > best_score:
                    best_score = review.score
                    best_output = output

                if review.is_approved:
                    self._log(f"   ✅ {agent_name}: APPROVED (score: {review.score}/10)")
                    return output
                elif attempt < MAX_RETRIES:
                    self._log(
                        f"   🔄 {agent_name}: Score {review.score}/10 < {QUALITY_THRESHOLD}. "
                        f"Review Agent says: '{review.feedback[:100]}...'"
                    )
                    self._log(f"   ↳ Boss Agent: Asking {agent_name} to retry with feedback...")
                else:
                    self._log(
                        f"   ⚠️ {agent_name}: Max retries reached. "
                        f"Best score: {best_score}/10. Proceeding with best output."
                    )
                    return best_output

            except Exception as e:
                self._log(f"   ❌ {agent_name}: Error on attempt {attempt + 1}: {str(e)}")
                if attempt == MAX_RETRIES:
                    raise

        return best_output

    def run(self, paper_text: str) -> Dict[str, Any]:
        """
        Run the full multi-agent analysis workflow.
        
        Workflow:
        1. Boss delegates to PaperAnalyzerAgent → ReviewAgent reviews (sequential — must finish first)
        2. Boss delegates Summary, Citations, Insights agents IN PARALLEL → each reviewed
        3. Boss combines all approved outputs into final brief
        
        Parallelization: After Paper Analysis is approved, the remaining 3 agents
        run concurrently since they are independent of each other. This cuts
        total time by ~50%.
        
        Args:
            paper_text: Extracted text from the research paper
            
        Returns:
            Dictionary with research brief and workflow metadata
        """
        self._paper_text = paper_text
        self._log("🚀 Boss Agent: Starting research paper analysis workflow")
        self._log(f"   📄 Paper length: {len(paper_text):,} characters")

        # ── Step 1: Paper Analyzer Agent (SEQUENTIAL — others depend on it) ──
        self._log("")
        self._log("━" * 50)
        self._log("STEP 1: PAPER ANALYSIS (sequential)")
        self._log("━" * 50)

        analysis = self._run_with_review(
            agent_key="analyzer",
            agent_name="Paper Analyzer Agent",
            run_fn=lambda feedback=None, previous_score=None: 
                self.paper_analyzer.execute(paper_text, feedback, previous_score),
            review_output_fn=lambda output: output.model_dump_json(indent=2)
        )

        if not analysis:
            self._log("❌ Boss Agent: Paper analysis failed. Cannot continue.")
            return self._build_error_result("Paper analysis failed")

        # ── Step 2: Run Summary, Citations, Insights IN PARALLEL ─────────
        self._log("")
        self._log("━" * 50)
        self._log("STEP 2: PARALLEL EXECUTION — Summary + Citations + Insights")
        self._log("━" * 50)
        self._log("🎯 Boss Agent: Launching 3 agents in parallel for speed...")

        summary = None
        citations = None
        insights = None

        def _run_summary():
            return self._run_with_review(
                agent_key="summary",
                agent_name="Summary Generator Agent",
                run_fn=lambda feedback=None, previous_score=None:
                    self.summary_generator.execute(paper_text, analysis, feedback, previous_score),
                review_output_fn=lambda output: output.model_dump_json(indent=2)
            )

        def _run_citations():
            return self._run_with_review(
                agent_key="citations",
                agent_name="Citation Extractor Agent",
                run_fn=lambda feedback=None, previous_score=None:
                    self.citation_extractor.execute(paper_text, feedback, previous_score),
                review_output_fn=lambda output: output.model_dump_json(indent=2)
            )

        def _run_insights():
            return self._run_with_review(
                agent_key="insights",
                agent_name="Key Insights Agent",
                run_fn=lambda feedback=None, previous_score=None:
                    self.key_insights.execute(paper_text, analysis, feedback, previous_score),
                review_output_fn=lambda output: output.model_dump_json(indent=2)
            )

        with ThreadPoolExecutor(max_workers=3) as executor:
            future_summary = executor.submit(_run_summary)
            future_citations = executor.submit(_run_citations)
            future_insights = executor.submit(_run_insights)

            # Collect results as they complete
            for future in as_completed([future_summary, future_citations, future_insights]):
                try:
                    result = future.result()
                    if future == future_summary:
                        summary = result
                        self._log("   ✅ Summary Generator Agent finished (parallel)")
                    elif future == future_citations:
                        citations = result
                        self._log("   ✅ Citation Extractor Agent finished (parallel)")
                    elif future == future_insights:
                        insights = result
                        self._log("   ✅ Key Insights Agent finished (parallel)")
                except Exception as e:
                    self._log(f"   ❌ Parallel agent error: {e}")

        # ── Step 3: Boss Agent Combines All Outputs ───────────────────────
        self._log("")
        self._log("━" * 50)
        self._log("STEP 3: COMBINING OUTPUTS")
        self._log("━" * 50)
        self._log("🎯 Boss Agent: All agents completed. Combining outputs...")

        result = self._build_result(analysis, summary, citations, insights)
        
        self._log("")
        self._log("=" * 50)
        self._log("🎉 WORKFLOW COMPLETE!")
        self._log("=" * 50)
        self._log(f"   📊 Review Scores: {self.review_scores}")
        self._log(f"   🔄 Iterations: {self.iteration_counts}")

        return result

    def _build_result(self, analysis, summary, citations, insights) -> Dict[str, Any]:
        """Combine all agent outputs into the final result."""
        return {
            "research_brief": {
                "paper_metadata": analysis.metadata.model_dump() if analysis else {},
                "analysis": analysis.model_dump() if analysis else {},
                "executive_summary": summary.model_dump() if summary else {},
                "citations": citations.model_dump() if citations else {},
                "key_insights": insights.model_dump() if insights else None,
                "review_scores": dict(self.review_scores),
                "iteration_history": dict(self.iteration_counts),
            },
            "review_scores": dict(self.review_scores),
            "iteration_counts": dict(self.iteration_counts),
            "review_feedback": dict(self.review_feedback),
            "workflow_log": list(self.workflow_log),
            "workflow_status": "completed",
            "errors": [],
        }

    def _build_error_result(self, error_msg: str) -> Dict[str, Any]:
        """Build an error result."""
        return {
            "research_brief": None,
            "review_scores": dict(self.review_scores),
            "iteration_counts": dict(self.iteration_counts),
            "review_feedback": dict(self.review_feedback),
            "workflow_log": list(self.workflow_log),
            "workflow_status": "error",
            "errors": [error_msg],
        }
