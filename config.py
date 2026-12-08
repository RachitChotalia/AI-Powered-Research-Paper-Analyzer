"""
Configuration module for the Research Paper Analyzer.
Loads environment variables and defines global settings.
"""

import os
import logging
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ─── API Configuration ───────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found. Please set it in your .env file.")

# ─── Model Configuration ─────────────────────────────────────────────────────
LLM_MODEL = "gpt-4o-mini"          # Cost-effective model for analysis
LLM_TEMPERATURE = 0.3               # Low temperature for factual extraction
LLM_MAX_TOKENS = 4096               # Max tokens per response

# ─── Review Agent Configuration ──────────────────────────────────────────────
QUALITY_THRESHOLD = 7                # Minimum score (1-10) to approve output
MAX_RETRIES = 2                      # Max re-generation attempts per agent
REVIEW_TEMPERATURE = 0.2            # Lower temperature for consistent reviews

# ─── PDF Processing Configuration ────────────────────────────────────────────
MAX_PAPER_CHARS = 80000              # Max characters to process from a paper
CHUNK_SIZE = 12000                   # Characters per chunk for long papers

# ─── Logging Configuration ───────────────────────────────────────────────────
LOG_LEVEL = logging.INFO
LOG_FORMAT = "%(asctime)s | %(name)-25s | %(levelname)-8s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

def setup_logging():
    """Configure application-wide logging."""
    logging.basicConfig(
        level=LOG_LEVEL,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
    )
    # Suppress noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    return logging.getLogger("research_analyzer")

logger = setup_logging()
