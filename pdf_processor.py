"""
PDF Processing Module.
Extracts text from research paper PDFs with robust error handling.
Supports local files and URLs, handles multi-page papers,
and preserves document structure.
"""

import os
import re
import logging
import tempfile
import requests
from typing import Optional, Tuple

logger = logging.getLogger("research_analyzer.pdf_processor")


def normalize_paper_url(url: str) -> str:
    """
    Convert common academic paper page URLs to direct PDF download URLs.
    
    Supported conversions:
    - arXiv:  /abs/XXXX  →  /pdf/XXXX
    - arXiv:  /html/XXXX →  /pdf/XXXX
    """
    import re as _re

    original_url = url.strip()

    # arXiv: convert /abs/ or /html/ to /pdf/
    # e.g. https://arxiv.org/abs/2405.03952 → https://arxiv.org/pdf/2405.03952
    arxiv_match = _re.match(r'(https?://arxiv\.org/)(?:abs|html)/([\d.]+v?\d*)', original_url)
    if arxiv_match:
        pdf_url = f"{arxiv_match.group(1)}pdf/{arxiv_match.group(2)}"
        logger.info(f"🔗 Auto-converted arXiv URL: {original_url} → {pdf_url}")
        return pdf_url

    return original_url


def download_pdf_from_url(url: str) -> str:
    """
    Download a PDF from a URL and save to a temporary file.
    Auto-converts common academic URLs (arXiv /abs/) to PDF URLs.

    Args:
        url: URL pointing to a PDF file or academic paper page.

    Returns:
        Path to the downloaded temporary PDF file.

    Raises:
        ValueError: If the URL is invalid or download fails.
    """
    # Auto-convert common academic URLs to PDF URLs
    url = normalize_paper_url(url)

    logger.info(f"Downloading PDF from URL: {url}")
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        response = requests.get(url, headers=headers, timeout=60, stream=True)
        response.raise_for_status()

        # Check content type
        content_type = response.headers.get("Content-Type", "")
        if "pdf" not in content_type.lower() and not url.lower().endswith(".pdf"):
            logger.warning(f"Content-Type '{content_type}' may not be a PDF. Attempting anyway.")

        # Save to temporary file
        tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        for chunk in response.iter_content(chunk_size=8192):
            tmp_file.write(chunk)
        tmp_file.close()

        file_size = os.path.getsize(tmp_file.name)
        logger.info(f"PDF downloaded successfully ({file_size:,} bytes) → {tmp_file.name}")
        return tmp_file.name

    except requests.exceptions.RequestException as e:
        raise ValueError(f"Failed to download PDF from URL: {e}")


def extract_text_with_pdfplumber(pdf_path: str) -> str:
    """
    Extract text from a PDF using pdfplumber (primary method).
    Preserves layout structure better than PyPDF2.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Extracted text content.
    """
    try:
        import pdfplumber

        text_parts = []
        with pdfplumber.open(pdf_path) as pdf:
            logger.info(f"Processing {len(pdf.pages)} pages with pdfplumber...")
            for i, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(f"--- Page {i + 1} ---\n{page_text}")
                else:
                    logger.warning(f"Page {i + 1}: No text extracted (may be image-based)")

        full_text = "\n\n".join(text_parts)
        logger.info(f"pdfplumber extracted {len(full_text):,} characters from {len(text_parts)} pages")
        return full_text

    except ImportError:
        logger.warning("pdfplumber not installed. Falling back to PyPDF2.")
        return ""
    except Exception as e:
        logger.error(f"pdfplumber extraction failed: {e}")
        return ""


def extract_text_with_pypdf2(pdf_path: str) -> str:
    """
    Extract text from a PDF using PyPDF2 (fallback method).

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Extracted text content.
    """
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(pdf_path)
        text_parts = []

        logger.info(f"Processing {len(reader.pages)} pages with PyPDF2...")
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(f"--- Page {i + 1} ---\n{page_text}")

        full_text = "\n\n".join(text_parts)
        logger.info(f"PyPDF2 extracted {len(full_text):,} characters from {len(text_parts)} pages")
        return full_text

    except ImportError:
        logger.error("Neither pdfplumber nor PyPDF2 is installed!")
        return ""
    except Exception as e:
        logger.error(f"PyPDF2 extraction failed: {e}")
        return ""


def clean_extracted_text(text: str) -> str:
    """
    Clean and normalize extracted PDF text.
    Removes excessive whitespace, fixes common OCR artifacts,
    and normalizes line breaks.

    Args:
        text: Raw extracted text.

    Returns:
        Cleaned text.
    """
    if not text:
        return text

    # Remove excessive blank lines (keep max 2)
    text = re.sub(r'\n{4,}', '\n\n\n', text)

    # Fix common hyphenation issues (word- \\n continuation)
    text = re.sub(r'(\w)-\s*\n\s*(\w)', r'\1\2', text)

    # Normalize whitespace within lines
    text = re.sub(r'[ \t]+', ' ', text)

    # Remove page header/footer artifacts (common patterns)
    text = re.sub(r'\n\d+\s*\n', '\n', text)  # Lone page numbers

    # Strip leading/trailing whitespace from each line
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(lines)

    return text.strip()


def truncate_text(text: str, max_chars: int = 80000) -> str:
    """
    Truncate text to fit within context window limits.
    Tries to preserve complete sentences.

    Args:
        text: Text to truncate.
        max_chars: Maximum number of characters.

    Returns:
        Truncated text with a note if truncation occurred.
    """
    if len(text) <= max_chars:
        return text

    logger.warning(f"Paper text ({len(text):,} chars) exceeds limit ({max_chars:,}). Truncating...")

    # Find the last sentence boundary before the limit
    truncated = text[:max_chars]
    last_period = truncated.rfind('.')
    if last_period > max_chars * 0.8:  # Only use period if it's past 80% of content
        truncated = truncated[:last_period + 1]

    truncated += "\n\n[NOTE: Paper text was truncated due to length. Analysis covers the available portion.]"
    return truncated


def process_paper(source: str) -> Tuple[str, str]:
    """
    Main entry point for paper processing.
    Accepts a file path or URL, extracts and cleans text.

    Args:
        source: File path or URL to a research paper PDF,
                or raw text content.

    Returns:
        Tuple of (cleaned_text, source_description).

    Raises:
        ValueError: If the source cannot be processed.
    """
    logger.info(f"Processing paper from source: {source[:100]}...")

    # Check if source is raw text (not a file path or URL)
    is_url = source.strip().startswith(('http://', 'https://'))
    is_file = os.path.exists(source)
    if not is_url and not is_file:
        # It's raw text input — accept any length
        logger.info(f"Source is raw text input ({len(source):,} chars).")
        cleaned = clean_extracted_text(source)
        if not cleaned or len(cleaned.strip()) < 5:
            raise ValueError("Text input is too short. Please provide more paper content.")
        return truncate_text(cleaned), "Direct text input"

    pdf_path = None
    is_temp_file = False

    try:
        # Handle URL input
        if source.startswith(('http://', 'https://')):
            pdf_path = download_pdf_from_url(source)
            is_temp_file = True
            source_desc = f"URL: {source}"

        # Handle file path input
        elif os.path.isfile(source):
            pdf_path = source
            source_desc = f"File: {os.path.basename(source)}"

            # If it's a text file, read it directly
            if source.lower().endswith(('.txt', '.md')):
                with open(source, 'r', encoding='utf-8') as f:
                    text = f.read()
                cleaned = clean_extracted_text(text)
                return truncate_text(cleaned), source_desc
        else:
            raise ValueError(f"Source not found: '{source}'. Provide a valid file path, URL, or paste the paper text.")

        # Extract text from PDF
        if pdf_path:
            # Try pdfplumber first, fall back to PyPDF2
            text = extract_text_with_pdfplumber(pdf_path)
            if not text or len(text.strip()) < 10:
                logger.info("pdfplumber yielded insufficient text. Trying PyPDF2...")
                text = extract_text_with_pypdf2(pdf_path)

            if not text or len(text.strip()) < 10:
                raise ValueError(
                    "Could not extract meaningful text from the PDF. "
                    "The PDF may be image-based (scanned). "
                    "Please provide the paper text directly."
                )

            cleaned = clean_extracted_text(text)
            return truncate_text(cleaned), source_desc

    finally:
        # Clean up temporary files
        if is_temp_file and pdf_path and os.path.exists(pdf_path):
            try:
                os.unlink(pdf_path)
                logger.debug(f"Cleaned up temporary file: {pdf_path}")
            except OSError:
                pass

    raise ValueError("Unable to process the provided source.")
