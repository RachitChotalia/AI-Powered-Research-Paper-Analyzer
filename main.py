"""
CLI entry point for the Research Paper Analyzer.

Usage:
    python main.py <paper_source>
    python main.py paper.pdf
    python main.py https://arxiv.org/pdf/2301.00234.pdf
    python main.py --output brief.md paper.pdf
"""

import sys
import os
import json
import argparse
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import setup_logging
from src.pdf_processor import process_paper
from src.agents import BossAgent
from src.workflow import format_research_brief


def main():
    """Main CLI entry point — uses BossAgent to orchestrate the multi-agent system."""
    parser = argparse.ArgumentParser(
        description="🔬 AI-Powered Research Paper Analyzer — Multi-Agent System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py paper.pdf
  python main.py https://arxiv.org/pdf/2301.00234.pdf
  python main.py --output results.md paper.pdf
  python main.py --json paper.pdf
        """
    )
    parser.add_argument("source", help="Path to PDF, URL, or text file")
    parser.add_argument("--output", "-o", default=None, help="Save brief to file")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    logger = setup_logging()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    print("\n" + "=" * 70)
    print("🔬 AI-Powered Research Paper Analyzer")
    print("   Multi-Agent System: 6 Specialized AI Agents")
    print("=" * 70)
    print()
    print("  🎯 Boss Agent         → Orchestrates workflow")
    print("  🔬 Paper Analyzer     → Extracts methodology & findings")
    print("  📝 Summary Generator  → Creates executive summary")
    print("  📚 Citation Extractor → Organizes references")
    print("  💡 Key Insights       → Generates takeaways")
    print("  🔍 Review Agent       → Quality control & scoring")
    print()
    print("=" * 70 + "\n")

    try:
        # Step 1: Process the paper
        print("📥 Processing paper input...")
        paper_text, source_desc = process_paper(args.source)
        print(f"📄 Paper loaded: {source_desc} ({len(paper_text):,} chars)\n")

        # Step 2: Initialize Boss Agent (which initializes all sub-agents)
        boss = BossAgent()

        # Step 3: Boss Agent runs the full multi-agent workflow
        result = boss.run(paper_text)

        # Step 4: Format and output results
        if args.json:
            output = json.dumps(result.get("research_brief", {}), indent=2, default=str)
        else:
            output = format_research_brief(result)

        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(output)
            print(f"\n✅ Research brief saved to: {args.output}")
        else:
            print("\n" + output)

        # Print workflow log
        print("\n" + "=" * 70)
        print("📋 Agent Communication Log:")
        print("=" * 70)
        for event in result.get("workflow_log", []):
            print(f"  {event}")

        errors = result.get("errors", [])
        if errors:
            print("\n⚠️ Errors:")
            for err in errors:
                print(f"  {err}")

        print("\n" + "=" * 70)
        print("✅ Multi-agent analysis complete!")
        print("=" * 70 + "\n")

    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        logger.exception("Fatal error")
        sys.exit(1)


if __name__ == "__main__":
    main()
