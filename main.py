"""
main.py — Entry point for the Salon & Beauty Industry Intelligence Platform.

Usage:
    python main.py                     # full salon/beauty scan (default)
    python main.py "nail salons"       # focused sub-topic scan
    python main.py --no-save           # print only, no files written
"""

import sys
import argparse

from fetcher.news_fetcher      import fetch_articles
from processor.text_processor  import process_articles
from analyzer.trend_analyzer   import analyze_articles, generate_executive_summary
from storage.data_store        import save_results
from reporter.report_generator import print_report
import config


def main():
    parser = argparse.ArgumentParser(
        description=f"{config.PLATFORM_NAME} Industry Intelligence Platform"
    )
    parser.add_argument(
        "industry",
        nargs="?",
        default=None,
        help='Optional focused topic, e.g. "nail salons". Omit for full platform scan.',
    )
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    if not config.OPENAI_API_KEY:
        print("ERROR: OPENAI_API_KEY not set. Edit your .env file.")
        sys.exit(1)

    industry = args.industry or config.PLATFORM_NAME
    print(f"\n {config.PLATFORM_NAME} Industry Intelligence Platform")
    print(f" Scanning: {industry}")
    print("=" * 50)

    fetch_topic = None if args.industry is None else args.industry

    articles = fetch_articles(fetch_topic)
    if not articles:
        print("No articles found. Check your API keys or network connection.")
        sys.exit(1)

    articles = process_articles(articles)
    articles = analyze_articles(articles)

    print("\n[Analyzer] Generating executive briefing...")
    summary = generate_executive_summary(articles, industry)

    print_report(articles, summary, industry)

    if not args.no_save:
        paths = save_results(articles, summary, industry)
        print(f"\nFiles saved:")
        print(f"  Articles : {paths['csv']}")
        print(f"  Summary  : {paths['txt']}")


if __name__ == "__main__":
    main()
