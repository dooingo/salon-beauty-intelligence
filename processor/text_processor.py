"""
text_processor.py — Cleans raw article data before sending to OpenAI.

Steps:
  1. Merge title + description + content into one readable block
  2. Strip HTML tags
  3. Collapse whitespace
  4. Truncate to ARTICLE_MAX_CHARS to control token cost
"""

import re
from bs4 import BeautifulSoup
import config


def clean_text(text: str) -> str:
    """Strip HTML, fix whitespace, and remove junk characters."""
    if not text:
        return ""

    # Remove HTML tags
    text = BeautifulSoup(text, "lxml").get_text(separator=" ")

    # Collapse multiple spaces / newlines
    text = re.sub(r"\s+", " ", text).strip()

    # Remove leftover NewsAPI truncation marker like "[+1234 chars]"
    text = re.sub(r"\[\+\d+ chars\]", "", text).strip()

    return text


def build_article_text(article: dict) -> str:
    """
    Combine title, description, and content into a single clean string
    ready to be sent to OpenAI.
    """
    parts = [
        article.get("title", ""),
        article.get("description", ""),
        article.get("content", ""),
    ]

    combined = " | ".join(clean_text(p) for p in parts if p)

    # Truncate to keep API costs predictable
    return combined[: config.ARTICLE_MAX_CHARS]


def process_articles(articles: list[dict]) -> list[dict]:
    """
    Add a 'text' field to each article dict containing the cleaned,
    combined body text. Removes articles that end up empty.
    """
    processed = []
    for article in articles:
        text = build_article_text(article)
        if len(text) < 30:   # skip articles with almost no content
            continue
        article["text"] = text
        processed.append(article)

    print(f"[Processor] {len(processed)} articles after cleaning.")
    return processed
