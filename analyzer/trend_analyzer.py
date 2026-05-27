"""
trend_analyzer.py — GPT-powered analysis producing salon-industry structured insights.

Each article is analyzed into a 5-part format designed for salon business owners:
  key_trend         — the core trend, stated as a direct business observation
  what_is_happening — what is actually occurring in the market
  why_it_matters    — why this specifically matters for salon businesses
  business_impact   — concrete effect on revenue, costs, demand, or competition
  actionable_insight — specific steps a salon owner can take right now

Then a separate call generates a practical executive briefing across all articles.
"""

import json
from openai import OpenAI
import config

client = OpenAI(api_key=config.OPENAI_API_KEY)

# ── Per-article structured analysis ──────────────────────────────────────────

_ARTICLE_SYSTEM = (
    "You are a senior business analyst specializing in the salon and beauty industry, "
    "with deep expertise in hair salons, barbershops, nail salons, skincare services, "
    "salon operations, pricing strategy, consumer beauty behavior, and salon technology. "
    "You write for salon owners and beauty industry operators who need practical, "
    "specific business intelligence — not academic summaries."
)

_ARTICLE_PROMPT = """Analyze the article below and respond with a JSON object containing exactly these keys:

"key_trend"          : One sentence identifying the core trend as a direct business observation. Do NOT start with "The article..." — state the trend itself.
"what_is_happening"  : 2 sentences describing what is actually occurring in the salon/beauty market or in the broader economy that affects salons.
"why_it_matters"     : 2 sentences on why this specifically matters for salon owners, operators, or stylists — be concrete about which type of salon or service is affected.
"business_impact"    : 2 sentences covering the concrete effect on salon revenue, service pricing, labor costs, client demand, or competitive dynamics.
"actionable_insight" : 1-2 specific, practical steps a salon owner can take right now in response to this trend. Be specific — mention pricing tactics, service changes, technology, staffing, or marketing.
"category"           : The single best category from: {categories}
"importance"         : Integer 1–5. 1=minor note, 2=worth watching, 3=material business impact, 4=significant shift, 5=industry-transforming
"companies_mentioned": Pipe-separated company names explicitly referenced. Example: "Great Clips|Booksy|L'Oréal". Empty string if none.

Rules:
- Write as a practical business advisor speaking directly to a salon owner
- Every sentence must be immediately useful to someone running a salon
- Avoid corporate jargon and generic observations
- If the article is not directly relevant to salons, still extract the business implication (e.g., a labor market article still affects salon staffing costs)
- Respond ONLY with valid JSON — no markdown fences, no explanation outside the JSON

Article:
{text}
"""

def analyze_article(article: dict) -> dict:
    """Call GPT to produce a structured 5-part salon insight for one article."""
    prompt = _ARTICLE_PROMPT.format(
        categories=", ".join(config.TREND_CATEGORIES),
        text=article["text"],
    )

    try:
        response = client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": _ARTICLE_SYSTEM},
                {"role": "user",   "content": prompt},
            ],
            max_tokens=config.MAX_TOKENS,
            temperature=0.25,
        )
        raw = response.choices[0].message.content.strip()

        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        result = json.loads(raw)

        return {
            **article,
            "key_trend":         result.get("key_trend", ""),
            "what_is_happening": result.get("what_is_happening", ""),
            "why_it_matters":    result.get("why_it_matters", ""),
            "business_impact":   result.get("business_impact", ""),
            "actionable_insight":result.get("actionable_insight", ""),
            "category":          result.get("category", "Other"),
            "importance":        _clamp(result.get("importance", 3)),
            "companies_mentioned": result.get("companies_mentioned", ""),
        }

    except json.JSONDecodeError:
        print(f"[Analyzer] Non-JSON response for: {article['title'][:60]}\n  Raw: {raw[:200]}")
        return _fallback(article)
    except Exception as e:
        print(f"\n[Analyzer] *** API ERROR *** {type(e).__name__}: {e}\n")
        return _fallback(article)


def analyze_articles(articles: list[dict]) -> list[dict]:
    print("[Analyzer] Verifying OpenAI connection...")
    if not _verify_api_connection():
        import sys
        sys.exit(1)
    print("[Analyzer] Connection OK.\n")

    results = []
    failed  = 0
    for i, article in enumerate(articles, 1):
        print(f"[Analyzer] {i}/{len(articles)}: {article['title'][:65]}...")
        result = analyze_article(article)
        results.append(result)
        if not result.get("key_trend"):
            failed += 1

    if failed > 0:
        print(f"\n[Analyzer] Warning: {failed}/{len(articles)} articles failed analysis.")
    return results


# ── Executive briefing ────────────────────────────────────────────────────────

_SUMMARY_SYSTEM = (
    "You are a salon industry business consultant preparing an intelligence briefing "
    "for salon owners, beauty industry operators, and investors in the salon sector."
)

_SUMMARY_PROMPT = """You have {n} structured trend analyses from recent salon and beauty industry coverage.

Write a 4–6 paragraph executive briefing that:
1. Opens with the 2–3 most critical developments affecting salon businesses right now — be specific about the type of salon (hair, nail, spa, barbershop) where relevant
2. Analyzes structural themes around consumer spending behavior, pricing pressure, and labor dynamics
3. Covers technology adoption trends changing how salons operate, book clients, and market services
4. Identifies the clearest revenue opportunities and business risks for salon owners
5. Closes with a 2–3 sentence practical outlook on where salon industry is heading in the next 6–12 months

Tone: Direct, practical, written for a smart salon owner who is short on time.
Cite specific companies, platforms, or trends by name when relevant.
Write in tight professional paragraphs — no bullet points, no headers.

Trend Analyses (sorted by importance):
{insights}
"""

def generate_executive_summary(articles: list[dict], industry: str) -> str:
    top = sorted(articles, key=lambda a: a.get("importance", 0), reverse=True)[:15]

    formatted = []
    for a in top:
        if not a.get("key_trend"):
            continue
        block = (
            f"[{a['category']} | {a['importance']}/5]\n"
            f"Trend: {a['key_trend']}\n"
            f"What's Happening: {a.get('what_is_happening', '')}\n"
            f"Business Impact: {a.get('business_impact', '')}"
        )
        formatted.append(block)

    if not formatted:
        return "Insufficient data to generate a summary."

    prompt = _SUMMARY_PROMPT.format(n=len(formatted), insights="\n\n".join(formatted))

    try:
        response = client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": _SUMMARY_SYSTEM},
                {"role": "user",   "content": prompt},
            ],
            max_tokens=1400,
            temperature=0.4,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[Analyzer] Summary error: {e}")
        return "Could not generate executive summary."


# ── Helpers ───────────────────────────────────────────────────────────────────

def _clamp(val) -> int:
    try:
        return max(1, min(5, int(val)))
    except (TypeError, ValueError):
        return 3

def _fallback(article: dict) -> dict:
    return {
        **article,
        "key_trend": "", "what_is_happening": "", "why_it_matters": "",
        "business_impact": "", "actionable_insight": "",
        "category": "Other", "importance": 1, "companies_mentioned": "",
    }

def _verify_api_connection() -> bool:
    try:
        client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=5,
        )
        return True
    except Exception as e:
        error_type = type(e).__name__
        print(f"\n{'='*60}")
        print(f"  OPENAI API ERROR — analysis cannot proceed")
        print(f"{'='*60}")
        print(f"  Error : {error_type}")
        print(f"  Detail: {e}")
        print()
        if "AuthenticationError" in error_type or "auth" in str(e).lower():
            print("  Fix: Check OPENAI_API_KEY in your .env file (must start with 'sk-')")
        elif "RateLimitError" in error_type or "quota" in str(e).lower():
            print("  Fix: Add billing credits at platform.openai.com/settings/billing")
        elif "APIConnectionError" in error_type:
            print("  Fix: Check your internet connection.")
        print(f"{'='*60}\n")
        return False
