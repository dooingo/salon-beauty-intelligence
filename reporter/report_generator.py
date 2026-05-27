"""
report_generator.py — Terminal report for the Salon & Beauty Intelligence Platform.
"""

from collections import Counter

_W = 68

def _wrap(text: str, indent: str = "    ", width: int = _W - 6) -> str:
    if not text:
        return ""
    words = text.split()
    lines, buf = [], []
    for word in words:
        buf.append(word)
        if len(" ".join(buf)) > width:
            lines.append(indent + " ".join(buf[:-1]))
            buf = [word]
    if buf:
        lines.append(indent + " ".join(buf))
    return "\n".join(lines)


def print_report(articles: list[dict], summary: str, industry: str) -> None:
    bar = "=" * _W

    print(f"\n{bar}")
    print(f"  SALON & BEAUTY INDUSTRY INTELLIGENCE")
    print(f"  Focus: {industry.upper()}")
    print(bar)

    counts = Counter(a.get("category", "Other") for a in articles)
    print("\nTREND BREAKDOWN BY CATEGORY")
    print("-" * _W)
    for cat, n in counts.most_common():
        print(f"  {cat:<35} {'█' * n} ({n})")

    print(f"\nTOP INSIGHTS (by importance)")
    print("-" * _W)

    top = sorted(articles, key=lambda a: a.get("importance", 0), reverse=True)[:6]
    for a in top:
        imp = a.get("importance", 0)
        print(f"\n  {'★' * imp}{'☆' * (5 - imp)}  [{a.get('category', '')}]")
        print(f"  {a.get('title', '')[:70]}")

        for label, key in [
            ("Key Trend",          "key_trend"),
            ("What's Happening",   "what_is_happening"),
            ("Why It Matters",     "why_it_matters"),
            ("Business Impact",    "business_impact"),
            ("Action for Owners",  "actionable_insight"),
        ]:
            val = a.get(key, "")
            if val:
                print(f"\n  {label}:")
                print(_wrap(val))

        companies = a.get("companies_mentioned", "")
        if companies:
            print(f"\n  Mentioned: {companies.replace('|', ', ')}")

    print(f"\n{bar}")
    print("  EXECUTIVE BRIEFING FOR SALON OWNERS")
    print(bar)
    for para in summary.split("\n"):
        if not para.strip():
            print()
            continue
        print(_wrap(para, indent="  ", width=_W - 4))

    print(f"\n{bar}\n")
