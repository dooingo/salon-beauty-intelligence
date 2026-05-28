"""
competitor_intelligence.py
Competitor Intelligence module for the Salon Trend Intelligence platform.

Tracks five competitive dimensions for each registered competitor:
  • Google review count & rating growth
  • Instagram engagement rate & follower growth
  • Posting frequency (content velocity)
  • Service pricing vs our salon
  • Popular service identification

Produces three analysis layers:
  1. Trend comparison  — our signals vs competitor social/review trajectory
  2. Market positioning — price × engagement × rating bubble matrix
  3. Strategic gap analysis — price gaps, service gaps, engagement gaps

Collection modes
────────────────
  Google Places API  — requires GOOGLE_PLACES_API_KEY in .env
  Instagram          — reuses social_collectors.InstagramCollector
  CSV baseline       — auto-loaded from competitor_profiles/history/pricing CSVs

Usage:
    from salon_intelligence.competitor_intelligence import run_competitor_intelligence
    result = run_competitor_intelligence(trend_df, kpi_df, momentum_df)

    python -m salon_intelligence.competitor_intelligence
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from salon_intelligence import config

logger = logging.getLogger(__name__)

# ── File paths ────────────────────────────────────────────────────────────────

_BASE           = Path(__file__).parent
PROFILES_CSV    = str(_BASE / "competitor_profiles.csv")
PRICING_CSV     = str(_BASE / "competitor_pricing.csv")
HISTORY_CSV     = str(_BASE / "competitor_history.csv")
GOOGLE_FIELDS   = ["name", "rating", "user_ratings_total", "reviews"]

_OUR_SALON_LABEL = "Our Salon"

# Our salon avg ticket sizes (KRW) — pricing baseline
_OUR_PRICES = {
    "hair_coloring":    104_000,
    "balayage":         174_000,
    "scalp_treatment":   91_000,
    "mens_perm":         89_000,
    "keratin":          142_000,
    "korean_style":     108_000,
    "premium_package":  335_000,
    "damage_treatment": 100_000,
}

_SVC_LABELS = {
    "hair_coloring":    "Hair Colouring",
    "balayage":         "Balayage",
    "scalp_treatment":  "Scalp Treatment",
    "mens_perm":        "Men's Perm",
    "keratin":          "Keratin",
    "korean_style":     "Korean Style",
    "premium_package":  "Premium Package",
    "damage_treatment": "Damage Treatment",
}


# ── Data loaders ──────────────────────────────────────────────────────────────

def load_competitor_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load competitor profiles, pricing, and history CSVs.
    Auto-generates sample data if files are missing.
    """
    if not (Path(PROFILES_CSV).exists() and
            Path(PRICING_CSV).exists() and
            Path(HISTORY_CSV).exists()):
        from salon_intelligence.generate_sample_competitors import main as gen
        gen()

    profiles = pd.read_csv(PROFILES_CSV)
    pricing  = pd.read_csv(PRICING_CSV)
    history  = pd.read_csv(HISTORY_CSV)
    history["date"] = pd.to_datetime(history["date"])
    return profiles, pricing, history


# ── Live collectors (credential-gated) ───────────────────────────────────────

class GooglePlacesCollector:
    """
    Fetches rating and review count for each competitor via Google Places API.
    Falls back to stored historical data when API key is absent.
    """

    _ENDPOINT = "https://maps.googleapis.com/maps/api/place/details/json"

    def __init__(self, api_key: str = None):
        self._key = api_key or os.getenv("GOOGLE_PLACES_API_KEY", "")

    def fetch_place(self, place_id: str) -> dict | None:
        if not self._key:
            return None
        from salon_intelligence.social_collectors import RetryableSession
        sess = RetryableSession()
        try:
            resp = sess.get(
                self._ENDPOINT,
                params={
                    "place_id": place_id,
                    "fields":   ",".join(GOOGLE_FIELDS),
                    "key":      self._key,
                },
            )
            result = resp.json().get("result", {})
            return {
                "google_rating":       float(result.get("rating", 0) or 0),
                "google_review_count": int(result.get("user_ratings_total", 0) or 0),
            }
        except Exception as e:
            logger.warning("[GooglePlaces] fetch failed for %s: %s", place_id, e)
            return None

    def collect(self, profiles: pd.DataFrame,
                history: pd.DataFrame) -> pd.DataFrame:
        """
        For each competitor attempt a live Places fetch; fall back to latest
        historical row when API key is missing or call fails.
        """
        latest_hist = (
            history.sort_values("date")
            .groupby("competitor")
            .last()
            .reset_index()[["competitor", "google_rating", "google_review_count",
                            "google_review_growth"]]
        )

        rows = []
        for _, prof in profiles.iterrows():
            live = self.fetch_place(prof.get("google_place_id", ""))
            if live:
                rows.append({
                    "competitor":           prof["name"],
                    "google_rating":        live["google_rating"],
                    "google_review_count":  live["google_review_count"],
                    "google_review_growth": None,
                })
            else:
                match = latest_hist[latest_hist["competitor"] == prof["name"]]
                if not match.empty:
                    rows.append(match.iloc[0].to_dict())
                else:
                    rows.append({
                        "competitor":           prof["name"],
                        "google_rating":        prof.get("google_rating", 4.0),
                        "google_review_count":  0,
                        "google_review_growth": 0,
                    })

        return pd.DataFrame(rows)


class InstagramCompetitorCollector:
    """
    Fetches follower count, post count, and recent engagement for competitor
    Instagram accounts via instagrapi (reuses existing session).
    Falls back to historical data when not logged in.
    """

    def __init__(self):
        self._cl = None

    def _get_client(self):
        if self._cl:
            return self._cl
        try:
            from instagrapi import Client
            from salon_intelligence.social_collectors import IG_SESSION
            cl = Client()
            if Path(IG_SESSION).exists():
                cl.load_settings(IG_SESSION)
            username = os.getenv("INSTAGRAM_USERNAME", "")
            password = os.getenv("INSTAGRAM_PASSWORD", "")
            if username and password:
                cl.login(username, password)
                self._cl = cl
        except Exception as e:
            logger.info("[IG Competitor] Login skipped: %s", e)
        return self._cl

    def fetch_account(self, handle: str) -> dict | None:
        cl = self._get_client()
        if not cl:
            return None
        try:
            from salon_intelligence.social_collectors import RateLimiter
            rl = RateLimiter(calls_per_minute=10)
            rl.wait()

            info    = cl.user_info_by_username(handle)
            user_id = info.pk
            rl.wait()
            medias  = cl.user_medias(user_id, amount=20)

            likes    = [int(getattr(m, "like_count",    0) or 0) for m in medias]
            comments = [int(getattr(m, "comment_count", 0) or 0) for m in medias]

            # Posting frequency: gap between oldest and newest post
            dates = sorted([getattr(m, "taken_at", None) for m in medias
                            if getattr(m, "taken_at", None)])
            posts_per_week = 0.0
            if len(dates) >= 2:
                span_days = (dates[-1] - dates[0]).days or 1
                posts_per_week = round(len(dates) / span_days * 7, 2)

            followers = int(getattr(info, "follower_count", 0) or 0)
            return {
                "ig_followers":       followers,
                "ig_posts":           int(getattr(info, "media_count", 0) or 0),
                "ig_avg_likes":       round(float(np.mean(likes))    if likes    else 0, 2),
                "ig_avg_comments":    round(float(np.mean(comments)) if comments else 0, 2),
                "ig_engagement_rate": round(
                    (float(np.mean(likes)) + float(np.mean(comments))) /
                    max(followers, 1) * 100, 4
                ) if likes else 0.0,
                "ig_posts_per_week":  posts_per_week,
            }
        except Exception as e:
            logger.warning("[IG Competitor] fetch failed for @%s: %s", handle, e)
            return None

    def collect(self, profiles: pd.DataFrame,
                history: pd.DataFrame) -> pd.DataFrame:
        latest_hist = (
            history.sort_values("date")
            .groupby("competitor")
            .last()
            .reset_index()[[
                "competitor", "ig_followers", "ig_posts",
                "ig_avg_likes", "ig_avg_comments",
                "ig_engagement_rate", "ig_posts_per_week",
            ]]
        )

        rows = []
        for _, prof in profiles.iterrows():
            handle = prof.get("instagram_handle", "")
            live   = self.fetch_account(handle) if handle else None

            if live:
                live["competitor"] = prof["name"]
                rows.append(live)
            else:
                match = latest_hist[latest_hist["competitor"] == prof["name"]]
                if not match.empty:
                    rows.append(match.iloc[0].to_dict())
                else:
                    rows.append({"competitor": prof["name"],
                                 "ig_followers": 0, "ig_posts": 0,
                                 "ig_avg_likes": 0, "ig_avg_comments": 0,
                                 "ig_engagement_rate": 0, "ig_posts_per_week": 0})
        return pd.DataFrame(rows)


# ── Analysis engine ───────────────────────────────────────────────────────────

def build_latest_snapshot(
    profiles:    pd.DataFrame,
    google_df:   pd.DataFrame,
    ig_df:       pd.DataFrame,
    pricing_df:  pd.DataFrame,
    kpi_df:      pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Merge all live/latest data into one row per competitor.
    Appends an 'Our Salon' row derived from kpi_df for positioning.
    """
    snap = profiles[["name", "location", "tier", "specialty"]].copy()
    snap = snap.merge(google_df, left_on="name", right_on="competitor",
                      how="left").drop(columns="competitor", errors="ignore")
    snap = snap.merge(ig_df,     left_on="name", right_on="competitor",
                      how="left").drop(columns="competitor", errors="ignore")

    # Average price across all services per competitor
    avg_price = (
        pricing_df.groupby("competitor")["price"].mean().reset_index()
        .rename(columns={"price": "avg_price", "competitor": "name"})
    )
    snap = snap.merge(avg_price, on="name", how="left")

    # Add our salon row
    if kpi_df is not None and not kpi_df.empty:
        our_avg_ticket = float(kpi_df["avg_ticket_size"].mean())
        our_avg_likes  = 0.0   # populated if real IG data exists
        our_eng        = 0.0
        our_posts_pw   = 0.0
        our_row = {
            "name":                 _OUR_SALON_LABEL,
            "location":             "Our Location",
            "tier":                 "our salon",
            "specialty":            "Full service",
            "google_rating":        4.5,   # placeholder
            "google_review_count":  250,   # placeholder
            "google_review_growth": 0,
            "ig_followers":         0,
            "ig_posts":             0,
            "ig_avg_likes":         our_avg_likes,
            "ig_avg_comments":      0,
            "ig_engagement_rate":   our_eng,
            "ig_posts_per_week":    our_posts_pw,
            "avg_price":            our_avg_ticket,
        }
        snap = pd.concat([snap, pd.DataFrame([our_row])], ignore_index=True)

    return snap


# ── Market positioning ────────────────────────────────────────────────────────

def analyze_market_positioning(snap: pd.DataFrame) -> pd.DataFrame:
    """
    Score each competitor on three axes (all 0-100):
      price_position       — relative to market (50 = median price)
      engagement_position  — relative Instagram engagement
      review_position      — rating + review volume combined

    Adds market_segment classification.
    """
    df = snap.copy()

    def _norm(col, df=df):
        mn, mx = df[col].min(), df[col].max()
        return (df[col] - mn) / (mx - mn) * 100 if mx > mn else pd.Series([50.0] * len(df))

    df["price_position"]      = _norm("avg_price").round(1)
    df["engagement_position"] = _norm("ig_engagement_rate").round(1)

    # Review position: 60% rating + 40% log(review_count)
    rat_norm = _norm("google_rating")
    cnt_norm = (np.log1p(df["google_review_count"]) - np.log1p(df["google_review_count"]).min())
    if cnt_norm.max() > 0:
        cnt_norm = cnt_norm / cnt_norm.max() * 100
    df["review_position"] = (rat_norm * 0.60 + cnt_norm * 0.40).round(1)

    # Market segment
    med_price = df.loc[df["name"] != _OUR_SALON_LABEL, "price_position"].median()
    med_eng   = df.loc[df["name"] != _OUR_SALON_LABEL, "engagement_position"].median()

    def _segment(row):
        high_p = row["price_position"]      > med_price
        high_e = row["engagement_position"] > med_eng
        if high_p and high_e:  return "Premium Digital Leader"
        if high_p:             return "Premium Low-Profile"
        if high_e:             return "Value Digital Leader"
        return                        "Value Low-Profile"

    df["market_segment"] = df.apply(_segment, axis=1)
    return df


# ── Price gap analysis ────────────────────────────────────────────────────────

def analyze_price_gaps(pricing_df: pd.DataFrame,
                       our_prices: dict = None) -> pd.DataFrame:
    """
    For each (competitor, service) pair compute:
      price_gap_pct  = (our_price - their_price) / their_price × 100
      > 0  → we charge more (potential loss of price-sensitive customers)
      < 0  → we charge less (margin opportunity if demand is inelastic)
    """
    our_prices = our_prices or _OUR_PRICES
    rows = []
    for _, row in pricing_df.iterrows():
        our_p = our_prices.get(row["service_type"])
        if our_p is None:
            continue
        gap_pct = (our_p - row["price"]) / row["price"] * 100
        rows.append({
            "competitor":    row["competitor"],
            "service_type":  row["service_type"],
            "service_label": _SVC_LABELS.get(row["service_type"], row["service_type"]),
            "our_price":     our_p,
            "their_price":   row["price"],
            "price_gap_pct": round(float(gap_pct), 1),
            "gap_label":     ("Above Market" if gap_pct > 8
                              else "Below Market" if gap_pct < -8
                              else "At Market"),
        })
    df = pd.DataFrame(rows)
    df.sort_values(["service_type", "price_gap_pct"], inplace=True)
    return df.reset_index(drop=True)


# ── Service coverage gap ──────────────────────────────────────────────────────

def analyze_service_gaps(pricing_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a competitor × service presence matrix.
    Also flags services that 3+ competitors offer but we may under-invest in.
    """
    competitors = pricing_df["competitor"].unique().tolist()
    services    = sorted(pricing_df["service_type"].unique().tolist())

    rows = []
    for svc in services:
        svc_sub   = pricing_df[pricing_df["service_type"] == svc]
        n_offer   = len(svc_sub)
        avg_price = float(svc_sub["price"].mean()) if not svc_sub.empty else 0
        our_p     = _OUR_PRICES.get(svc, 0)
        row = {
            "service_type":        svc,
            "service_label":       _SVC_LABELS.get(svc, svc),
            "n_competitors_offer": n_offer,
            "competitor_avg_price": round(avg_price, 0),
            "our_price":           our_p,
            "market_coverage":     round(n_offer / len(competitors) * 100, 0),
        }
        for comp in competitors:
            row[comp] = int(
                not pricing_df[
                    (pricing_df["competitor"] == comp) &
                    (pricing_df["service_type"] == svc)
                ].empty
            )
        rows.append(row)

    df = pd.DataFrame(rows)
    df["strategic_flag"] = df.apply(
        lambda r: "⚑ High competition" if r["n_competitors_offer"] >= 3
                  else ("⚐ Differentiator" if r["n_competitors_offer"] <= 1
                        else ""),
        axis=1,
    )
    return df.sort_values("market_coverage", ascending=False).reset_index(drop=True)


# ── Engagement gap ────────────────────────────────────────────────────────────

def analyze_engagement_gaps(snap: pd.DataFrame,
                             our_ig_engagement: float = 0.0) -> pd.DataFrame:
    """
    Compare our Instagram engagement vs each competitor.
    Returns gap analysis rows with context.
    """
    competitors = snap[snap["name"] != _OUR_SALON_LABEL].copy()
    rows = []
    for _, comp in competitors.iterrows():
        their_eng = float(comp.get("ig_engagement_rate", 0) or 0)
        gap_abs   = our_ig_engagement - their_eng
        gap_pct   = (gap_abs / their_eng * 100) if their_eng > 0 else 0.0
        rows.append({
            "competitor":          comp["name"],
            "their_engagement_pct": round(their_eng, 4),
            "our_engagement_pct":   round(our_ig_engagement, 4),
            "engagement_gap_pct":   round(gap_pct, 1),
            "their_followers":      int(comp.get("ig_followers", 0) or 0),
            "their_posts_per_week": float(comp.get("ig_posts_per_week", 0) or 0),
            "gap_label": (
                "We Lead"     if gap_pct > 20
                else "Parity"   if abs(gap_pct) <= 20
                else "We Lag"
            ),
        })
    return pd.DataFrame(rows).sort_values("engagement_gap_pct", ascending=False)


# ── Trend comparison ──────────────────────────────────────────────────────────

def build_trend_comparison(
    history:    pd.DataFrame,
    trend_df:   pd.DataFrame,
    momentum_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Align our trend scores with competitor Instagram engagement over time.
    Returns a long-format DataFrame ready for line-chart rendering.
    """
    # Normalise competitor IG engagement to 0-100 for overlay
    pivot = history.pivot(index="date", columns="competitor",
                          values="ig_engagement_rate").ffill()

    mn, mx = pivot.values.min(), pivot.values.max()
    norm_pivot = (pivot - mn) / (mx - mn) * 100 if mx > mn else pivot * 0

    rows = []
    for date, row in norm_pivot.iterrows():
        for comp, val in row.items():
            rows.append({
                "date":         date,
                "series":       comp,
                "series_type":  "competitor_ig",
                "value":        round(float(val), 2),
            })

    # Add our top-3 trend scores as overlay series
    top3_kws = trend_df.nlargest(3, "trend_score")["keyword"].tolist()
    our_scores = trend_df[trend_df["keyword"].isin(top3_kws)][["keyword", "trend_score"]]
    today = pd.Timestamp.now().normalize()
    for _, r in our_scores.iterrows():
        rows.append({
            "date":        today,
            "series":      f"Our Trend: {r['keyword']}",
            "series_type": "our_trend",
            "value":       round(float(r["trend_score"]), 2),
        })

    return pd.DataFrame(rows).sort_values(["series", "date"])


# ── Strategic gap report ──────────────────────────────────────────────────────

def build_strategic_gaps(
    positioning: pd.DataFrame,
    price_gaps:  pd.DataFrame,
    svc_gaps:    pd.DataFrame,
    eng_gaps:    pd.DataFrame,
) -> pd.DataFrame:
    """
    Synthesise all gap analyses into actionable strategic insights.
    Each row is a specific finding with recommended action.
    """
    findings = []

    # ── Price gap findings ──
    below_market = price_gaps[price_gaps["price_gap_pct"] < -10]
    if not below_market.empty:
        for _, r in below_market.groupby("service_type").first().iterrows():
            findings.append({
                "category":   "Pricing",
                "priority":   "HIGH",
                "finding":    (
                    f"{r.name.replace('_',' ').title()}: our price ₩{int(r['our_price']):,} "
                    f"is {abs(r['price_gap_pct']):.0f}% below market average ₩{int(r['their_price']):,}"
                ),
                "action":     (
                    f"Consider raising {r.name.replace('_',' ')} price toward ₩{int(r['their_price']):,} "
                    f"to capture {abs(r['price_gap_pct']):.0f}% margin uplift"
                ),
                "impact_dim": "gross_margin",
            })

    above_market = price_gaps[price_gaps["price_gap_pct"] > 15]
    if not above_market.empty:
        for _, r in above_market.groupby("service_type").first().iterrows():
            findings.append({
                "category":   "Pricing",
                "priority":   "MEDIUM",
                "finding":    (
                    f"{r.name.replace('_',' ').title()}: we charge ₩{int(r['our_price']):,} "
                    f"vs competitor avg ₩{int(r['their_price']):,} (+{r['price_gap_pct']:.0f}%)"
                ),
                "action":     (
                    "Validate premium positioning with quality signals (reviews, IG) "
                    "or introduce an entry-level tier to capture price-sensitive customers"
                ),
                "impact_dim": "booking_count",
            })

    # ── Service coverage findings ──
    high_comp = svc_gaps[svc_gaps["market_coverage"] >= 60]
    for _, r in high_comp.iterrows():
        findings.append({
            "category":   "Service Portfolio",
            "priority":   "MEDIUM",
            "finding":    (
                f"{r['service_label']}: offered by "
                f"{int(r['n_competitors_offer'])}/{len(positioning)-1} competitors — "
                f"market coverage {int(r['market_coverage'])}%"
            ),
            "action":     (
                f"Ensure {r['service_label']} is prominently featured in marketing; "
                "differentiate on quality, speed, or specialisation"
            ),
            "impact_dim": "trend_momentum",
        })

    # ── Engagement gap findings ──
    lagging = eng_gaps[eng_gaps["gap_label"] == "We Lag"]
    if not lagging.empty:
        best   = lagging.sort_values("their_engagement_pct", ascending=False).iloc[0]
        findings.append({
            "category":   "Social Media",
            "priority":   "HIGH",
            "finding":    (
                f"Instagram engagement gap vs {best['competitor']}: "
                f"they achieve {best['their_engagement_pct']:.2f}% engagement rate "
                f"at {best['their_posts_per_week']:.1f} posts/week"
            ),
            "action":     (
                f"Increase posting frequency to ≥{best['their_posts_per_week']:.0f} posts/week "
                "and audit content mix for higher-engagement formats (Reels > static posts)"
            ),
            "impact_dim": "instagram_engagement",
        })

    # ── Review growth findings ──
    pos = positioning[positioning["name"] != _OUR_SALON_LABEL]
    top_reviewer = pos.nlargest(1, "google_review_count")
    if not top_reviewer.empty:
        tr = top_reviewer.iloc[0]
        our_reviews = positioning.loc[
            positioning["name"] == _OUR_SALON_LABEL, "google_review_count"
        ].values
        our_rc = int(our_reviews[0]) if len(our_reviews) else 250
        if int(tr["google_review_count"]) > our_rc * 1.3:
            findings.append({
                "category":   "Reputation",
                "priority":   "MEDIUM",
                "finding":    (
                    f"{tr['name']} has {int(tr['google_review_count'])} Google reviews "
                    f"vs our {our_rc} — "
                    f"{int(tr['google_review_count']) - our_rc} review gap"
                ),
                "action":     (
                    "Implement post-service review prompt via KakaoTalk/SMS; "
                    f"target {int(tr['google_review_count'])} reviews within 6 months"
                ),
                "impact_dim": "customer_retention",
            })

    # ── Market positioning finding ──
    prem_leaders = pos[pos["market_segment"] == "Premium Digital Leader"]
    if not prem_leaders.empty:
        names = ", ".join(prem_leaders["name"].tolist())
        findings.append({
            "category":   "Positioning",
            "priority":   "HIGH",
            "finding":    (
                f"{names} occupy the Premium Digital Leader quadrant "
                "(high price + high engagement) — most competitive territory"
            ),
            "action":     (
                "Invest in Reels/TikTok content strategy to improve engagement "
                "positioning; pair with selective price increases on Star services "
                "to shift into Premium Digital Leader quadrant"
            ),
            "impact_dim": "strategic_attractiveness",
        })

    df = pd.DataFrame(findings)
    if not df.empty:
        _prio = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
        df["_sort"] = df["priority"].map(_prio)
        df.sort_values("_sort", inplace=True)
        df.drop(columns="_sort", inplace=True)
    return df.reset_index(drop=True)


# ── Main entry point ──────────────────────────────────────────────────────────

def run_competitor_intelligence(
    trend_df:      pd.DataFrame,
    kpi_df:        pd.DataFrame,
    momentum_df:   pd.DataFrame = None,
    our_ig_eng:    float        = 0.0,
    live_collect:  bool         = False,
) -> dict:
    """
    Full competitor intelligence pipeline.

    Parameters
    ----------
    trend_df      : current trend scores (from pipeline step 2)
    kpi_df        : monthly KPI data (used to derive our salon baseline)
    momentum_df   : momentum analysis (optional)
    our_ig_eng    : our current Instagram engagement rate (0-1 float)
    live_collect  : True → attempt live Google Places + IG API calls

    Returns a dict with keys:
        snapshot, positioning, price_gaps, service_gaps,
        engagement_gaps, trend_comparison, strategic_gaps
    """
    profiles, pricing, history = load_competitor_data()

    # ── Collection ──────────────────────────────────────────────────────
    google_df = GooglePlacesCollector().collect(profiles, history)
    ig_df     = InstagramCompetitorCollector().collect(profiles, history) \
                if live_collect else \
                (history.sort_values("date").groupby("competitor").last()
                 .reset_index()[[
                     "competitor","ig_followers","ig_posts",
                     "ig_avg_likes","ig_avg_comments",
                     "ig_engagement_rate","ig_posts_per_week",
                 ]])

    # ── Build snapshot ───────────────────────────────────────────────────
    snapshot   = build_latest_snapshot(profiles, google_df, ig_df, pricing, kpi_df)
    positioning= analyze_market_positioning(snapshot)

    # ── Gap analyses ─────────────────────────────────────────────────────
    price_gaps   = analyze_price_gaps(pricing)
    service_gaps = analyze_service_gaps(pricing)
    eng_gaps     = analyze_engagement_gaps(snapshot, our_ig_eng)

    # ── Trend comparison ─────────────────────────────────────────────────
    momentum_df = momentum_df if momentum_df is not None else pd.DataFrame()
    trend_comp  = build_trend_comparison(history, trend_df, momentum_df)

    # ── Strategic gap report ─────────────────────────────────────────────
    strategic_gaps = build_strategic_gaps(
        positioning, price_gaps, service_gaps, eng_gaps
    )

    return {
        "snapshot":        snapshot,
        "positioning":     positioning,
        "price_gaps":      price_gaps,
        "service_gaps":    service_gaps,
        "engagement_gaps": eng_gaps,
        "trend_comparison":trend_comp,
        "strategic_gaps":  strategic_gaps,
        "profiles":        profiles,
        "history":         history,
        "pricing":         pricing,
    }


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    keywords = list(config.KEYWORD_TO_SERVICE.keys())
    trend_df = pd.DataFrame({
        "keyword":     keywords,
        "trend_score": [89, 75, 68, 66, 66, 63, 62, 61],
        "tier":        ["High", "High"] + ["Medium"] * 6,
    })
    kpi_path = config.KPI_DATA_PATH
    kpi_df   = pd.read_csv(kpi_path, parse_dates=["date"]) \
               if os.path.exists(kpi_path) else pd.DataFrame()

    result = run_competitor_intelligence(trend_df, kpi_df)

    print("\n── Market Positioning ──────────────────────────────────────────────")
    cols = ["name", "tier", "price_position", "engagement_position",
            "review_position", "market_segment"]
    print(result["positioning"][[c for c in cols
                                  if c in result["positioning"].columns]]
          .to_string(index=False))

    print("\n── Price Gap Summary (our vs market) ───────────────────────────────")
    pg = result["price_gaps"]
    summary = pg.groupby("service_type").agg(
        avg_gap=("price_gap_pct", "mean"),
        our_price=("our_price", "first"),
        market_avg=("their_price", "mean"),
    ).round(1)
    print(summary.to_string())

    print("\n── Service Coverage ────────────────────────────────────────────────")
    print(result["service_gaps"][
        ["service_label", "market_coverage", "n_competitors_offer", "strategic_flag"]
    ].to_string(index=False))

    print("\n── Strategic Gap Findings ──────────────────────────────────────────")
    for _, r in result["strategic_gaps"].iterrows():
        print(f"\n  [{r['priority']:6s}] [{r['category']:18s}]")
        print(f"  FINDING: {r['finding']}")
        print(f"  ACTION:  {r['action']}")
