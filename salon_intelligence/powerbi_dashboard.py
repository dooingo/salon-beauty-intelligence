"""
powerbi_dashboard.py
Generates a self-contained interactive HTML dashboard from the pipeline outputs.
Mimics a Power BI report layout: KPI cards, charts, heatmap, recommendations table.

Usage:
    python -m salon_intelligence.powerbi_dashboard
"""

import os
import webbrowser
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from salon_intelligence import config

# ── Palette (matches Power BI dark-blue theme) ────────────────────────────────
NAVY        = "#1B3A6B"
TEAL        = "#2E86AB"
GREEN       = "#27AE60"
RED         = "#E74C3C"
AMBER       = "#F39C12"
LIGHT_BG    = "#F4F6FA"
CARD_BG     = "#FFFFFF"
BORDER      = "#DDE3EE"
TEXT_DARK   = "#1B3A6B"
TEXT_MUTED  = "#6B7A99"
HIGH_COLOR  = "#27AE60"
MED_COLOR   = "#2E86AB"
LOW_COLOR   = "#F39C12"
ACCEL_COLOR = "#27AE60"
STABLE_COLOR = "#2E86AB"
DECEL_COLOR = "#E74C3C"


def _load() -> dict[str, pd.DataFrame]:
    out = config.OUTPUT_DIR
    dfs = {}
    for name, fname in [
        ("master",       "powerbi_master.csv"),
        ("momentum",     "momentum_analysis.csv"),
        ("confidence",   "confidence_scores.csv"),
        ("correlation",  "kpi_correlation.csv"),
        ("recommendations", "recommendations.csv"),
        ("trends",       "trend_scores.csv"),
    ]:
        path = os.path.join(out, fname)
        if os.path.exists(path):
            dfs[name] = pd.read_csv(path)
        else:
            dfs[name] = pd.DataFrame()
    return dfs


def _tier_color(tier: str) -> str:
    return {"High": HIGH_COLOR, "Medium": MED_COLOR, "Low": LOW_COLOR}.get(tier, MED_COLOR)


def _momentum_color(cls_: str) -> str:
    return {
        "accelerating": ACCEL_COLOR,
        "stable":       STABLE_COLOR,
        "decelerating": DECEL_COLOR,
    }.get(str(cls_).lower(), STABLE_COLOR)


# ── Individual chart builders ─────────────────────────────────────────────────

def _kpi_cards(master: pd.DataFrame, momentum: pd.DataFrame) -> go.Figure:
    top_kw    = master.iloc[0]["keyword"] if not master.empty else "—"
    top_score = master.iloc[0]["trend_score"] if not master.empty else 0
    n_high    = int((master.get("tier", pd.Series()) == "High").sum())
    n_accel   = 0
    if not momentum.empty and "classification" in momentum.columns:
        n_accel = int((momentum["classification"] == "accelerating").sum())
    avg_conf  = 0.0
    if not master.empty and "confidence_score" in master.columns:
        avg_conf = master["confidence_score"].mean()

    cards = [
        {"label": "Top Trend Score",       "value": f"{top_score:.1f}",   "sub": top_kw,              "color": NAVY},
        {"label": "High-Tier Keywords",     "value": str(n_high),          "sub": "score ≥ 70",         "color": GREEN},
        {"label": "Accelerating Trends",    "value": str(n_accel),         "sub": "momentum ↑",         "color": TEAL},
        {"label": "Avg Confidence Score",   "value": f"{avg_conf:.1f}",    "sub": "across all signals", "color": AMBER},
    ]

    fig = go.Figure()
    for i, c in enumerate(cards):
        x0, x1 = i * 0.25, i * 0.25 + 0.22
        fig.add_shape(type="rect", x0=x0, y0=0, x1=x1, y1=1,
                      fillcolor=CARD_BG, line=dict(color=BORDER, width=1),
                      xref="paper", yref="paper")
        fig.add_shape(type="rect", x0=x0, y0=0.88, x1=x0 + 0.04, y1=1,
                      fillcolor=c["color"], line_color=c["color"],
                      xref="paper", yref="paper")
        fig.add_annotation(x=(x0 + x1) / 2, y=0.65, text=c["value"],
                           font=dict(size=32, color=c["color"], family="Segoe UI"),
                           showarrow=False, xref="paper", yref="paper")
        fig.add_annotation(x=(x0 + x1) / 2, y=0.28, text=c["label"],
                           font=dict(size=12, color=TEXT_DARK, family="Segoe UI"),
                           showarrow=False, xref="paper", yref="paper")
        fig.add_annotation(x=(x0 + x1) / 2, y=0.08, text=c["sub"],
                           font=dict(size=10, color=TEXT_MUTED, family="Segoe UI"),
                           showarrow=False, xref="paper", yref="paper")

    fig.update_layout(
        height=130, margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor=LIGHT_BG, plot_bgcolor=LIGHT_BG,
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig


def _trend_bar(master: pd.DataFrame) -> go.Figure:
    df = master.sort_values("trend_score", ascending=True)
    colors = [_tier_color(t) for t in df.get("tier", ["Medium"] * len(df))]
    accel_set = set()
    if "classification" in df.columns:
        accel_set = set(df[df["classification"] == "accelerating"]["keyword"])

    labels = [
        f"{'↑ ' if kw in accel_set else ''}{kw}"
        for kw in df["keyword"]
    ]

    fig = go.Figure(go.Bar(
        x=df["trend_score"], y=labels, orientation="h",
        marker_color=colors,
        text=[f"{v:.1f}" for v in df["trend_score"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Score: %{x:.1f}<extra></extra>",
    ))
    fig.add_vline(x=70, line_dash="dash", line_color=GREEN, opacity=0.5,
                  annotation_text="High (70)", annotation_position="top right",
                  annotation_font_color=GREEN)
    fig.add_vline(x=40, line_dash="dash", line_color=AMBER, opacity=0.5)
    fig.update_layout(
        title=dict(text="Trend Scores by Keyword", font=dict(size=14, color=TEXT_DARK)),
        xaxis=dict(title="Score (0–100)", range=[0, 115], gridcolor=BORDER),
        yaxis=dict(title=""),
        paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
        margin=dict(l=10, r=20, t=40, b=40),
        height=340,
        showlegend=False,
    )
    return fig


def _momentum_bar(momentum: pd.DataFrame) -> go.Figure:
    if momentum.empty or "momentum_pct" not in momentum.columns:
        return go.Figure()

    df = momentum.sort_values("momentum_pct", ascending=True)
    colors = [_momentum_color(c) for c in df.get("classification", ["stable"] * len(df))]

    fig = go.Figure(go.Bar(
        x=df["momentum_pct"], y=df["keyword"], orientation="h",
        marker_color=colors,
        text=[f"{v:+.1f}%" for v in df["momentum_pct"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Momentum: %{x:+.1f}%<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=TEXT_DARK, line_width=1.5)
    fig.update_layout(
        title=dict(text="Trend Momentum (% Change)", font=dict(size=14, color=TEXT_DARK)),
        xaxis=dict(title="Momentum (%)", gridcolor=BORDER),
        yaxis=dict(title=""),
        paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
        margin=dict(l=10, r=30, t=40, b=40),
        height=340,
        showlegend=False,
    )
    return fig


def _correlation_heatmap(correlation: pd.DataFrame) -> go.Figure:
    if correlation.empty:
        return go.Figure()

    pivot = correlation.pivot_table(
        index="keyword", columns="kpi_metric", values="pearson_r", aggfunc="mean"
    ).fillna(0)

    sig_mask = correlation.pivot_table(
        index="keyword", columns="kpi_metric", values="significance", aggfunc="first"
    ).reindex(index=pivot.index, columns=pivot.columns).fillna("")

    text_vals = []
    for i, kw in enumerate(pivot.index):
        row_txt = []
        for j, metric in enumerate(pivot.columns):
            v = pivot.loc[kw, metric]
            sig = sig_mask.loc[kw, metric] if kw in sig_mask.index and metric in sig_mask.columns else ""
            star = "★" if "not" not in str(sig) and sig != "" else ""
            row_txt.append(f"{v:.2f}{star}")
        text_vals.append(row_txt)

    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=list(pivot.columns),
        y=list(pivot.index),
        text=text_vals,
        texttemplate="%{text}",
        colorscale="RdYlGn",
        zmin=-1, zmax=1,
        colorbar=dict(title="Pearson r", thickness=12),
        hovertemplate="<b>%{y}</b> × <b>%{x}</b><br>r = %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="KPI Correlation Matrix (★ = significant)", font=dict(size=14, color=TEXT_DARK)),
        paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
        margin=dict(l=10, r=10, t=40, b=60),
        height=340,
        xaxis=dict(side="bottom"),
    )
    return fig


def _source_breakdown(master: pd.DataFrame) -> go.Figure:
    source_cols = ["google_trends", "tiktok_mentions", "instagram_engagement",
                   "news_mentions", "reddit_mentions", "naver_trend"]
    weights     = [0.40, 0.20, 0.15, 0.10, 0.10, 0.05]
    labels      = ["Google 40%", "TikTok 20%", "Instagram 15%",
                   "News 10%", "Reddit 10%", "Naver 5%"]
    palette     = [NAVY, TEAL, GREEN, AMBER, "#9B59B6", "#E67E22"]

    df = master.sort_values("trend_score", ascending=False).copy()
    fig = go.Figure()
    for col, w, lbl, clr in zip(source_cols, weights, labels, palette):
        if col in df.columns:
            fig.add_trace(go.Bar(
                name=lbl,
                x=df["keyword"],
                y=df[col].fillna(0) * w,
                marker_color=clr,
                hovertemplate=f"<b>%{{x}}</b><br>{lbl}: %{{y:.1f}}<extra></extra>",
            ))

    fig.update_layout(
        barmode="stack",
        title=dict(text="Source Contribution Breakdown", font=dict(size=14, color=TEXT_DARK)),
        xaxis=dict(title="", tickangle=-25),
        yaxis=dict(title="Weighted Score", gridcolor=BORDER),
        paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
        legend=dict(orientation="h", y=-0.25, font=dict(size=9)),
        margin=dict(l=10, r=10, t=40, b=80),
        height=380,
    )
    return fig


def _recommendations_table(recs: pd.DataFrame) -> go.Figure:
    if recs.empty:
        return go.Figure()

    display_cols = ["priority", "action_type", "keyword", "recommendation", "trend_score"]
    df = recs[[c for c in display_cols if c in recs.columns]].copy()
    df = df.sort_values(["priority", "trend_score"], ascending=[True, False])

    priority_colors = {"HIGH": "#FDECEA", "MEDIUM": "#FFF8E1", "LOW": "#E8F5E9"}
    row_colors = [[priority_colors.get(p, "#FFFFFF") for p in df["priority"]]]

    header_vals = ["Priority", "Action Type", "Keyword", "Recommendation", "Trend Score"]
    cell_vals   = [df[c].tolist() for c in display_cols if c in df.columns]

    fig = go.Figure(go.Table(
        header=dict(
            values=[f"<b>{v}</b>" for v in header_vals],
            fill_color=NAVY,
            font=dict(color="white", size=11, family="Segoe UI"),
            align="left",
            height=32,
        ),
        cells=dict(
            values=cell_vals,
            fill_color=row_colors,
            font=dict(color=TEXT_DARK, size=10, family="Segoe UI"),
            align="left",
            height=28,
        ),
    ))
    fig.update_layout(
        title=dict(text="Business Recommendations", font=dict(size=14, color=TEXT_DARK)),
        paper_bgcolor=CARD_BG,
        margin=dict(l=10, r=10, t=40, b=10),
        height=520,
    )
    return fig


def _radar_chart(master: pd.DataFrame) -> go.Figure:
    source_cols = ["google_trends", "tiktok_mentions", "instagram_engagement",
                   "news_mentions", "reddit_mentions", "naver_trend"]
    cat_labels  = ["Google", "TikTok", "Instagram", "News", "Reddit", "Naver"]
    palette     = [NAVY, TEAL, GREEN, AMBER, "#9B59B6", "#E67E22"]

    top3 = master.nlargest(3, "trend_score")
    fig  = go.Figure()

    for (_, row), clr in zip(top3.iterrows(), palette):
        vals = [float(row.get(c, 0) or 0) for c in source_cols]
        fig.add_trace(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=cat_labels + [cat_labels[0]],
            fill="toself",
            name=row["keyword"],
            line_color=clr,
            fillcolor=clr,
            opacity=0.25,
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], gridcolor=BORDER),
            angularaxis=dict(gridcolor=BORDER),
            bgcolor=CARD_BG,
        ),
        title=dict(text="Source Radar — Top 3 Keywords", font=dict(size=14, color=TEXT_DARK)),
        paper_bgcolor=CARD_BG,
        legend=dict(font=dict(size=10)),
        margin=dict(l=40, r=40, t=50, b=40),
        height=340,
    )
    return fig


# ── HTML assembly ─────────────────────────────────────────────────────────────

def _fig_to_div(fig: go.Figure, full_html: bool = False) -> str:
    return fig.to_html(full_html=full_html, include_plotlyjs=False, config={"responsive": True})


def build_dashboard(open_browser: bool = True) -> str:
    dfs      = _load()
    master   = dfs["master"]
    momentum = dfs["momentum"]
    recs     = dfs["recommendations"]
    corr     = dfs["correlation"]
    scan_ts  = master.iloc[0]["scan_date"] if not master.empty and "scan_date" in master.columns else datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cards_div  = _fig_to_div(_kpi_cards(master, momentum))
    trend_div  = _fig_to_div(_trend_bar(master))
    moment_div = _fig_to_div(_momentum_bar(momentum))
    heat_div   = _fig_to_div(_correlation_heatmap(corr))
    radar_div  = _fig_to_div(_radar_chart(master))
    source_div = _fig_to_div(_source_breakdown(master))
    rec_div    = _fig_to_div(_recommendations_table(recs))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Salon Trend Intelligence — Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: "Segoe UI", Arial, sans-serif; background: {LIGHT_BG}; color: {TEXT_DARK}; }}

  /* ── Header ── */
  .header {{
    background: {NAVY};
    color: white;
    padding: 14px 28px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 2px 8px rgba(0,0,0,0.18);
  }}
  .header h1 {{ font-size: 1.25rem; font-weight: 700; letter-spacing: .5px; }}
  .header .sub {{ font-size: 0.82rem; opacity: .75; margin-top: 3px; }}
  .badge {{
    background: {TEAL};
    color: white;
    font-size: 0.75rem;
    padding: 4px 10px;
    border-radius: 12px;
    font-weight: 600;
  }}

  /* ── Layout ── */
  .page {{ max-width: 1440px; margin: 0 auto; padding: 18px 20px 40px; }}
  .section-title {{
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: {TEXT_MUTED};
    margin: 22px 0 8px;
    padding-left: 4px;
    border-left: 3px solid {TEAL};
    padding-left: 8px;
  }}

  /* ── Cards row ── */
  .cards-row {{ margin-bottom: 6px; }}

  /* ── 2-col grid ── */
  .grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    margin-bottom: 14px;
  }}
  .grid-3 {{
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 14px;
    margin-bottom: 14px;
  }}
  .full-width {{ margin-bottom: 14px; }}

  /* ── Chart card ── */
  .card {{
    background: {CARD_BG};
    border-radius: 6px;
    border: 1px solid {BORDER};
    padding: 4px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    overflow: hidden;
  }}
  .card > div {{ width: 100% !important; }}

  /* ── Footer ── */
  .footer {{
    text-align: center;
    font-size: 0.75rem;
    color: {TEXT_MUTED};
    margin-top: 28px;
    padding-top: 16px;
    border-top: 1px solid {BORDER};
  }}
</style>
</head>
<body>

<div class="header">
  <div>
    <h1>Salon Trend Intelligence</h1>
    <div class="sub">Scan date: {scan_ts}</div>
  </div>
  <span class="badge">DEMO · {datetime.now().strftime("%Y-%m-%d")}</span>
</div>

<div class="page">

  <div class="section-title">Summary KPIs</div>
  <div class="cards-row card">{cards_div}</div>

  <div class="section-title">Trend Signals</div>
  <div class="grid-2">
    <div class="card">{trend_div}</div>
    <div class="card">{moment_div}</div>
  </div>

  <div class="section-title">Deep Analysis</div>
  <div class="grid-3">
    <div class="card">{heat_div}</div>
    <div class="card">{radar_div}</div>
    <div class="card">{source_div}</div>
  </div>

  <div class="section-title">Action Plan</div>
  <div class="full-width card">{rec_div}</div>

  <div class="footer">
    Generated by Salon Trend Intelligence &nbsp;|&nbsp;
    {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} &nbsp;|&nbsp;
    Data: salon_intelligence/outputs/
  </div>

</div>
</body>
</html>"""

    out_path = os.path.join(config.OUTPUT_DIR, "dashboard.html")
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[Dashboard] Saved → {out_path}")
    if open_browser:
        webbrowser.open(f"file:///{out_path.replace(os.sep, '/')}")
        print("[Dashboard] Opened in browser.")
    return out_path


if __name__ == "__main__":
    build_dashboard(open_browser=True)
