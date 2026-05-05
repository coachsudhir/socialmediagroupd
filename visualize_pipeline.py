"""
visualize_pipeline.py
─────────────────────
Generates all charts from the analytics pipeline outputs.
Run after analytics_pipeline.py — reads CSVs from outputs/ and writes
PNGs to outputs/charts/.

Usage:
    python visualize_pipeline.py [--output-dir outputs]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")  # headless rendering — no display required
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# ── Global style ─────────────────────────────────────────────────────────────
BRAND_RED   = "#E8002D"   # Real Madrid / accent
BRAND_GOLD  = "#F5C400"   # secondary accent
BRAND_DARK  = "#1A1A2E"   # near-black backgrounds
BRAND_MID   = "#16213E"
BRAND_BLUE  = "#0F3460"
GREY        = "#B0B0B0"

CLUB_PALETTE = {
    # Intentionally high-contrast and non-overlapping colors for club identity.
    "Real Madrid CF":       "#E53935",
    "FC Barcelona":         "#1E88E5",
    "Arsenal FC":           "#FB8C00",
    "Chelsea FC":           "#3949AB",
    "Liverpool FC":         "#00897B",
    "Manchester City FC":   "#43A047",
    "Manchester United FC": "#8E24AA",
    "PSG":                  "#6D4C41",
    "Juventus FC":          "#546E7A",
    "FC Bayern":            "#FDD835",
}
PLATFORM_PALETTE = {
    "Facebook":  "#1877F2",
    "Instagram": "#E1306C",
    "X":         "#000000",
    "TikTok":    "#69C9D0",
    "YouTube":   "#FF0000",
    "LinkedIn":  "#0A66C2",
    "Threads":   "#101010",
    "Douyin":    "#FE2C55",
    "Twitch":    "#9146FF",
}

sns.set_theme(style="darkgrid", palette="muted", font_scale=1.0)
plt.rcParams.update({
    "figure.facecolor": BRAND_DARK,
    "axes.facecolor":   BRAND_MID,
    "axes.edgecolor":   GREY,
    "axes.labelcolor":  "white",
    "xtick.color":      "white",
    "ytick.color":      "white",
    "text.color":       "white",
    "grid.color":       "#2E2E4E",
    "grid.linewidth":   0.5,
    "axes.titlesize":   12,
    "axes.labelsize":   10,
    "legend.facecolor": BRAND_MID,
    "legend.edgecolor": GREY,
    "legend.labelcolor":"white",
    "figure.dpi":       130,
})

CLUB_ORDER = list(CLUB_PALETTE.keys())


def short_club(club_name: str) -> str:
    return (
        str(club_name)
        .replace("Manchester ", "Man ")
        .replace(" FC", "")
        .replace(" CF", "")
    )


def _save(fig: plt.Figure, path: Path, title: str) -> None:
    # Global layout pass to reduce overlap across titles, labels, legends, and note boxes.
    try:
        fig.tight_layout(pad=1.35)
    except Exception:
        pass
    fig.savefig(path, bbox_inches="tight", facecolor=BRAND_DARK)
    plt.close(fig)
    print(f"  ✓  {path.name}")


def add_kpi_note(ax: plt.Axes, purpose: str, impact: str, y: float = 0.88) -> None:
    """Draw a compact purpose/impact annotation box on a chart."""
    purpose_wrapped = textwrap.fill(f"Purpose: {purpose}", width=68)
    impact_wrapped = textwrap.fill(f"Impact: {impact}", width=68)
    note = f"{purpose_wrapped}\n{impact_wrapped}"
    ax.text(
        0.01,
        y,
        note,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.4,
        color="white",
        bbox={"facecolor": "#060B1E", "edgecolor": "#7AA5FF", "alpha": 0.82, "boxstyle": "round,pad=0.36"},
    )


def build_kpi_reference() -> pd.DataFrame:
    """User-friendly KPI guide with plain meaning, interpretation, and action hints."""
    rows = [
        {
            "category": "Core",
            "kpi": "Composite Z-Score",
            "purpose": "Overall club health score (combines volume, efficiency, and follower-normalized strength)",
            "what_it_shows": "Where a club stands vs all clubs on a standardized scale",
            "how_to_read": "0 = average, > +1 strong, < -1 weak",
            "business_action": "If low, improve both content quality and posting efficiency, not just volume",
        },
        {
            "category": "Core",
            "kpi": "Relative Performance Index",
            "purpose": "Compares engagement per post vs global benchmark",
            "what_it_shows": "Whether a club is overperforming or underperforming overall",
            "how_to_read": "1 = average, >1 better, <1 weaker",
            "business_action": "If below 1, review format mix and posting timing",
        },
        {
            "category": "Core",
            "kpi": "Follower ER Index",
            "purpose": "Fair comparison after accounting for follower base size",
            "what_it_shows": "How efficiently a club converts followers into engagement",
            "how_to_read": "1 = average, >1 efficient, <1 inefficient",
            "business_action": "If low, improve audience relevance and CTA quality",
        },
        {
            "category": "Core",
            "kpi": "Engagement Rate (Views-based)",
            "purpose": "Primary content effectiveness rate using views as denominator",
            "what_it_shows": "Response per unit of content consumption",
            "how_to_read": "Compare against platform median and own-club median",
            "business_action": "Low values suggest weak hook/creative relevance",
        },
        {
            "category": "Core",
            "kpi": "Follower Engagement Rate",
            "purpose": "Cross-platform comparable engagement metric",
            "what_it_shows": "Audience response normalized by follower base",
            "how_to_read": "Compare to global median and peer clubs",
            "business_action": "Use for strategic benchmarking across platforms",
        },
        {
            "category": "Core",
            "kpi": "Impressions Engagement Rate",
            "purpose": "Fallback effectiveness rate when views are missing",
            "what_it_shows": "Response per impression exposure",
            "how_to_read": "Compare against platform median; use with views-based ER together",
            "business_action": "If low, improve thumbnail/caption relevance",
        },
        {
            "category": "Core",
            "kpi": "Effective Engagement Rate",
            "purpose": "Single robust ER metric with denominator fallback (views -> impressions -> followers)",
            "what_it_shows": "Best-available engagement efficiency per post",
            "how_to_read": "Higher is better; inspect denominator source for context",
            "business_action": "Use as default ER KPI in dashboards",
        },
        {
            "category": "Core",
            "kpi": "Total Engagement",
            "purpose": "Absolute interaction volume (likes + comments + shares + saves)",
            "what_it_shows": "Raw audience response scale",
            "how_to_read": "Higher means larger gross impact, but normalize for fairness",
            "business_action": "Pair with rate KPIs to avoid volume bias",
        },
        {
            "category": "Core",
            "kpi": "Post Count",
            "purpose": "Content supply intensity",
            "what_it_shows": "How much a club/platform is posting",
            "how_to_read": "Higher is not always better; compare with efficiency",
            "business_action": "Optimize cadence using efficiency and fatigue signals",
        },
        {
            "category": "Quality Mix",
            "kpi": "Conversation Rate",
            "purpose": "Measure discussion share within engagement",
            "what_it_shows": "How much response is comments-driven",
            "how_to_read": "Higher means stronger dialogue/community response",
            "business_action": "Use discussion prompts when this is weak",
        },
        {
            "category": "Quality Mix",
            "kpi": "Amplification Rate",
            "purpose": "Measure sharing behavior within engagement",
            "what_it_shows": "How much content is redistributed by audience",
            "how_to_read": "Higher means stronger organic reach expansion",
            "business_action": "Design shareable hooks and social proof elements",
        },
        {
            "category": "Quality Mix",
            "kpi": "Save Rate",
            "purpose": "Measure retained-value behavior",
            "what_it_shows": "How much audience wants to revisit content later",
            "how_to_read": "Higher means evergreen/utility-heavy content",
            "business_action": "Create tutorial/insight content when low",
        },
        {
            "category": "Quality Mix",
            "kpi": "Like Rate",
            "purpose": "Measure passive approval share",
            "what_it_shows": "How much response is lightweight positive sentiment",
            "how_to_read": "High with low amplification may indicate low advocacy",
            "business_action": "Convert likes into comments/shares via stronger CTA",
        },
        {
            "category": "Outliers",
            "kpi": "Platform Z-Score",
            "purpose": "Detect outlier posts within the same platform",
            "what_it_shows": "How far a post is from platform peer average",
            "how_to_read": "0 = average, +2 or above = viral outlier",
            "business_action": "Reverse-engineer top outliers for repeatable content plays",
        },
        {
            "category": "Outliers",
            "kpi": "Engagement Z-Score (Global)",
            "purpose": "Global outlier detection across full dataset",
            "what_it_shows": "How unusual a post is vs all posts",
            "how_to_read": "0 = average, >2 = global outlier",
            "business_action": "Use for cross-dataset anomaly checks",
        },
        {
            "category": "Outliers",
            "kpi": "Club Z-Score",
            "purpose": "Intra-club outlier detection",
            "what_it_shows": "How unusual a post is vs that club's own history",
            "how_to_read": ">0 above-club-average, >2 very strong for that club",
            "business_action": "Replicate winning themes within the club playbook",
        },
        {
            "category": "Outliers",
            "kpi": "Viral Flag / Platform Viral Flag",
            "purpose": "Binary indicator for outlier-level performance",
            "what_it_shows": "Whether post crosses predefined z-score threshold",
            "how_to_read": "True means outlier candidate",
            "business_action": "Review flagged posts in weekly creative retrospectives",
        },
        {
            "category": "Efficiency",
            "kpi": "Content Efficiency",
            "purpose": "Measure output per content unit posted",
            "what_it_shows": "Whether posting more creates proportional value",
            "how_to_read": "Compare to overall mean and top-quartile clubs",
            "business_action": "If low, reduce low-value posts and prioritize high-performing formats",
        },
        {
            "category": "Efficiency",
            "kpi": "Avg Engagement Per Post",
            "purpose": "Simple per-unit engagement productivity",
            "what_it_shows": "Typical engagement output for one post",
            "how_to_read": "Higher means better average post impact",
            "business_action": "Track by platform and content type to tune strategy",
        },
        {
            "category": "Efficiency",
            "kpi": "Posts Per Day / Engagement Per Day",
            "purpose": "Operational intensity and daily value generation",
            "what_it_shows": "Cadence vs daily payoff",
            "how_to_read": "High posts/day with weak engagement/day indicates inefficiency",
            "business_action": "Adjust cadence and test quality-over-quantity",
        },
        {
            "category": "Efficiency",
            "kpi": "Platform Efficiency Index",
            "purpose": "Relative efficiency of each platform",
            "what_it_shows": "Which channels outperform the global benchmark",
            "how_to_read": "1 = average, >1 better",
            "business_action": "Prioritize content investment to high-index channels",
        },
        {
            "category": "Benchmarking",
            "kpi": "Platform Relative Z",
            "purpose": "Club-vs-club ranking within each platform",
            "what_it_shows": "Which club leads/underperforms on each specific platform",
            "how_to_read": "0 = platform peer average, >0 above peers",
            "business_action": "Build platform-specific competitive strategy",
        },
        {
            "category": "Benchmarking",
            "kpi": "Global Engagement Z (club x platform)",
            "purpose": "Global standardized benchmark at club-platform grain",
            "what_it_shows": "How each club-platform cell compares globally",
            "how_to_read": ">0 above global average, <0 below",
            "business_action": "Spot strong/weak channel partnerships per club",
        },
        {
            "category": "Benchmarking",
            "kpi": "Platform Breadth / Active Club Count",
            "purpose": "Coverage and competitive density indicators",
            "what_it_shows": "How diversified clubs are and how crowded platforms are",
            "how_to_read": "Higher breadth = more channel diversification",
            "business_action": "Use for channel expansion and saturation decisions",
        },
        {
            "category": "Benchmarking",
            "kpi": "Format Efficiency Index / Format Benchmarking Z",
            "purpose": "Standardized ranking for content types",
            "what_it_shows": "Which formats overperform in efficiency",
            "how_to_read": "Index >1 or z>0 indicates stronger format",
            "business_action": "Rebalance content mix toward winning formats",
        },
        {
            "category": "Matchday",
            "kpi": "Matchday Engagement Uplift",
            "purpose": "Quantify match-phase value vs normal days",
            "what_it_shows": "Incremental engagement lift from match-context content",
            "how_to_read": "0% = no lift, positive = uplift, negative = weaker than baseline",
            "business_action": "Shift content toward phases with sustained positive uplift",
        },
        {
            "category": "Matchday",
            "kpi": "Engagement Efficiency Per Phase",
            "purpose": "Average engagement per post by Real Madrid phase",
            "what_it_shows": "Which match phases generate strongest per-post impact",
            "how_to_read": "Higher = stronger phase effectiveness",
            "business_action": "Prioritize creative resources on top phases",
        },
        {
            "category": "Fatigue",
            "kpi": "Posting Fatigue Flag",
            "purpose": "Daily early-warning fatigue indicator",
            "what_it_shows": "High posting days with weak per-post efficiency",
            "how_to_read": "True means potential audience fatigue day",
            "business_action": "Reduce posting load and improve post quality mix",
        },
        {
            "category": "Fatigue",
            "kpi": "Audience Fatigue Flag (Real Madrid)",
            "purpose": "RM-specific fatigue condition at daily grain",
            "what_it_shows": "Days where frequency pressure and engagement drop co-occur",
            "how_to_read": "True indicates likely fatigue signal",
            "business_action": "Use as guardrail for match-adjacent cadence planning",
        },
        {
            "category": "Activity",
            "kpi": "Matchday Flag",
            "purpose": "Identify posts linked to match context",
            "what_it_shows": "Whether a post belongs to matchday-related content",
            "how_to_read": "True = matchday context, False = non-matchday",
            "business_action": "Segment performance analysis by match context",
        },
    ]
    return pd.DataFrame(rows)


def chart_kpi_reference_guide(kpi_ref: pd.DataFrame, out: Path) -> None:
    """Visual table explaining why each KPI is used and how to interpret it."""
    fig_height = max(8.2, 1.5 + len(kpi_ref) * 0.36)
    fig, ax = plt.subplots(figsize=(22, fig_height))
    ax.axis("off")
    fig.patch.set_facecolor(BRAND_DARK)

    columns = ["category", "kpi", "purpose", "what_it_shows", "how_to_read", "business_action"]
    labels = [
        "Category",
        "KPI",
        "Purpose",
        "What It Shows",
        "How To Read",
        "Recommended Action",
    ]
    cell_text = kpi_ref[columns].values.tolist()

    table = ax.table(
        cellText=cell_text,
        colLabels=labels,
        cellLoc="left",
        colLoc="left",
        loc="center",
        colWidths=[0.09, 0.13, 0.21, 0.21, 0.14, 0.22],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 1.62)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor(BRAND_BLUE)
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor(BRAND_MID if row % 2 else "#1E2749")
            cell.set_text_props(color="white")
        cell.set_edgecolor("#2E2E4E")

    ax.set_title(
        "KPI Quick Guide — What It Means, How To Read It, and What To Do Next",
        fontsize=15,
        fontweight="bold",
        color="white",
        pad=14,
    )
    _save(fig, out / "00_kpi_reference_guide.png", "KPI Reference Guide")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. CROSS-CLUB BENCHMARKING
# ═══════════════════════════════════════════════════════════════════════════════

def chart_club_composite_ranking(club_summary: pd.DataFrame, out: Path) -> None:
    """Horizontal bar ranking of composite z-score by club."""
    df = club_summary.sort_values("composite_z_score")
    colors = [CLUB_PALETTE.get(c, GREY) for c in df["club_name"]]

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh([short_club(c) for c in df["club_name"]], df["composite_z_score"], color=colors, alpha=0.88)
    ax.axvspan(0, 3, color="#2A7A3B", alpha=0.10)
    ax.axvline(0, color=GREY, lw=1.2, ls="--")
    ax.text(
        0.02,
        0.98,
        "Reference: score > 0 is above benchmark average",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=GREY,
    )
    add_kpi_note(
        ax,
        "Benchmark total club performance using standardized dimensions.",
        "Shows who is above or below market-average performance.",
        y=0.90,
    )
    ax.set_xlabel("Composite Z-Score  (mean of engagement_volume_z, follower_er_z, content_efficiency_z)")
    ax.set_title("Club Overall Benchmark Ranking — Composite Z-Score", fontweight="bold", pad=12)
    _save(fig, out / "01_club_composite_ranking.png", "Club Composite Ranking")


def chart_club_kpi_radar(club_summary: pd.DataFrame, out: Path) -> None:
    """Radar chart for top clubs across normalized KPI dimensions."""
    radar_cols = ["engagement_volume_z", "follower_er_z", "content_efficiency_z"]
    labels = ["Engagement Volume", "Follower ER", "Content Efficiency"]

    df = club_summary[["club_name", *radar_cols, "composite_z_score"]].dropna(subset=radar_cols)
    top = df.sort_values("composite_z_score", ascending=False).head(5)

    angles = np.linspace(0, 2 * np.pi, len(radar_cols), endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(8.5, 8))
    ax = fig.add_subplot(111, polar=True)
    ax.set_facecolor("#24335F")

    for _, row in top.iterrows():
        values = row[radar_cols].tolist()
        values += values[:1]
        color = CLUB_PALETTE.get(row["club_name"], GREY)
        ax.plot(angles, values, color=color, linewidth=2.0, label=short_club(row["club_name"]))
        ax.fill(angles, values, color=color, alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_title("Top Clubs KPI Radar (Standardized)", fontweight="bold", pad=20)
    ax.grid(color="#D7E3FF", alpha=0.35)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.10), fontsize=8)
    _save(fig, out / "02_club_kpi_radar.png", "Club KPI Radar")


def chart_rpi_vs_follower_er(club_summary: pd.DataFrame, out: Path) -> None:
    """Scatter — relative_performance_index vs follower_er_index, bubble = post_count."""
    df = club_summary.copy()
    bubble_scale = 800

    fig, ax = plt.subplots(figsize=(9, 6))
    legend_handles = []
    for _, row in df.iterrows():
        c = CLUB_PALETTE.get(row["club_name"], GREY)
        ax.scatter(
            row["relative_performance_index"],
            row["follower_er_index"],
            s=(row["post_count"] / df["post_count"].max()) * bubble_scale + 60,
            color=c,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.6,
            zorder=3,
        )
        ax.annotate(
            short_club(row["club_name"]),
            (row["relative_performance_index"], row["follower_er_index"]),
            fontsize=7.5,
            ha="left",
            va="bottom",
            color="white",
            xytext=(5, 4),
            textcoords="offset points",
        )
        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=c,
                markeredgecolor="white",
                markersize=7,
                label=short_club(row["club_name"]),
            )
        )

    ax.axhline(1, color=GREY, lw=1, ls="--", alpha=0.6)
    ax.axvline(1, color=GREY, lw=1, ls="--", alpha=0.6)
    ax.text(
        0.02,
        0.98,
        "Reference lines: x=1 and y=1 are global averages",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=GREY,
    )
    add_kpi_note(
        ax,
        "Jointly compare output efficiency and follower-normalized efficiency.",
        "Separates high-volume clubs from truly efficient clubs.",
        y=0.90,
    )
    ax.set_xlabel("Relative Performance Index  (avg_engagement_per_post / global_avg)")
    ax.set_ylabel("Follower ER Index  (avg_follower_er / global_avg)")
    ax.set_title("Volume vs Follower-Normalised Efficiency  (bubble = post volume)", fontweight="bold")
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.5, ncol=1)
    _save(fig, out / "03_rpi_vs_follower_er.png", "RPI vs Follower ER")


def chart_engagement_composition(club_summary: pd.DataFrame, out: Path) -> None:
    """Stacked bar — engagement composition (like / amplification / conversation / save rates)."""
    df = club_summary.set_index("club_name").reindex(CLUB_ORDER).dropna(how="all")
    rate_cols = ["avg_like_rate", "avg_amplification_rate", "avg_conversation_rate", "avg_save_rate"]
    labels    = ["Like Rate", "Amplification Rate", "Conversation Rate", "Save Rate"]
    palette   = [BRAND_GOLD, BRAND_RED, "#4FC3F7", "#81C784"]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    bottoms = np.zeros(len(df))
    for col, label, color in zip(rate_cols, labels, palette):
        vals = df[col].fillna(0).values
        ax.bar(df.index, vals, bottom=bottoms, label=label, color=color, edgecolor="none")
        bottoms += vals

    ax.set_ylabel("Share of Total Engagement")
    ax.set_xlabel("")
    ax.axhline(0.25, color=GREY, lw=1, ls="--", alpha=0.55)
    ax.text(0.01, 0.95, "Reference: 25% indicates equal 4-way engagement split", transform=ax.transAxes,
            ha="left", va="top", fontsize=8, color=GREY)
    ax.text(
        0.01,
        0.88,
        "Scope: Cross-platform aggregate. Each club bar combines posts from ALL platforms\n"
        "(Facebook, Instagram, X, TikTok, YouTube, LinkedIn, Threads, Douyin, Twitch).\n"
        "Values are club-level averages across posts, not a single-platform view.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.7,
        color=GREY,
    )
    add_kpi_note(
        ax,
        "Measure how engagement quality is distributed across actions.",
        "Highlights whether audience mostly approves, discusses, shares, or saves.",
        y=0.76,
    )
    ax.set_title("Engagement Composition by Club (All Platforms Combined)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_xticks(range(len(df.index)))
    ax.set_xticklabels(df.index, rotation=25, ha="right", fontsize=8.5)
    _save(fig, out / "04_engagement_composition.png", "Engagement Composition")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. PLATFORM ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def chart_platform_efficiency(platform_summary: pd.DataFrame, benchmarking: pd.DataFrame, out: Path) -> None:
    """Grouped bar — platform_efficiency_index alongside avg_follower_engagement_rate."""
    df = platform_summary.sort_values("platform_efficiency_index", ascending=False)
    x = np.arange(len(df))
    w = 0.38

    fig, ax1 = plt.subplots(figsize=(14.5, 7.4))
    ax2 = ax1.twinx()
    ax2.set_facecolor(BRAND_MID)

    colors = [PLATFORM_PALETTE.get(p, GREY) for p in df["platform"]]
    ax1.bar(x - w / 2, df["platform_efficiency_index"], width=w,
            color=colors, edgecolor="none", label="Platform Efficiency Index", alpha=0.9)
    ax2.bar(x + w / 2, df["avg_follower_engagement_rate"].fillna(0), width=w,
            color=colors, edgecolor="none", alpha=0.5, label="Avg Follower ER")

    ax1.set_xticks(x)
    ax1.set_xticklabels(df["platform"], rotation=15, ha="right")
    ax1.set_ylabel("Platform Efficiency Index", color="white")
    ax2.set_ylabel("Avg Follower Engagement Rate", color=GREY)
    ax2.tick_params(colors=GREY)
    ax1.axhline(1, color=GREY, lw=1, ls="--")

    # Add the strongest club on each platform to improve interpretability of platform-level aggregates.
    top_club = (
        benchmarking.sort_values(["platform", "avg_engagement_per_post"], ascending=[True, False])
        .drop_duplicates(subset=["platform"])
        .set_index("platform")["club_name"]
        .to_dict()
    )

    # Club-color markers: one per platform, always visible above bars.
    marker_y = df["platform_efficiency_index"].max() * 1.08
    marker_labels_y = marker_y + df["platform_efficiency_index"].max() * 0.03
    for idx, platform in enumerate(df["platform"]):
        club_name = top_club.get(platform, "")
        club_color = CLUB_PALETTE.get(club_name, GREY)
        ax1.scatter(
            idx,
            marker_y,
            s=65,
            color=club_color,
            edgecolors="white",
            linewidths=0.8,
            zorder=6,
        )
        ax1.text(
            idx,
            marker_labels_y,
            short_club(club_name),
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="white",
            rotation=0,
            zorder=7,
        )
    ax1.set_ylim(top=marker_labels_y + df["platform_efficiency_index"].max() * 0.16)

    ax1.set_title("Platform Efficiency Index vs Follower ER (aggregated across clubs)", fontweight="bold")
    add_kpi_note(
        ax1,
        "Compare platform-level efficiency and follower-normalized response.",
        "Identifies channels with strongest business return, not only raw volume.",
        y=0.83,
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()

    # Club legend includes all clubs for complete color reference.
    all_clubs = list(CLUB_PALETTE.keys())
    club_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=CLUB_PALETTE[c],
            markeredgecolor="white",
            markersize=6.5,
            label=short_club(c),
        )
        for c in all_clubs
    ]
    primary_legend = ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.2)
    ax1.add_artist(primary_legend)
    ax1.legend(
        club_handles,
        [h.get_label() for h in club_handles],
        title="Club Color Key",
        loc="lower center",
        bbox_to_anchor=(0.5, -0.38),
        ncol=5,
        fontsize=7.4,
        title_fontsize=8,
        frameon=True,
    )
    _save(fig, out / "05_platform_efficiency.png", "Platform Efficiency")


def chart_platform_active_clubs(platform_summary: pd.DataFrame, benchmarking: pd.DataFrame, out: Path) -> None:
    """Bar + line — overall post volume and active club count per platform (all clubs combined)."""
    df = platform_summary.sort_values("post_count", ascending=False)

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()
    ax2.set_facecolor(BRAND_MID)

    colors = [PLATFORM_PALETTE.get(p, GREY) for p in df["platform"]]
    ax1.bar(df["platform"], df["post_count"], color=colors, edgecolor="none", alpha=0.85)
    ax2.plot(df["platform"], df["active_club_count"], color=BRAND_GOLD,
             marker="o", lw=2.5, ms=7, zorder=5, label="Active Clubs")

    ax1.set_ylabel("Total Post Count (All Clubs Combined)")
    ax2.set_ylabel("Active Club Count", color=BRAND_GOLD)
    ax2.tick_params(colors=BRAND_GOLD)
    ax2.set_ylim(0, df["active_club_count"].max() + 2)
    ax1.set_xticks(range(len(df["platform"])))
    top_club = (
        benchmarking.sort_values(["platform", "post_count"], ascending=[True, False])
        .drop_duplicates(subset=["platform"])
        .set_index("platform")["club_name"]
        .to_dict()
    )
    tick_labels = [f"{p}\nLead: {short_club(top_club.get(p, 'N/A'))}" for p in df["platform"]]
    ax1.set_xticklabels(tick_labels, rotation=20, ha="right")
    ax1.set_title("Overall Platform Activity — All Clubs Combined (with leading club)", fontweight="bold")
    ax1.text(
        0.01,
        0.96,
        "Scope: This chart is an OVERALL aggregate by platform.\n"
        "Bars = total posts from all clubs on each platform.\n"
        "Line = number of clubs active on that platform.",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=GREY,
        bbox={"facecolor": "#0C122B", "edgecolor": "#3A4A7A", "alpha": 0.72, "boxstyle": "round,pad=0.35"},
    )
    add_kpi_note(
        ax1,
        "Show supply pressure (post volume) and competitive density (active clubs).",
        "Supports channel saturation and opportunity assessment.",
        y=0.74,
    )
    ax2.legend(loc="upper right", fontsize=9)
    _save(fig, out / "06_platform_active_clubs.png", "Platform Active Clubs")


def chart_platform_engagement_heatmap(benchmarking: pd.DataFrame, out: Path) -> None:
    """Heatmap — avg_engagement_per_post for each club × platform."""
    pivot = benchmarking.pivot_table(
        index="club_name", columns="platform",
        values="avg_engagement_per_post", aggfunc="mean"
    )
    pivot = pivot.reindex([c for c in CLUB_ORDER if c in pivot.index])

    fig, ax = plt.subplots(figsize=(13, 6.5))
    cmap = sns.color_palette("YlOrRd", as_cmap=True)
    sns.heatmap(
        pivot, ax=ax, cmap=cmap, annot=True, fmt=".0f",
        linewidths=0.4, linecolor=BRAND_DARK,
        annot_kws={"size": 7.5},
        cbar_kws={"label": "Avg Engagement per Post"},
    )
    ax.set_title("Avg Engagement per Post — Club × Platform Heatmap", fontweight="bold", pad=14)
    add_kpi_note(
        ax,
        "Expose exact club-platform performance cells for granular benchmarking.",
        "Pinpoints where each club overperforms or underperforms by channel.",
        y=0.93,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=25)
    ax.tick_params(axis="y", rotation=0)
    _save(fig, out / "07_platform_club_heatmap.png", "Platform × Club Heatmap")


def chart_platform_relative_z(benchmarking: pd.DataFrame, out: Path) -> None:
    """Dot-plot — platform_relative_z per club × platform (how each club ranks vs peers on same platform)."""
    df = benchmarking.copy()
    df["label"] = df["club_name"].str.replace(" FC", "").str.replace(" CF", "")

    fig, axes = plt.subplots(1, len(df["platform"].unique()),
                             figsize=(16, 5.5), sharey=False)
    platforms = sorted(df["platform"].unique())
    for ax, plat in zip(axes, platforms):
        sub = df[df["platform"] == plat].sort_values("platform_relative_z")
        colors = [CLUB_PALETTE.get(c, GREY) for c in sub["club_name"]]
        ax.barh(sub["label"], sub["platform_relative_z"], color=colors,
                edgecolor="none", height=0.65)
        ax.axvline(0, color=GREY, lw=1, ls="--")
        ax.set_title(plat, fontsize=9, fontweight="bold")
        ax.tick_params(labelsize=7.5)
        ax.set_xlabel("")
        ax.set_xlim(-3, 3)
        ax2 = ax.twiny()
        ax2.set_xlim(-3, 3)
        ax2.set_xlabel("Z-score", fontsize=7, color=GREY)
        ax2.tick_params(colors=GREY, labelsize=7)

    fig.text(
        0.01,
        1.06,
        "What this shows: For each platform, every club is compared only against other clubs on that same platform.\n"
        "How to read: z=0 is platform average; z>0 means above-peer performance; z<0 means below-peer performance.\n"
        "Why useful: isolates true platform-specific strength and removes cross-platform scale distortion.",
        ha="left",
        va="top",
        fontsize=7.8,
        color="white",
        bbox={"facecolor": "#0C122B", "edgecolor": "#3A4A7A", "alpha": 0.72, "boxstyle": "round,pad=0.35"},
    )
    fig.suptitle("Platform-Relative Z-Score — Each Club vs Peers on Same Platform",
                 fontweight="bold", y=1.16, fontsize=11)
    fig.tight_layout()
    _save(fig, out / "08_platform_relative_z.png", "Platform Relative Z")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. CONTENT TYPE ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def chart_content_efficiency(content_summary: pd.DataFrame, fact_posts: pd.DataFrame, out: Path) -> None:
    """Bar — format_efficiency_index and viral_rate by content type."""
    df = content_summary.sort_values("format_efficiency_index", ascending=False)

    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax2 = ax1.twinx()
    ax2.set_facecolor(BRAND_MID)

    x = np.arange(len(df))
    w = 0.38
    ax1.bar(x - w / 2, df["format_efficiency_index"], width=w,
            color=BRAND_GOLD, edgecolor="none", label="Format Efficiency Index", alpha=0.9)
    ax2.bar(x + w / 2, df["viral_rate"].fillna(0) * 100, width=w,
            color=BRAND_RED, edgecolor="none", alpha=0.75, label="Viral Rate (%)")

    ax1.set_xticks(x)

    top_club_by_type = (
        fact_posts.groupby(["content_type", "club_name"], dropna=False)["total_engagement"]
        .mean()
        .reset_index()
        .sort_values(["content_type", "total_engagement"], ascending=[True, False])
        .drop_duplicates(subset=["content_type"])
        .set_index("content_type")["club_name"]
        .to_dict()
    )
    tick_labels = [f"{ct}\nTop: {short_club(top_club_by_type.get(ct, 'N/A'))}" for ct in df["content_type"]]
    ax1.set_xticklabels(tick_labels, rotation=20, ha="right")
    ax1.axhline(1, color=GREY, lw=1, ls="--")
    ax1.set_ylabel("Format Efficiency Index")
    ax2.set_ylabel("Viral Rate (%)", color=BRAND_RED)
    ax2.tick_params(colors=BRAND_RED)
    ax1.set_title("Content Format — Efficiency vs Viral Rate (with leading club)", fontweight="bold")
    add_kpi_note(
        ax1,
        "Evaluate which content formats convert posts into engagement most efficiently.",
        "Guides content-mix strategy and creative budget allocation.",
        y=0.90,
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5)
    _save(fig, out / "09_content_efficiency.png", "Content Efficiency")


def chart_content_composition_heatmap(fact_posts: pd.DataFrame, out: Path) -> None:
    """Heatmap — post count share per content_type × platform."""
    pivot = (
        fact_posts.groupby(["content_type", "platform"])["post_record_id"]
        .nunique()
        .unstack(fill_value=0)
    )
    # Normalise row-wise so each content type sums to 100 %
    pivot_pct = pivot.div(pivot.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(13, 5.7))
    sns.heatmap(pivot_pct, ax=ax, cmap="YlGnBu", annot=True, fmt=".1f",
                linewidths=0.3, linecolor=BRAND_DARK,
                annot_kws={"size": 8.5, "color": "white"},
                vmin=0,
                vmax=100,
                cbar_kws={"label": "% of format posts on this platform"})
    ax.set_title("Content Format Distribution across Platforms (% of each format)", fontweight="bold")
    add_kpi_note(
        ax,
        "Show where each format is primarily distributed across platforms.",
        "Helps detect format-platform dependence and diversification gaps.",
        y=0.93,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=25)
    ax.tick_params(axis="y", rotation=0)
    _save(fig, out / "10_content_platform_heatmap.png", "Content × Platform Heatmap")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. POSTING VOLUME & FATIGUE
# ═══════════════════════════════════════════════════════════════════════════════

def chart_posting_volume_by_club(posting_freq: pd.DataFrame, out: Path) -> None:
    """Line chart — daily post count over time per club (top 5 by total post count)."""
    posting_freq = posting_freq.copy()
    posting_freq["post_date"] = pd.to_datetime(posting_freq["post_date"])

    top_clubs = (
        posting_freq.groupby("club_name")["post_count"].sum()
        .nlargest(5).index.tolist()
    )
    df = posting_freq[posting_freq["club_name"].isin(top_clubs)]
    date_start = df["post_date"].min()
    date_end = df["post_date"].max()

    fig, ax = plt.subplots(figsize=(13, 5))
    for club in top_clubs:
        sub = df[df["club_name"] == club].sort_values("post_date")
        # 7-day rolling mean for clarity
        rolling = sub.set_index("post_date")["post_count"].rolling("7D").mean()
        ax.plot(rolling.index, rolling.values,
                color=CLUB_PALETTE.get(club, GREY), lw=2, label=club)

    ax.set_ylabel("Post Count (7-day rolling mean)")
    ax.set_xlabel("")
    ax.set_title("Daily Posting Volume (7-day Rolling Mean) — Top-5 Clubs", fontweight="bold")
    ax.text(
        0.01,
        0.98,
        "Date selection: full project date range from source data.\n"
        f"Window shown: {date_start.date()} to {date_end.date()}.\n"
        "Club selection: Top-5 clubs by total yearly post volume.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        color=GREY,
        bbox={"facecolor": "#0C122B", "edgecolor": "#3A4A7A", "alpha": 0.72, "boxstyle": "round,pad=0.35"},
    )
    add_kpi_note(
        ax,
        "Track how posting intensity evolves over time, not just average volume.",
        "Useful for detecting spikes, campaign bursts, and sustained over-posting that may trigger fatigue.",
        y=0.78,
    )
    ax.legend(fontsize=8.5)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(8))
    fig.autofmt_xdate()
    _save(fig, out / "11_posting_volume_trend.png", "Posting Volume Trend")


def chart_fatigue_calendar(posting_freq: pd.DataFrame, club_summary: pd.DataFrame, out: Path) -> None:
    """Strip plot — posting_fatigue_flag frequency per club (flags vs non-flags per month)."""
    posting_freq = posting_freq.copy()
    posting_freq["post_date"] = pd.to_datetime(posting_freq["post_date"])
    posting_freq["month"] = posting_freq["post_date"].dt.to_period("M").astype(str)

    fatigue = (
        posting_freq[posting_freq["posting_fatigue_flag"] == True]
        .groupby(["club_name", "month"])["post_date"]
        .count()
        .reset_index(name="fatigue_days")
    )
    total_by_month = (
        posting_freq.groupby(["club_name", "month"])["post_date"]
        .count()
        .reset_index(name="total_days")
    )
    merged = total_by_month.merge(fatigue, on=["club_name", "month"], how="left")
    merged["fatigue_days"] = merged["fatigue_days"].fillna(0)
    merged["fatigue_pct"] = merged["fatigue_days"] / merged["total_days"] * 100

    pivot = merged.pivot_table(index="club_name", columns="month",
                               values="fatigue_pct", aggfunc="mean").fillna(0)
    pivot = pivot.reindex([c for c in CLUB_ORDER if c in pivot.index])

    fig, ax = plt.subplots(figsize=(14, 5.5))
    sns.heatmap(pivot, ax=ax, cmap="Reds", annot=True, fmt=".0f",
                linewidths=0.3, linecolor=BRAND_DARK, annot_kws={"size": 7.5},
                cbar_kws={"label": "% of Active Days Flagged as Fatigued"})
    ax.set_title("Audience Fatigue Calendar — % of Active Days Flagged per Club per Month",
                 fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=25)
    ax.tick_params(axis="y", rotation=0)
    _save(fig, out / "12_fatigue_calendar.png", "Fatigue Calendar")


# ═══════════════════════════════════════════════════════════════════════════════
# 5. ENGAGEMENT KPI DISTRIBUTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def chart_engagement_rate_distribution(fact_posts: pd.DataFrame, out: Path) -> None:
    """Two-panel distribution view for effective engagement rate per platform (log scale)."""
    df = fact_posts[fact_posts["effective_engagement_rate"].notna()].copy()
    df["log_er"] = np.log1p(df["effective_engagement_rate"])
    plat_order = df.groupby("platform")["log_er"].median().sort_values(ascending=False).index.tolist()
    palette_map = {p: PLATFORM_PALETTE.get(p, GREY) for p in plat_order}
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(16, 7.6), gridspec_kw={"width_ratios": [1.4, 1.0]}
    )
    ax_left.set_facecolor("#24335F")
    ax_right.set_facecolor("#24335F")

    # Left panel: horizontal box + points (clean ranking view)
    sns.boxplot(
        data=df,
        y="platform",
        x="log_er",
        order=plat_order,
        hue="platform",
        palette=palette_map,
        legend=False,
        width=0.58,
        showcaps=True,
        showfliers=False,
        whiskerprops={"color": "white", "linewidth": 1.0},
        medianprops={"color": BRAND_GOLD, "linewidth": 2.0},
        capprops={"color": "white", "linewidth": 1.0},
        ax=ax_left,
    )
    sample = df.sample(min(3500, len(df)), random_state=42)
    sns.stripplot(
        data=sample,
        y="platform",
        x="log_er",
        order=plat_order,
        hue="platform",
        palette=palette_map,
        alpha=0.25,
        size=1.8,
        jitter=0.18,
        ax=ax_left,
        legend=False,
    )
    stats = df.groupby("platform")["log_er"].agg(median="median", mean="mean").reindex(plat_order)
    y_positions = np.arange(len(plat_order))
    ax_left.scatter(stats["median"], y_positions, s=52, color="#FFE082", edgecolors="black", linewidths=0.6, zorder=5, label="Median")
    ax_left.scatter(stats["mean"], y_positions, s=44, marker="D", color="#80DEEA", edgecolors="black", linewidths=0.6, zorder=5, label="Mean")
    ax_left.set_xlabel("log(1 + effective_engagement_rate)")
    ax_left.set_ylabel("")
    ax_left.set_title("Distribution by Platform (Box + Data Points)", fontsize=11, fontweight="bold")
    ax_left.grid(axis="x", color="#D3E3FF", alpha=0.36, linewidth=0.8)
    ax_left.legend(loc="lower right", fontsize=8)

    # Right panel: ECDF lines (percentile view, no overlap)
    for platform in plat_order:
        sub = df.loc[df["platform"] == platform, "log_er"]
        sns.ecdfplot(
            x=sub,
            ax=ax_right,
            color=palette_map[platform],
            linewidth=2.0,
            label=platform,
        )
    ax_right.set_xlabel("log(1 + effective_engagement_rate)")
    ax_right.set_ylabel("Cumulative Share of Posts")
    ax_right.set_title("Percentile View (ECDF)", fontsize=11, fontweight="bold")
    ax_right.grid(color="#D3E3FF", alpha=0.30, linewidth=0.8)
    ax_right.legend(loc="lower right", fontsize=7.6, frameon=True)

    fig.suptitle("Effective Engagement Rate Distribution by Platform (Readable Dual View)", fontweight="bold", y=1.02)
    add_kpi_note(
        ax_left,
        "Compare full engagement-rate distributions by platform with minimal overlap.",
        "Supports robust platform decisions by showing spread, median, and percentile behavior.",
        y=0.98,
    )
    _save(fig, out / "13_er_distribution_platform.png", "ER Distribution by Platform")


def chart_engagement_rate_by_club(fact_posts: pd.DataFrame, out: Path) -> None:
    """Dual-view follower_engagement_rate distribution by club without overlap."""
    df = fact_posts[fact_posts["follower_engagement_rate"].notna()].copy()
    df["log_fer"] = np.log1p(df["follower_engagement_rate"])
    club_order = df.groupby("club_name")["log_fer"].median().sort_values(ascending=False).index.tolist()
    palette_map = {c: CLUB_PALETTE.get(c, GREY) for c in club_order}

    fig, (ax_dist, ax_rank) = plt.subplots(
        1,
        2,
        figsize=(16.2, 8.4),
        gridspec_kw={"width_ratios": [1.55, 1.0]},
        sharey=True,
    )
    ax_dist.set_facecolor("#24335F")
    ax_rank.set_facecolor("#24335F")

    sns.boxplot(
        data=df,
        y="club_name",
        x="log_fer",
        order=club_order,
        hue="club_name",
        palette=palette_map,
        legend=False,
        width=0.58,
        showcaps=True,
        showfliers=False,
        boxprops={"facecolor": "#101428", "edgecolor": "white", "linewidth": 1.0, "alpha": 0.9},
        whiskerprops={"color": "white", "linewidth": 1.0},
        medianprops={"color": BRAND_GOLD, "linewidth": 2.2},
        capprops={"color": "white", "linewidth": 1.0},
        ax=ax_dist,
        zorder=1,
    )

    sample = df.sample(min(3200, len(df)), random_state=42)
    sns.stripplot(
        data=sample,
        y="club_name",
        x="log_fer",
        order=club_order,
        hue="club_name",
        palette=palette_map,
        legend=False,
        alpha=0.25,
        size=1.9,
        jitter=0.18,
        ax=ax_dist,
        zorder=2,
    )

    stats = (
        df.groupby("club_name")["log_fer"]
        .agg(median="median", mean="mean", q1=lambda x: x.quantile(0.25), q3=lambda x: x.quantile(0.75), n="size")
        .reindex(club_order)
    )
    y_positions = np.arange(len(club_order))

    ax_dist.scatter(
        stats["median"],
        y_positions,
        s=54,
        color="#FFE082",
        edgecolors="black",
        linewidths=0.6,
        zorder=5,
        label="Median",
    )
    ax_dist.scatter(
        stats["mean"],
        y_positions,
        s=46,
        marker="D",
        color="#80DEEA",
        edgecolors="black",
        linewidths=0.6,
        zorder=5,
        label="Mean",
    )

    global_median = df["log_fer"].median()
    ax_dist.axvline(global_median, color=GREY, lw=1.2, ls="--", alpha=0.95)
    ax_dist.text(
        0.01,
        0.98,
        f"Reference line: global median = {global_median:.2f}",
        transform=ax_dist.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=GREY,
    )

    ax_dist.set_xlabel("log(1 + follower_engagement_rate)")
    ax_dist.set_ylabel("")
    ax_dist.set_title("Distribution View", fontsize=11, fontweight="bold")
    ax_dist.set_yticks(range(len(club_order)))
    ax_dist.set_yticklabels([short_club(c) for c in club_order], fontsize=9.5)
    ax_dist.grid(axis="x", color="#E8F1FF", alpha=0.54, linewidth=0.9)
    ax_dist.grid(axis="y", color="#E8F1FF", alpha=0.30, linewidth=0.7)

    err_low = stats["median"] - stats["q1"]
    err_high = stats["q3"] - stats["median"]
    ax_rank.errorbar(
        stats["median"],
        y_positions,
        xerr=np.vstack([err_low, err_high]),
        fmt="o",
        color="#FFCC80",
        ecolor="#B3E5FC",
        elinewidth=1.5,
        capsize=3,
        markersize=5.5,
        zorder=3,
        label="Median with IQR",
    )
    ax_rank.plot(stats["mean"], y_positions, "D", color="#80DEEA", markersize=4.8, label="Mean", zorder=4)

    for idx, club in enumerate(club_order):
        ax_rank.text(
            stats.loc[club, "q3"] + 0.02,
            idx,
            f"n={int(stats.loc[club, 'n'])}",
            va="center",
            ha="left",
            fontsize=7.2,
            color="#E0E0E0",
        )

    ax_rank.set_xlabel("Median and IQR (log scale)")
    ax_rank.set_title("Ranked Club Summary", fontsize=11, fontweight="bold")
    ax_rank.tick_params(axis="y", left=False, labelleft=False)
    ax_rank.grid(axis="x", color="#E8F1FF", alpha=0.46, linewidth=0.8)
    ax_rank.grid(axis="y", color="#E8F1FF", alpha=0.22, linewidth=0.6)

    min_x = min(df["log_fer"].min(), stats["q1"].min())
    max_x = max(df["log_fer"].max(), stats["q3"].max())
    pad = (max_x - min_x) * 0.08
    ax_dist.set_xlim(min_x - pad, max_x + pad)
    ax_rank.set_xlim(min_x - pad, max_x + pad * 1.8)

    fig.suptitle("Follower Engagement Rate Distribution by Club (No-Overlap Comparison)", y=0.985, fontweight="bold")
    add_kpi_note(
        ax_dist,
        "Compare follower-normalized engagement consistency across clubs.",
        "Left panel shows full distribution; right panel highlights median rank and IQR spread.",
        y=0.89,
    )
    handles, labels = ax_dist.get_legend_handles_labels()
    if handles:
        ax_dist.legend(handles[:2], labels[:2], loc="lower right", fontsize=8)

    _save(fig, out / "14_follower_er_by_club.png", "Follower ER by Club")


def chart_virality_scatter(fact_posts: pd.DataFrame, out: Path) -> None:
    """Scatter — platform_z_score vs total_engagement, coloured by viral flag."""
    df = fact_posts[fact_posts["platform_z_score"].notna()].copy()
    df_sample = df.sample(min(25_000, len(df)), random_state=42)

    colors = df_sample["platform_viral_flag"].map({True: BRAND_RED, False: "#4A90D9"})

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.scatter(df_sample["platform_z_score"],
               np.log1p(df_sample["total_engagement"]),
               c=colors, alpha=0.25, s=8, edgecolors="none")
    ax.axvline(2, color=BRAND_RED, lw=1.5, ls="--", label="Viral threshold (z=2)")
    ax.axvline(0, color=GREY, lw=1.0, ls="--", alpha=0.8)
    ax.set_xlabel("Platform Z-Score")
    ax.set_ylabel("log(1 + total_engagement)")
    ax.set_title("Platform Z-Score vs Total Engagement  (red = platform viral posts)", fontweight="bold")
    ax.text(
        0.01,
        0.98,
        "What this shows: each point is one post; x = performance vs platform peers, y = engagement magnitude.\n"
        "How to read: x=0 is platform-average performance; x>2 is exceptional outlier (viral threshold).",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        color=GREY,
        bbox={"facecolor": "#0C122B", "edgecolor": "#3A4A7A", "alpha": 0.72, "boxstyle": "round,pad=0.35"},
    )
    add_kpi_note(
        ax,
        "Detect true virality after normalizing for platform differences.",
        "Useful for finding outlier-winning posts and replicable content patterns per platform.",
        y=0.86,
    )
    ax.legend(fontsize=8.5)
    _save(fig, out / "15_virality_scatter.png", "Virality Scatter")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. REAL MADRID DEEP-DIVE
# ═══════════════════════════════════════════════════════════════════════════════

def chart_rm_phase_uplift(phase_summary: pd.DataFrame, out: Path) -> None:
    """Bar — matchday_engagement_uplift % per phase, with baseline reference."""
    df = phase_summary.copy()
    df["uplift_pct"] = df["matchday_engagement_uplift"] * 100
    df = df.sort_values("uplift_pct", ascending=False)

    PHASE_COLORS = {
        "immediate_pre": "#F5C400",
        "live":          BRAND_RED,
        "post_match":    "#FF7043",
        "cooldown":      "#78909C",
        "non_matchday":  "#455A64",
        "pre_match":     "#90A4AE",
    }
    colors = [PHASE_COLORS.get(p, GREY) for p in df["real_madrid_phase"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(df["real_madrid_phase"], df["uplift_pct"], color=colors, edgecolor="none")
    ax.axhline(0, color=GREY, lw=1, ls="--")
    for bar, val in zip(bars, df["uplift_pct"]):
        ypos = val + (2 if val >= 0 else -8)
        ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                f"{val:+.0f}%", ha="center", fontsize=9, fontweight="bold",
                color="white")
    ax.set_ylabel("Engagement Uplift vs Non-Matchday Baseline (%)")
    ax.set_xlabel("")
    ax.set_title("Real Madrid — Matchday Phase Engagement Uplift", fontweight="bold")
    ax.set_xticks(range(len(df["real_madrid_phase"])))
    ax.set_xticklabels(df["real_madrid_phase"], rotation=15, ha="right")
    _save(fig, out / "16_rm_phase_uplift.png", "RM Phase Uplift")


def chart_rm_phase_kpi_breakdown(phase_summary: pd.DataFrame, out: Path) -> None:
    """Grouped bar — avg_amplification_rate and avg_conversation_rate per phase."""
    df = phase_summary.sort_values("engagement_efficiency_per_phase", ascending=False)
    phase_order = df["real_madrid_phase"].tolist()
    x = np.arange(len(phase_order))
    w = 0.38

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w / 2, df["avg_amplification_rate"].fillna(0),
           width=w, color=BRAND_RED, edgecolor="none", label="Avg Amplification Rate")
    ax.bar(x + w / 2, df["avg_conversation_rate"].fillna(0),
           width=w, color=BRAND_GOLD, edgecolor="none", label="Avg Conversation Rate")
    ax.set_xticks(x)
    ax.set_xticklabels(phase_order, rotation=15, ha="right")
    ax.set_ylabel("Rate (share of total engagement)")
    ax.set_title("Real Madrid — Amplification vs Conversation Rate by Phase", fontweight="bold")
    ax.legend(fontsize=8.5)
    _save(fig, out / "17_rm_phase_composition.png", "RM Phase Composition")


def chart_rm_fatigue_daily(fatigue_daily: pd.DataFrame, out: Path) -> None:
    """Line + scatter — daily post count and avg_engagement_per_post with fatigue flags."""
    df = fatigue_daily.copy()
    df["post_date"] = pd.to_datetime(df["post_date"])
    df = df.sort_values("post_date")

    # Readability helpers: rolling smooth lines preserve trend while reducing noise.
    df["post_count_7d"] = df["post_count"].rolling(7, min_periods=1).mean()
    df["avg_engagement_7d"] = df["avg_engagement_per_post"].rolling(7, min_periods=1).mean()

    C_POST = "#4FC3F7"      # bright cyan
    C_ENG = "#FFD54F"       # warm amber
    C_FLAG = "#FF5252"      # alert red
    C_BG = "#0F1733"

    fig, ax1 = plt.subplots(figsize=(14.8, 6.2))
    ax2 = ax1.twinx()
    ax1.set_facecolor(C_BG)
    ax2.set_facecolor(C_BG)

    ax1.fill_between(df["post_date"], df["post_count_7d"], alpha=0.26,
                     color=C_POST, label="Post Count (7d avg)")
    ax1.plot(df["post_date"], df["post_count_7d"], color=C_POST, lw=2.4)
    ax2.plot(df["post_date"], df["avg_engagement_7d"], color=C_ENG,
             lw=2.6, label="Avg Engagement/Post (7d avg)")

    fatigue_days = df[df["audience_fatigue_flag"] == True]
    ax1.scatter(fatigue_days["post_date"], fatigue_days["post_count_7d"],
                color=C_FLAG, s=84, zorder=6, label="Fatigue Flag", marker="X",
                edgecolors="white", linewidths=0.7)

    # Vertical highlight bands make fatigue periods easier to spot.
    for day in fatigue_days["post_date"]:
        ax1.axvspan(day - pd.Timedelta(hours=12), day + pd.Timedelta(hours=12),
                    color=C_FLAG, alpha=0.08, zorder=0)

    ax1.set_ylabel("Daily Post Count (7d avg)", color=C_POST)
    ax2.set_ylabel("Avg Engagement per Post (7d avg)", color=C_ENG)
    ax1.tick_params(axis="y", colors=C_POST)
    ax2.tick_params(axis="y", colors=C_ENG)
    ax1.tick_params(axis="x", colors="white")
    ax1.grid(axis="y", color="#8EA0D8", alpha=0.24, linewidth=0.7)
    ax1.set_title("Real Madrid — Daily Posting Volume vs Engagement (fatigue flags in red)",
                  fontweight="bold")
    ax1.text(
        0.01,
        0.97,
        "Read this as: cyan trend = posting frequency, amber trend = engagement efficiency, red X = fatigue days.",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=GREY,
        bbox={"facecolor": "#0C122B", "edgecolor": "#3A4A7A", "alpha": 0.72, "boxstyle": "round,pad=0.35"},
    )
    fig.autofmt_xdate()

    lines = ([mpatches.Patch(color=C_POST, alpha=0.6, label="Post Count (7d avg)")] +
             [plt.Line2D([0], [0], color=C_ENG, lw=2.6, label="Avg Engagement/Post (7d avg)")] +
             [plt.Line2D([0], [0], color=C_FLAG, marker="X", ls="", ms=8, markeredgecolor="white", label="Fatigue Flag")])
    ax1.legend(handles=lines, loc="upper left", fontsize=8.6)
    _save(fig, out / "18_rm_fatigue_daily.png", "RM Daily Fatigue")


# ═══════════════════════════════════════════════════════════════════════════════
# 7. TIMING ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def chart_weekday_engagement(time_summary: pd.DataFrame, out: Path) -> None:
    """Bar — avg_effective_engagement_rate by day_of_week, ordered Mon–Sun."""
    WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    df = (
        time_summary.groupby("day_of_week")["avg_effective_engagement_rate"]
        .mean()
        .reindex(WEEKDAY_ORDER)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = [BRAND_RED if d in ("Saturday", "Sunday") else BRAND_BLUE for d in df["day_of_week"]]
    bars = ax.bar(df["day_of_week"], df["avg_effective_engagement_rate"], color=colors, edgecolor="none")
    for bar, val in zip(bars, df["avg_effective_engagement_rate"]):
        if pd.notna(val):
            ax.text(bar.get_x() + bar.get_width() / 2, val + val * 0.01,
                    f"{val:.4f}", ha="center", fontsize=7.5, color="white")
    ax.set_ylabel("Avg Effective Engagement Rate")
    ax.set_title("Avg Effective Engagement Rate by Day of Week  (red = weekend)", fontweight="bold")
    ax.set_xticks(range(len(df["day_of_week"])))
    ax.set_xticklabels(df["day_of_week"], rotation=15, ha="right")
    _save(fig, out / "19_weekday_engagement.png", "Weekday Engagement")


def chart_timing_bucket_heatmap(time_summary: pd.DataFrame, out: Path) -> None:
    """Heatmap — post count by day_of_week × posting_time_bucket."""
    WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot = time_summary.pivot_table(
        index="day_of_week", columns="posting_time_bucket",
        values="post_count", aggfunc="sum"
    ).reindex(WEEKDAY_ORDER)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(pivot, ax=ax, cmap="Blues", annot=True, fmt=".0f",
                linewidths=0.3, linecolor=BRAND_DARK, annot_kws={"size": 9},
                cbar_kws={"label": "Total Posts"})
    ax.set_title("Post Volume by Day of Week × Time Bucket", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)
    _save(fig, out / "20_timing_heatmap.png", "Timing Heatmap")


# ═══════════════════════════════════════════════════════════════════════════════
# 8. NORMALIZATION COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

def chart_normalization_comparison(club_summary: pd.DataFrame, out: Path) -> None:
    """Grouped bar — club ranking shifts under three normalization strategies."""
    strats = {
        "Views-Based ER":     "avg_engagement_rate",
        "Follower-Based ER":  "avg_follower_engagement_rate",
        "Content Efficiency": "content_efficiency",
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=False)
    fig.text(
        0.012,
        0.93,
        "Purpose: test ranking sensitivity under different KPI denominators.\n"
        "Impact: prevents strategy decisions from relying on a single biased normalization.",
        ha="left",
        va="top",
        fontsize=7.8,
        color="white",
        bbox={"facecolor": "#0C122B", "edgecolor": "#3A4A7A", "alpha": 0.72, "boxstyle": "round,pad=0.35"},
    )
    for ax, (title, col) in zip(axes, strats.items()):
        df = club_summary[["club_name", col]].dropna().sort_values(col, ascending=False)
        colors = [CLUB_PALETTE.get(c, GREY) for c in df["club_name"]]
        bars = ax.barh(df["club_name"], df[col], color=colors, edgecolor="none", height=0.65)
        mean_val = df[col].mean()
        ax.axvline(mean_val, color=GREY, lw=1.1, ls="--", alpha=0.85)
        ax.set_title(title, fontweight="bold", fontsize=10)
        ax.set_xlabel(col)
        ax.text(0.01, 0.98, f"Ref: mean={mean_val:.4f}" if mean_val < 2 else f"Ref: mean={mean_val:,.0f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.8, color=GREY)
        for bar, val in zip(bars, df[col]):
            ax.text(val + val * 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}" if val < 0.1 else f"{val:,.0f}",
                    va="center", ha="left", fontsize=7, color="white")
        ax.invert_yaxis()
    fig.suptitle("Club Ranking Under Three Normalization Strategies", fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, out / "21_normalization_comparison.png", "Normalization Comparison")


# ═══════════════════════════════════════════════════════════════════════════════
# ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════════

def run_visualizations(output_dir: Path) -> None:
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data …")
    club_summary      = pd.read_csv(output_dir / "club_summary.csv")
    platform_summary  = pd.read_csv(output_dir / "platform_summary.csv")
    content_summary   = pd.read_csv(output_dir / "content_type_summary.csv")
    time_summary      = pd.read_csv(output_dir / "time_summary.csv")
    posting_freq      = pd.read_csv(output_dir / "posting_frequency_summary.csv")
    benchmarking      = pd.read_csv(output_dir / "benchmarking_summary.csv")
    phase_summary     = pd.read_csv(output_dir / "real_madrid_phase_summary.csv")
    fatigue_daily     = pd.read_csv(output_dir / "real_madrid_fatigue_daily.csv")
    kpi_reference     = build_kpi_reference()
    kpi_reference.to_csv(output_dir / "kpi_reference_guide.csv", index=False)
    # fact_posts is large — load only needed columns
    fact_cols = [
        "post_record_id", "club_name", "platform", "content_type",
        "total_engagement", "effective_engagement_rate",
        "follower_engagement_rate", "platform_z_score", "platform_viral_flag",
    ]
    fact_posts = pd.read_csv(output_dir / "fact_posts.csv", usecols=fact_cols, low_memory=False)

    print("\nGenerating charts …")
    chart_kpi_reference_guide(kpi_reference, charts_dir)
    # 1. Cross-club benchmarking
    chart_club_composite_ranking(club_summary, charts_dir)
    chart_club_kpi_radar(club_summary, charts_dir)
    chart_rpi_vs_follower_er(club_summary, charts_dir)
    chart_engagement_composition(club_summary, charts_dir)
    # 2. Platform
    chart_platform_efficiency(platform_summary, benchmarking, charts_dir)
    chart_platform_active_clubs(platform_summary, benchmarking, charts_dir)
    chart_platform_engagement_heatmap(benchmarking, charts_dir)
    chart_platform_relative_z(benchmarking, charts_dir)
    # 3. Content type
    chart_content_efficiency(content_summary, fact_posts, charts_dir)
    chart_content_composition_heatmap(fact_posts, charts_dir)
    # 4. Posting volume & fatigue
    chart_posting_volume_by_club(posting_freq, charts_dir)
    chart_fatigue_calendar(posting_freq, club_summary, charts_dir)
    # 5. Engagement KPI distributions
    chart_engagement_rate_distribution(fact_posts, charts_dir)
    chart_engagement_rate_by_club(fact_posts, charts_dir)
    chart_virality_scatter(fact_posts, charts_dir)
    # 6. Real Madrid deep-dive
    chart_rm_phase_uplift(phase_summary, charts_dir)
    chart_rm_phase_kpi_breakdown(phase_summary, charts_dir)
    chart_rm_fatigue_daily(fatigue_daily, charts_dir)
    # 7. Timing
    chart_weekday_engagement(time_summary, charts_dir)
    chart_timing_bucket_heatmap(time_summary, charts_dir)
    # 8. Normalization comparison
    chart_normalization_comparison(club_summary, charts_dir)

    print(f"\nAll charts saved to:  {charts_dir}")
    print(f"Total charts:         {len(list(charts_dir.glob('*.png')))}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate all analytics charts.")
    parser.add_argument("--output-dir", default="outputs",
                        help="Directory containing pipeline CSVs (default: outputs)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_visualizations(Path(args.output_dir))
