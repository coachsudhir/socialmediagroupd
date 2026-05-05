from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


RAW_TO_STANDARD = {
    "Entity": "club_name",
    "Username": "username",
    "Medium": "platform",
    "Medium Url": "platform_url",
    "Medium ID": "medium_id",
    "ID": "post_id",
    "Media Type": "media_type",
    "Variety": "post_variety",
    "Text": "caption_text",
    "Date": "post_datetime",
    "Scenes": "scenes",
    "Engagement": "reported_engagement",
    "Likes, Reactions, +1's": "likes",
    "Comments, Replies": "comments",
    "Reposts, Retweets": "shares_retweets",
    "Post Saves": "saves",
    "Estimated Views": "views",
    "Estimated Impressions": "impressions",
    "Follower Count": "followers",
}

NUMERIC_COLUMNS = [
    "likes",
    "comments",
    "shares_retweets",
    "saves",
    "views",
    "impressions",
    "followers",
    "reported_engagement",
]

TEXT_COLUMNS = [
    "club_name",
    "username",
    "platform",
    "platform_url",
    "medium_id",
    "post_id",
    "media_type",
    "post_variety",
    "caption_text",
    "scenes",
]

WEEKDAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

MATCHDAY_PATTERN = re.compile(
    r"(?:matchday|kick\s?off|lineup|starting\s?xi|starting\s?eleven|goal|full\s?time|half\s?time|ft\b|ht\b|highlights|vs\b|v\b|derby|ucl|champions\s+league|laliga|copa|final)",
    flags=re.IGNORECASE,
)

PRE_MATCH_PATTERN = re.compile(
    r"(?:matchday|preview|countdown|coming\s+up|travel\s+day|tomorrow|vs\b|v\b)",
    flags=re.IGNORECASE,
)
IMMEDIATE_PRE_PATTERN = re.compile(
    r"(?:lineup|starting\s?xi|starting\s?eleven|kick\s?off\s+soon|warm[- ]up)",
    flags=re.IGNORECASE,
)
LIVE_PATTERN = re.compile(
    r"(?:live|goal|half\s?time|ft\b|ht\b|minute\s+\d+|assist|red\s+card|penalty)",
    flags=re.IGNORECASE,
)
POST_MATCH_PATTERN = re.compile(
    r"(?:full\s?time|reaction|highlights|post[- ]match|player\s+ratings|man\s+of\s+the\s+match|win|defeat|draw)",
    flags=re.IGNORECASE,
)
COOLDOWN_PATTERN = re.compile(
    r"(?:recovery|training|gallery|photos|day\s+after|behind\s+the\s+scenes|inside\s+training)",
    flags=re.IGNORECASE,
)


@dataclass
class PipelineOutputs:
    fact_posts: pd.DataFrame
    dim_club: pd.DataFrame
    dim_platform: pd.DataFrame
    dim_time: pd.DataFrame
    dim_content_type: pd.DataFrame
    dim_language: pd.DataFrame
    platform_summary: pd.DataFrame
    club_summary: pd.DataFrame
    content_type_summary: pd.DataFrame
    language_summary: pd.DataFrame
    time_summary: pd.DataFrame
    posting_frequency_summary: pd.DataFrame
    real_madrid_phase_summary: pd.DataFrame
    real_madrid_fatigue_daily: pd.DataFrame
    benchmarking_summary: pd.DataFrame
    metadata: dict


def safe_divide(numerator: pd.Series | np.ndarray | float, denominator: pd.Series | np.ndarray | float) -> pd.Series:
    index = None
    if isinstance(numerator, pd.Series):
        index = numerator.index
    elif isinstance(denominator, pd.Series):
        index = denominator.index

    numerator_arr = np.asarray(numerator, dtype="float64")
    denominator_arr = np.asarray(denominator, dtype="float64")
    result = np.divide(
        numerator_arr,
        denominator_arr,
        out=np.full_like(numerator_arr, np.nan, dtype="float64"),
        where=denominator_arr > 0,
    )
    return pd.Series(result, index=index)


def extract_hashtags(text: str) -> str:
    hashtags = re.findall(r"#\w+", text or "")
    return " ".join(dict.fromkeys(tag.lower() for tag in hashtags))


def normalize_content_type(row: pd.Series) -> str:
    media_type = str(row.get("media_type", "")).strip().lower()
    variety = str(row.get("post_variety", "")).strip().lower()
    url = str(row.get("platform_url", "")).strip().lower()
    platform = str(row.get("platform", "")).strip().lower()
    text = str(row.get("caption_text", "")).strip().lower()

    if "story" in variety or "story" in url:
        return "story"
    if any(token in media_type for token in ["carousel", "gallery", "album"]):
        return "carousel"
    if any(token in text or token in url for token in ["reel", "short", "shorts"]):
        return "reel_short"
    if platform == "tiktok" and media_type == "video":
        return "reel_short"
    if media_type in {"video", "image", "text"}:
        return media_type
    if not media_type and platform in {"x", "threads", "linkedin"}:
        return "text"
    return media_type or "other"


def normalize_language(df: pd.DataFrame) -> pd.Series:
    if "language" in df.columns:
        return df["language"].fillna("unknown").astype(str).str.strip().replace("", "unknown")
    return pd.Series(np.full(len(df), "unknown"), index=df.index)


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = df.rename(columns=RAW_TO_STANDARD).copy()
    for required in RAW_TO_STANDARD.values():
        if required not in renamed.columns:
            renamed[required] = np.nan

    for column in TEXT_COLUMNS:
        renamed[column] = renamed[column].fillna("").astype(str).str.strip()

    for column in NUMERIC_COLUMNS:
        renamed[column] = pd.to_numeric(renamed[column], errors="coerce").fillna(0)

    renamed["post_datetime"] = pd.to_datetime(renamed["post_datetime"], dayfirst=True, errors="coerce")
    renamed = renamed.loc[renamed["post_datetime"].notna()].copy()
    renamed["hashtags"] = renamed["caption_text"].map(extract_hashtags)
    renamed["language"] = normalize_language(renamed)
    renamed["content_type"] = renamed.apply(normalize_content_type, axis=1)

    natural_key_columns = [
        "club_name",
        "platform",
        "post_id",
        "post_datetime",
        "caption_text",
        "content_type",
    ]
    renamed["post_record_id"] = (
        pd.util.hash_pandas_object(renamed[natural_key_columns].astype(str), index=False)
        .astype(str)
    )
    renamed = renamed.drop_duplicates(subset=["post_record_id"]).copy()
    return renamed


def enrich_features(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    enriched["post_date"] = enriched["post_datetime"].dt.date
    enriched["year"] = enriched["post_datetime"].dt.year
    enriched["quarter"] = enriched["post_datetime"].dt.quarter
    enriched["month"] = enriched["post_datetime"].dt.month
    enriched["month_name"] = enriched["post_datetime"].dt.month_name()
    enriched["day"] = enriched["post_datetime"].dt.day
    enriched["hour"] = enriched["post_datetime"].dt.hour.fillna(0).astype(int)
    enriched["day_of_week"] = enriched["post_datetime"].dt.day_name()
    enriched["week_of_year"] = enriched["post_datetime"].dt.isocalendar().week.astype(int)
    enriched["is_weekend"] = enriched["day_of_week"].isin(["Saturday", "Sunday"])
    enriched["weekday_weekend_flag"] = np.where(enriched["is_weekend"], "weekend", "weekday")

    enriched["posting_time_bucket"] = pd.cut(
        enriched["hour"],
        bins=[-1, 4, 11, 16, 21, 24],
        labels=["night", "morning", "afternoon", "evening", "night_late"],
        include_lowest=True,
        right=True,
    ).replace({"night_late": "night"})
    enriched["posting_time_bucket"] = enriched["posting_time_bucket"].astype(str).replace({"nan": "night"})

    # ── Raw engagement volume ───────────────────────────────────────────────
    enriched["total_engagement"] = (
        enriched["likes"]
        + enriched["comments"]
        + enriched["shares_retweets"]
        + enriched["saves"]
    )

    # ── Denominator preparation ──────────────────────────────────────────────
    # views_clean: zero / missing views → NaN so rates remain undefined rather than 0
    enriched["views_clean"] = enriched["views"].where(enriched["views"] > 0, np.nan)
    # impressions_clean: same treatment; used as fallback denominator
    enriched["impressions_clean"] = enriched["impressions"].where(enriched["impressions"] > 0, np.nan)
    # followers_clean: used for cross-platform invariant normalization
    enriched["followers_clean"] = enriched["followers"].where(enriched["followers"] > 0, np.nan)
    # views_normalized: intra-platform scale adjustment (post views / platform median views)
    platform_median_views = enriched.groupby("platform")["views_clean"].transform("median")
    enriched["views_normalized"] = safe_divide(enriched["views_clean"], platform_median_views)

    # ── Core KPIs ────────────────────────────────────────────────────────────
    # engagement_rate: primary performance signal; views-based; undefined when views=0
    enriched["engagement_rate"] = safe_divide(enriched["total_engagement"], enriched["views_clean"])
    # impressions_engagement_rate: fallback when views absent; broader reach denominator
    enriched["impressions_engagement_rate"] = safe_divide(
        enriched["total_engagement"], enriched["impressions_clean"]
    )
    # follower_engagement_rate: cross-platform invariant; denominator available on all platforms
    enriched["follower_engagement_rate"] = safe_divide(
        enriched["total_engagement"], enriched["followers_clean"]
    )
    # effective_engagement_rate: views when available, else impressions, else followers
    enriched["effective_engagement_rate"] = (
        enriched["engagement_rate"]
        .fillna(enriched["impressions_engagement_rate"])
        .fillna(enriched["follower_engagement_rate"])
    )

    # ── Engagement composition rates ────────────────────────────────────────
    # conversation_rate: share of engagement that is discussion (comments/total_engagement)
    enriched["conversation_rate"] = safe_divide(enriched["comments"], enriched["total_engagement"])
    # amplification_rate: share of engagement that spreads content (shares/total_engagement)
    enriched["amplification_rate"] = safe_divide(enriched["shares_retweets"], enriched["total_engagement"])
    # save_rate: share of engagement indicating saved-for-later intent (saves/total_engagement)
    enriched["save_rate"] = safe_divide(enriched["saves"], enriched["total_engagement"])
    # like_rate: passive sentiment signal; benchmarks content approval vs active engagement
    enriched["like_rate"] = safe_divide(enriched["likes"], enriched["total_engagement"])

    # ── Outlier and virality detection ──────────────────────────────────────
    # Global z-score: positions post relative to ALL posts across all clubs and platforms.
    # Used for absolute outlier detection. Not suitable for cross-platform comparison.
    engagement_mean = enriched["total_engagement"].mean()
    engagement_std = enriched["total_engagement"].std(ddof=0)
    if engagement_std > 0:
        enriched["engagement_z_score"] = (enriched["total_engagement"] - engagement_mean) / engagement_std
    else:
        enriched["engagement_z_score"] = np.nan
    enriched["viral_flag"] = enriched["engagement_z_score"] > 2

    # Platform-scoped z-score: positions post relative to posts on the SAME platform.
    # Correct denominator for platform benchmarking; avoids TikTok inflation effect.
    platform_means = enriched.groupby("platform")["total_engagement"].transform("mean")
    platform_stds = enriched.groupby("platform")["total_engagement"].transform("std")
    enriched["platform_z_score"] = safe_divide(
        (enriched["total_engagement"] - platform_means), platform_stds
    )
    enriched["platform_viral_flag"] = enriched["platform_z_score"] > 2

    # Club-scoped z-score: positions post relative to that club's own history.
    # Used for outlier detection within a single club's content strategy.
    club_means = enriched.groupby("club_name")["total_engagement"].transform("mean")
    club_stds = enriched.groupby("club_name")["total_engagement"].transform("std")
    enriched["club_z_score"] = safe_divide(
        (enriched["total_engagement"] - club_means), club_stds
    )

    # ── Matchday flag ────────────────────────────────────────────────────────
    match_text = (enriched["caption_text"].fillna("") + " " + enriched["hashtags"].fillna("")).str.strip()
    enriched["matchday_flag"] = match_text.str.contains(MATCHDAY_PATTERN, na=False)
    return enriched


def create_dimension(df: pd.DataFrame, column_name: str, key_name: str) -> pd.DataFrame:
    dimension = (
        df[[column_name]]
        .drop_duplicates()
        .sort_values(column_name)
        .reset_index(drop=True)
        .reset_index(names=key_name)
    )
    dimension[key_name] += 1
    return dimension


def build_star_schema(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dim_club = create_dimension(df, "club_name", "club_key")
    dim_platform = create_dimension(df, "platform", "platform_key")
    dim_content_type = create_dimension(df, "content_type", "content_type_key")
    dim_language = create_dimension(df, "language", "language_key")

    dim_time = (
        df[
            [
                "post_date",
                "year",
                "quarter",
                "month",
                "month_name",
                "day",
                "day_of_week",
                "week_of_year",
                "hour",
                "posting_time_bucket",
                "is_weekend",
                "weekday_weekend_flag",
            ]
        ]
        .drop_duplicates()
        .copy()
    )
    dim_time["time_key"] = pd.to_datetime(dim_time["post_date"]).dt.strftime("%Y%m%d").astype(int) * 100 + dim_time["hour"]
    dim_time = dim_time.sort_values(["post_date", "hour"]).reset_index(drop=True)

    fact_posts = df.merge(dim_club, on="club_name", how="left")
    fact_posts = fact_posts.merge(dim_platform, on="platform", how="left")
    fact_posts = fact_posts.merge(dim_content_type, on="content_type", how="left")
    fact_posts = fact_posts.merge(dim_language, on="language", how="left")
    fact_posts["time_key"] = pd.to_datetime(fact_posts["post_date"]).dt.strftime("%Y%m%d").astype(int) * 100 + fact_posts["hour"]

    fact_columns = [
        # ── Keys and identifiers
        "post_record_id",
        "post_id",
        "club_key",
        "platform_key",
        "time_key",
        "content_type_key",
        "language_key",
        # ── Descriptive attributes
        "club_name",
        "platform",
        "content_type",
        "language",
        "post_datetime",
        "post_date",
        "caption_text",
        "hashtags",
        # ── Raw metrics
        "likes",
        "comments",
        "shares_retweets",
        "saves",
        "views",
        "views_clean",
        "views_normalized",
        "impressions",
        "impressions_clean",
        "followers",
        "followers_clean",
        # ── Volume KPIs
        "total_engagement",
        # ── Core rate KPIs (views-based primary, fallback hierarchy)
        "engagement_rate",
        "impressions_engagement_rate",
        "follower_engagement_rate",
        "effective_engagement_rate",
        # ── Engagement composition KPIs
        "conversation_rate",
        "amplification_rate",
        "save_rate",
        "like_rate",
        # ── Outlier and virality KPIs
        "engagement_z_score",
        "viral_flag",
        "platform_z_score",
        "platform_viral_flag",
        "club_z_score",
        # ── Matchday signals
        "matchday_flag",
        "real_madrid_phase",
        "phase_method",
    ]
    return (
        fact_posts[fact_columns].copy(),
        dim_club,
        dim_platform,
        dim_time,
        dim_content_type,
        dim_language,
    )


def summarize_by(df: pd.DataFrame, group_columns: Iterable[str], project_days: int) -> pd.DataFrame:
    """
    Aggregated summary table with all Core and Supporting KPIs.
    Each KPI is computed at the grain level defined by group_columns.
    """
    summary = (
        df.groupby(list(group_columns), dropna=False)
        .agg(
            # Volume
            post_count=("post_record_id", "nunique"),
            total_engagement=("total_engagement", "sum"),
            total_views=("views_clean", "sum"),
            total_impressions=("impressions_clean", "sum"),
            # Core rate KPIs — each averaged across posts in the group
            avg_engagement_rate=("engagement_rate", "mean"),
            avg_impressions_engagement_rate=("impressions_engagement_rate", "mean"),
            avg_follower_engagement_rate=("follower_engagement_rate", "mean"),
            avg_effective_engagement_rate=("effective_engagement_rate", "mean"),
            # Composition KPIs
            avg_conversation_rate=("conversation_rate", "mean"),
            avg_amplification_rate=("amplification_rate", "mean"),
            avg_save_rate=("save_rate", "mean"),
            avg_like_rate=("like_rate", "mean"),
            # Efficiency KPIs
            avg_engagement_per_post=("total_engagement", "mean"),
            avg_views=("views_clean", "mean"),
            # Outlier KPIs
            viral_post_count=("viral_flag", "sum"),
            platform_viral_post_count=("platform_viral_flag", "sum"),
        )
        .reset_index()
    )
    # Efficiency KPIs derived at summary grain
    summary["posts_per_day"] = summary["post_count"] / project_days
    summary["engagement_per_day"] = summary["total_engagement"] / project_days
    # content_efficiency = total_engagement / post_count (same as avg_engagement_per_post, kept for explicit naming)
    summary["content_efficiency"] = safe_divide(summary["total_engagement"], summary["post_count"])
    # viral_rate = share of posts that qualify as viral (global z > 2)
    summary["viral_rate"] = safe_divide(summary["viral_post_count"], summary["post_count"])
    return summary


def _add_z_score_column(summary: pd.DataFrame, source_col: str, z_col_name: str) -> pd.DataFrame:
    """Add a Z-score normalization column across rows in a summary table."""
    series = summary[source_col].dropna()
    if series.std(ddof=0) > 0:
        summary[z_col_name] = (summary[source_col] - series.mean()) / series.std(ddof=0)
    else:
        summary[z_col_name] = np.nan
    return summary


def build_summaries(df: pd.DataFrame) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame,
    pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    project_days = int(
        (df["post_datetime"].max().normalize() - df["post_datetime"].min().normalize()).days + 1
    )
    overall_avg_engagement = df["total_engagement"].mean()
    overall_avg_follower_er = df["follower_engagement_rate"].mean()

    # ── Platform summary ─────────────────────────────────────────────────────
    platform_summary = summarize_by(df, ["platform"], project_days)
    # platform_efficiency_index: scales avg_engagement_per_post against the global mean
    # Index > 1 → above average, < 1 → below average, 1 = exactly average
    platform_summary["platform_efficiency_index"] = safe_divide(
        platform_summary["avg_engagement_per_post"], overall_avg_engagement
    )
    platform_summary["active_club_count"] = (
        df.groupby("platform")["club_name"].nunique().reindex(platform_summary["platform"]).values
    )
    platform_summary = _add_z_score_column(
        platform_summary, "avg_engagement_per_post", "platform_benchmarking_z"
    )

    # ── Club summary ─────────────────────────────────────────────────────────
    club_summary = summarize_by(df, ["club_name"], project_days)
    # relative_performance_index: club avg_engagement_per_post / overall avg_engagement_per_post
    club_summary["relative_performance_index"] = safe_divide(
        club_summary["avg_engagement_per_post"], overall_avg_engagement
    )
    # follower_er_index: normalizes by follower base; fairer cross-club benchmark
    club_summary["follower_er_index"] = safe_divide(
        club_summary["avg_follower_engagement_rate"], overall_avg_follower_er
    )
    # platform_breadth: how many platforms a club is active on
    club_summary["platform_breadth"] = (
        df.groupby("club_name")["platform"].nunique().reindex(club_summary["club_name"]).values
    )
    club_summary = _add_z_score_column(
        club_summary, "avg_engagement_per_post", "engagement_volume_z"
    )
    club_summary = _add_z_score_column(
        club_summary, "avg_follower_engagement_rate", "follower_er_z"
    )
    club_summary = _add_z_score_column(
        club_summary, "content_efficiency", "content_efficiency_z"
    )
    # composite_z_score: mean of z-scores for engagement volume, follower ER, and content efficiency
    # This replaces subjective composite weighting with a statistically grounded aggregate
    club_summary["composite_z_score"] = club_summary[
        ["engagement_volume_z", "follower_er_z", "content_efficiency_z"]
    ].mean(axis=1)

    # ── Content type summary ─────────────────────────────────────────────────
    content_type_summary = summarize_by(df, ["content_type"], project_days)
    content_type_summary = _add_z_score_column(
        content_type_summary, "avg_engagement_per_post", "format_benchmarking_z"
    )
    # format_efficiency_index: content_efficiency relative to the cross-format mean
    overall_content_efficiency = content_type_summary["content_efficiency"].mean()
    content_type_summary["format_efficiency_index"] = safe_divide(
        content_type_summary["content_efficiency"],
        pd.Series(np.full(len(content_type_summary), overall_content_efficiency),
                  index=content_type_summary.index)
    )

    language_summary = summarize_by(df, ["language"], project_days)

    # ── Time summary ─────────────────────────────────────────────────────────
    time_summary = summarize_by(df, ["day_of_week", "hour", "posting_time_bucket"], project_days)
    time_summary["weekday_order"] = pd.Categorical(time_summary["day_of_week"], WEEKDAY_ORDER, ordered=True)
    time_summary = time_summary.sort_values(
        ["weekday_order", "hour", "posting_time_bucket"]
    ).drop(columns=["weekday_order"])

    # ── Posting frequency summary with fatigue indicators ────────────────────
    posting_frequency_summary = (
        df.groupby(["club_name", "post_date"], dropna=False)
        .agg(
            post_count=("post_record_id", "nunique"),
            total_engagement=("total_engagement", "sum"),
            avg_engagement_rate=("engagement_rate", "mean"),
            avg_follower_engagement_rate=("follower_engagement_rate", "mean"),
            avg_engagement_per_post=("total_engagement", "mean"),
            avg_views=("views_clean", "mean"),
            avg_amplification_rate=("amplification_rate", "mean"),
            avg_conversation_rate=("conversation_rate", "mean"),
        )
        .reset_index()
        .sort_values(["club_name", "post_date"])
    )
    posting_frequency_summary["posts_per_day"] = posting_frequency_summary["post_count"]
    posting_frequency_summary["engagement_per_day"] = posting_frequency_summary["total_engagement"]
    posting_frequency_summary["content_efficiency"] = safe_divide(
        posting_frequency_summary["total_engagement"],
        posting_frequency_summary["post_count"]
    )
    # Posting fatigue indicator: computed per club independently
    # A day is flagged as fatigued when post_count > club's 75th-percentile AND
    # avg_engagement_per_post < club's median avg_engagement_per_post.
    fatigue_flags = []
    for club, group in posting_frequency_summary.groupby("club_name"):
        threshold_freq = group["post_count"].quantile(0.75)
        threshold_eng = group["avg_engagement_per_post"].median()
        flag = (group["post_count"] > threshold_freq) & (
            group["avg_engagement_per_post"] < threshold_eng
        )
        fatigue_flags.append(flag)
    posting_frequency_summary["posting_fatigue_flag"] = (
        pd.concat(fatigue_flags).reindex(posting_frequency_summary.index).fillna(False)
    )

    # ── Benchmarking summary ─────────────────────────────────────────────────
    benchmarking_summary = build_benchmarking_table(df, club_summary)

    return (
        platform_summary.sort_values("platform_efficiency_index", ascending=False),
        club_summary.sort_values("composite_z_score", ascending=False),
        content_type_summary.sort_values("format_efficiency_index", ascending=False),
        language_summary.sort_values("avg_engagement_per_post", ascending=False),
        time_summary,
        posting_frequency_summary,
        benchmarking_summary,
    )


def build_benchmarking_table(df: pd.DataFrame, club_summary: pd.DataFrame) -> pd.DataFrame:
    """
    Multi-dimensional benchmarking table.
    For each club × platform combination, computes:
    - raw KPIs
    - platform-relative benchmarking z-score (club vs other clubs on same platform)
    - global benchmarking z-score
    """
    cross = (
        df.groupby(["club_name", "platform"], dropna=False)
        .agg(
            post_count=("post_record_id", "nunique"),
            total_engagement=("total_engagement", "sum"),
            avg_engagement_per_post=("total_engagement", "mean"),
            avg_follower_engagement_rate=("follower_engagement_rate", "mean"),
            avg_engagement_rate=("engagement_rate", "mean"),
            avg_amplification_rate=("amplification_rate", "mean"),
            avg_conversation_rate=("conversation_rate", "mean"),
            viral_post_count=("viral_flag", "sum"),
        )
        .reset_index()
    )
    cross["content_efficiency"] = safe_divide(cross["total_engagement"], cross["post_count"])

    # Platform-relative z-score: how does each club rank on this platform vs peers?
    platform_z_parts = []
    for _platform, group in cross.groupby("platform"):
        group = group.copy()
        mu = group["avg_engagement_per_post"].mean()
        sigma = group["avg_engagement_per_post"].std(ddof=0)
        group["platform_relative_z"] = (
            (group["avg_engagement_per_post"] - mu) / sigma if sigma > 0 else np.nan
        )
        platform_z_parts.append(group)
    cross = pd.concat(platform_z_parts, ignore_index=True)

    # Global z-score across all club × platform rows
    cross = _add_z_score_column(cross, "avg_engagement_per_post", "global_engagement_z")
    cross = cross.sort_values(["club_name", "platform"]).reset_index(drop=True)
    return cross


def load_match_schedule(schedule_path: Path) -> pd.DataFrame | None:
    if not schedule_path.exists():
        return None

    schedule = pd.read_csv(schedule_path)
    required = {"match_datetime"}
    missing = required.difference(schedule.columns)
    if missing:
        raise ValueError(f"Schedule file is missing required columns: {sorted(missing)}")

    schedule = schedule.copy()
    schedule["match_datetime"] = pd.to_datetime(schedule["match_datetime"], errors="coerce")
    if "match_end_datetime" in schedule.columns:
        schedule["match_end_datetime"] = pd.to_datetime(schedule["match_end_datetime"], errors="coerce")
    else:
        schedule["match_end_datetime"] = schedule["match_datetime"] + pd.Timedelta(hours=2)

    schedule["match_id"] = np.arange(1, len(schedule) + 1)
    schedule = schedule.loc[schedule["match_datetime"].notna()].copy()
    return schedule


def classify_with_schedule(real_df: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    classified = real_df.copy()
    classified["real_madrid_phase"] = "non_matchday"
    classified["phase_method"] = "exact_schedule"

    for _, match in schedule.iterrows():
        kickoff = match["match_datetime"]
        match_end = match["match_end_datetime"]
        windows = {
            "pre_match": (kickoff - pd.Timedelta(hours=48), kickoff - pd.Timedelta(hours=2)),
            "immediate_pre": (kickoff - pd.Timedelta(hours=2), kickoff),
            "live": (kickoff, match_end),
            "post_match": (match_end, match_end + pd.Timedelta(hours=3)),
            "cooldown": (match_end + pd.Timedelta(hours=3), match_end + pd.Timedelta(hours=48)),
        }
        for phase, (start, end) in windows.items():
            mask = (classified["post_datetime"] >= start) & (classified["post_datetime"] < end)
            classified.loc[mask, "real_madrid_phase"] = phase
            classified.loc[mask, "matchday_flag"] = True

    return classified


def classify_with_keywords(real_df: pd.DataFrame) -> pd.DataFrame:
    classified = real_df.copy()
    combined = (classified["caption_text"].fillna("") + " " + classified["hashtags"].fillna("")).str.lower()
    classified["phase_method"] = "keyword_heuristic"
    classified["real_madrid_phase"] = "non_matchday"
    classified.loc[combined.str.contains(PRE_MATCH_PATTERN, na=False), "real_madrid_phase"] = "pre_match"
    classified.loc[combined.str.contains(IMMEDIATE_PRE_PATTERN, na=False), "real_madrid_phase"] = "immediate_pre"
    classified.loc[combined.str.contains(LIVE_PATTERN, na=False), "real_madrid_phase"] = "live"
    classified.loc[combined.str.contains(POST_MATCH_PATTERN, na=False), "real_madrid_phase"] = "post_match"
    classified.loc[combined.str.contains(COOLDOWN_PATTERN, na=False), "real_madrid_phase"] = "cooldown"
    classified["matchday_flag"] = classified["matchday_flag"] | (classified["real_madrid_phase"] != "non_matchday")
    return classified


def real_madrid_analysis(df: pd.DataFrame, schedule_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    real_mask = df["club_name"].str.contains("real madrid", case=False, na=False)
    real_df = df.loc[real_mask].copy()
    schedule = load_match_schedule(schedule_path)

    if schedule is not None and not real_df.empty:
        real_df = classify_with_schedule(real_df, schedule)
        phase_method = "exact_schedule"
    else:
        real_df = classify_with_keywords(real_df)
        phase_method = "keyword_heuristic"

    df = df.copy()
    df["real_madrid_phase"] = "not_applicable"
    df["phase_method"] = np.where(real_mask, phase_method, "not_applicable")
    df.loc[real_df.index, "real_madrid_phase"] = real_df["real_madrid_phase"]
    df.loc[real_df.index, "phase_method"] = real_df["phase_method"]
    df.loc[real_df.index, "matchday_flag"] = real_df["matchday_flag"]

    phase_summary = (
        real_df.groupby("real_madrid_phase", dropna=False)
        .agg(
            post_count=("post_record_id", "nunique"),
            total_engagement=("total_engagement", "sum"),
            avg_engagement_rate=("engagement_rate", "mean"),
            avg_follower_engagement_rate=("follower_engagement_rate", "mean"),
            avg_amplification_rate=("amplification_rate", "mean"),
            avg_conversation_rate=("conversation_rate", "mean"),
            engagement_efficiency_per_phase=("total_engagement", "mean"),
        )
        .reset_index()
        .sort_values("engagement_efficiency_per_phase", ascending=False)
    )
    # matchday_engagement_uplift: percentage lift vs non-matchday baseline.
    # Formula: (phase_avg_engagement / non_matchday_avg_engagement) - 1
    non_md = real_df.loc[real_df["real_madrid_phase"] == "non_matchday", "total_engagement"]
    non_matchday_baseline = non_md.mean() if len(non_md) > 0 else np.nan
    phase_summary["non_matchday_baseline_avg"] = non_matchday_baseline
    if non_matchday_baseline and non_matchday_baseline > 0:
        phase_summary["matchday_engagement_uplift"] = (
            phase_summary["engagement_efficiency_per_phase"] / non_matchday_baseline
        ) - 1
    else:
        phase_summary["matchday_engagement_uplift"] = np.nan

    fatigue_daily = (
        real_df.groupby("post_date")
        .agg(
            post_count=("post_record_id", "nunique"),
            total_engagement=("total_engagement", "sum"),
            avg_engagement_rate=("engagement_rate", "mean"),
            avg_engagement_per_post=("total_engagement", "mean"),
        )
        .reset_index()
        .sort_values("post_date")
    )
    if not fatigue_daily.empty:
        high_frequency_threshold = fatigue_daily["post_count"].quantile(0.75)
        baseline_engagement = fatigue_daily["avg_engagement_per_post"].median()
        fatigue_daily["audience_fatigue_flag"] = (
            (fatigue_daily["post_count"] > high_frequency_threshold)
            & (fatigue_daily["avg_engagement_per_post"] < baseline_engagement)
        )
        fatigue_correlation = fatigue_daily[["post_count", "avg_engagement_per_post"]].corr().iloc[0, 1]
    else:
        fatigue_daily["audience_fatigue_flag"] = []
        fatigue_correlation = np.nan

    meta = {
        "phase_method": phase_method,
        "schedule_available": schedule is not None,
        "fatigue_correlation": None if pd.isna(fatigue_correlation) else float(fatigue_correlation),
    }
    return df, phase_summary, fatigue_daily, meta


def executive_insights(
    outputs: PipelineOutputs,
    output_dir: Path,
) -> None:
    club_summary = outputs.club_summary
    platform_summary = outputs.platform_summary
    content_summary = outputs.content_type_summary
    time_summary = outputs.time_summary
    real_phase_summary = outputs.real_madrid_phase_summary
    fatigue_daily = outputs.real_madrid_fatigue_daily
    metadata = outputs.metadata

    top_club = club_summary.sort_values("composite_z_score", ascending=False).iloc[0] if not club_summary.empty else None
    top_platform = (
        platform_summary.sort_values("platform_efficiency_index", ascending=False).iloc[0]
        if not platform_summary.empty
        else None
    )
    top_content = (
        content_summary.sort_values("format_efficiency_index", ascending=False).iloc[0]
        if not content_summary.empty
        else None
    )
    best_time = time_summary.sort_values("avg_effective_engagement_rate", ascending=False).iloc[0] if not time_summary.empty else None
    # Best matchday phase excludes non_matchday row for uplift reporting
    matchday_phases = real_phase_summary.loc[
        real_phase_summary["real_madrid_phase"] != "non_matchday"
    ] if not real_phase_summary.empty else real_phase_summary
    best_phase = (
        matchday_phases.sort_values("matchday_engagement_uplift", ascending=False).iloc[0]
        if not matchday_phases.empty
        else None
    )

    lines = [
        "# Executive Insights",
        "",
        "## Cross-club benchmarking",
    ]
    if top_club is not None:
        lines.append(
            f"- Strongest club benchmark: {top_club['club_name']} "
            f"composite_z={top_club['composite_z_score']:.2f}, "
            f"relative_performance_index={top_club['relative_performance_index']:.2f}, "
            f"avg_engagement_per_post={top_club['avg_engagement_per_post']:.0f}."
        )
    if top_platform is not None:
        lines.append(
            f"- Highest platform efficiency: {top_platform['platform']} "
            f"platform_efficiency_index={top_platform['platform_efficiency_index']:.2f}, "
            f"avg_follower_engagement_rate={top_platform['avg_follower_engagement_rate']:.4f}."
        )
    if top_content is not None:
        lines.append(
            f"- Best content format: {top_content['content_type']} "
            f"format_efficiency_index={top_content['format_efficiency_index']:.2f}, "
            f"avg_engagement_per_post={top_content['avg_engagement_per_post']:.0f}."
        )
    if best_time is not None:
        lines.append(
            f"- Best timing pocket: {best_time['day_of_week']} / hour={int(best_time['hour'])} "
            f"/ bucket={best_time['posting_time_bucket']} "
            f"avg_effective_engagement_rate={best_time['avg_effective_engagement_rate']:.4f}."
        )

    lines.extend(["", "## Real Madrid deep dive"])
    lines.append(f"- Matchday phase method used: {metadata['real_madrid']['phase_method']}.")
    if best_phase is not None:
        uplift_pct = (
            f"{best_phase['matchday_engagement_uplift'] * 100:.1f}%"
            if pd.notna(best_phase.get("matchday_engagement_uplift"))
            else "N/A"
        )
        lines.append(
            f"- Highest-efficiency Real Madrid phase: {best_phase['real_madrid_phase']} "
            f"efficiency={best_phase['engagement_efficiency_per_phase']:.0f}, "
            f"uplift vs non-matchday={uplift_pct}."
        )
    fatigue_corr = metadata["real_madrid"].get("fatigue_correlation")
    if fatigue_corr is not None:
        direction = "negative" if fatigue_corr < 0 else "positive"
        lines.append(
            f"- Audience fatigue signal: correlation between daily post volume and avg engagement per post is {fatigue_corr:.3f} ({direction})."
        )
    if not fatigue_daily.empty:
        fatigue_days = int(fatigue_daily["audience_fatigue_flag"].sum())
        lines.append(f"- Flagged high-frequency / low-efficiency days: {fatigue_days}.")

    lines.extend(["", "## Caveats"])
    for limitation in metadata["limitations"]:
        lines.append(f"- {limitation}")

    (output_dir / "executive_insights.md").write_text("\n".join(lines), encoding="utf-8")


def write_schedule_template(output_dir: Path) -> None:
    template = pd.DataFrame(
        columns=["match_datetime", "match_end_datetime", "opponent", "competition", "home_away"]
    )
    template.to_csv(output_dir / "real_madrid_match_schedule_template.csv", index=False)


def export_outputs(outputs: PipelineOutputs, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs.fact_posts.to_csv(output_dir / "fact_posts.csv", index=False)
    outputs.dim_club.to_csv(output_dir / "dim_club.csv", index=False)
    outputs.dim_platform.to_csv(output_dir / "dim_platform.csv", index=False)
    outputs.dim_time.to_csv(output_dir / "dim_time.csv", index=False)
    outputs.dim_content_type.to_csv(output_dir / "dim_content_type.csv", index=False)
    outputs.dim_language.to_csv(output_dir / "dim_language.csv", index=False)
    outputs.platform_summary.to_csv(output_dir / "platform_summary.csv", index=False)
    outputs.club_summary.to_csv(output_dir / "club_summary.csv", index=False)
    outputs.content_type_summary.to_csv(output_dir / "content_type_summary.csv", index=False)
    outputs.language_summary.to_csv(output_dir / "language_summary.csv", index=False)
    outputs.time_summary.to_csv(output_dir / "time_summary.csv", index=False)
    outputs.posting_frequency_summary.to_csv(output_dir / "posting_frequency_summary.csv", index=False)
    outputs.real_madrid_phase_summary.to_csv(output_dir / "real_madrid_phase_summary.csv", index=False)
    outputs.real_madrid_fatigue_daily.to_csv(output_dir / "real_madrid_fatigue_daily.csv", index=False)
    outputs.benchmarking_summary.to_csv(output_dir / "benchmarking_summary.csv", index=False)
    (output_dir / "pipeline_metadata.json").write_text(
        json.dumps(outputs.metadata, indent=2),
        encoding="utf-8",
    )
    write_schedule_template(output_dir)
    executive_insights(outputs, output_dir)


def build_metadata(df: pd.DataFrame, project_days: int, real_madrid_meta: dict, input_path: Path) -> dict:
    return {
        "input_file": str(input_path),
        "record_count": int(len(df)),
        "club_count": int(df["club_name"].nunique()),
        "platform_count": int(df["platform"].nunique()),
        "date_range": {
            "start": df["post_datetime"].min().isoformat(),
            "end": df["post_datetime"].max().isoformat(),
            "project_days": project_days,
        },
        "real_madrid": real_madrid_meta,
        "limitations": [
            "The raw source file does not contain native language or hashtag fields; hashtags are extracted from captions and language defaults to 'unknown' unless a language field is added upstream.",
            "The raw source file stores dates without timestamps, so hour-level analysis defaults to 00:00 and time-bucket outputs should be treated as structural placeholders until true timestamps are available.",
            "Views are platform-estimated and non-standardized across channels, so engagement-rate comparisons should be interpreted as directional rather than follower-normalized truth.",
            "Real Madrid phase classification uses exact match windows only when a schedule file is supplied; otherwise it falls back to caption/hashtag keyword heuristics.",
            "The source post_id field is not unique in the raw dataset, so fact_posts uses a composite hashed post_record_id to enforce one-row-per-post grain.",
        ],
    }


def run_pipeline(input_path: Path, output_dir: Path, schedule_path: Path) -> PipelineOutputs:
    raw_df = pd.read_csv(input_path, low_memory=False)
    standardized = standardize_columns(raw_df)
    enriched = enrich_features(standardized)
    enriched, real_phase_summary, fatigue_daily, real_meta = real_madrid_analysis(enriched, schedule_path)

    (
        platform_summary,
        club_summary,
        content_type_summary,
        language_summary,
        time_summary,
        posting_frequency_summary,
        benchmarking_summary,
    ) = build_summaries(enriched)

    project_days = int((enriched["post_datetime"].max().normalize() - enriched["post_datetime"].min().normalize()).days + 1)
    metadata = build_metadata(enriched, project_days, real_meta, input_path)

    (
        fact_posts,
        dim_club,
        dim_platform,
        dim_time,
        dim_content_type,
        dim_language,
    ) = build_star_schema(enriched)

    outputs = PipelineOutputs(
        fact_posts=fact_posts,
        dim_club=dim_club,
        dim_platform=dim_platform,
        dim_time=dim_time,
        dim_content_type=dim_content_type,
        dim_language=dim_language,
        platform_summary=platform_summary,
        club_summary=club_summary,
        benchmarking_summary=benchmarking_summary,
        content_type_summary=content_type_summary,
        language_summary=language_summary,
        time_summary=time_summary,
        posting_frequency_summary=posting_frequency_summary,
        real_madrid_phase_summary=real_phase_summary,
        real_madrid_fatigue_daily=fatigue_daily,
        metadata=metadata,
    )
    export_outputs(outputs, output_dir)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a dashboard-ready social media analytics model.")
    parser.add_argument(
        "--input",
        default="Dataset_Social_Media_Analytics.csv",
        help="Path to the raw social media CSV export.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory where fact, dimension, summary, and insight files will be written.",
    )
    parser.add_argument(
        "--schedule",
        default="real_madrid_match_schedule.csv",
        help="Optional Real Madrid match schedule CSV with at least match_datetime and optional match_end_datetime.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    schedule_path = Path(args.schedule)

    outputs = run_pipeline(input_path, output_dir, schedule_path)
    print(
        json.dumps(
            {
                "records": outputs.metadata["record_count"],
                "clubs": outputs.metadata["club_count"],
                "platforms": outputs.metadata["platform_count"],
                "output_dir": str(output_dir.resolve()),
                "real_madrid_phase_method": outputs.metadata["real_madrid"]["phase_method"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()