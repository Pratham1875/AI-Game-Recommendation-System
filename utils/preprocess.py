from __future__ import annotations

import re

import numpy as np
import pandas as pd


RAW_COLUMNS = [
    "app_id",
    "name",
    "release_date",
    "estimated_owners",
    "peak_ccu",
    "required_age",
    "price",
    "discount",
    "dlc_count",
    "about_the_game",
    "supported_languages",
    "full_audio_languages",
    "reviews",
    "header_image",
    "website",
    "support_url",
    "support_email",
    "windows",
    "mac",
    "linux",
    "metacritic_score",
    "metacritic_url",
    "user_score",
    "positive",
    "negative",
    "score_rank",
    "achievements",
    "recommendations",
    "notes",
    "average_playtime_forever",
    "average_playtime_two_weeks",
    "median_playtime_forever",
    "median_playtime_two_weeks",
    "developers",
    "publishers",
    "categories",
    "genres",
    "tags",
    "screenshots",
    "movies",
]

MULTI_VALUE_COLUMNS = [
    "developers",
    "publishers",
    "categories",
    "genres",
    "tags",
    "supported_languages",
    "full_audio_languages",
]


def load_raw_games(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(
        csv_path,
        names=RAW_COLUMNS,
        header=0,
        index_col=False,
        encoding="latin1",
        on_bad_lines="skip",
    )


def _clean_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text in {"[]", "nan", "None"}:
        return ""
    text = text.replace("[", "").replace("]", "").replace("'", "")
    text = text.replace('"', "")
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-zA-Z0-9,+ ]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def _normalize_multi_value(value: object) -> str:
    text = _clean_text(value)
    if not text:
        return ""
    parts = [part.strip().replace(" ", "_") for part in text.split(",") if part.strip()]
    return " ".join(parts)


def _owners_to_midpoint(value: object) -> float:
    text = str(value).replace(",", "").strip()
    if "-" not in text:
        return 0.0
    low, high = [item.strip() for item in text.split("-", maxsplit=1)]
    try:
        return (float(low) + float(high)) / 2
    except ValueError:
        return 0.0


def _build_feature_text(row: pd.Series) -> str:
    fields = [
        row["genres"],
        row["tags"],
        row["categories"],
        row["developers"],
        row["publishers"],
        row["platforms"],
        row["backlog_bucket"],
        row["price_bucket"],
        row["about_the_game"],
    ]
    return " ".join(part for part in fields if part).strip()


def preprocess_games(csv_path: str, max_games: int = 6000) -> pd.DataFrame:
    df = load_raw_games(csv_path).copy()

    numeric_columns = [
        "app_id",
        "price",
        "discount",
        "dlc_count",
        "positive",
        "negative",
        "recommendations",
        "average_playtime_forever",
        "average_playtime_two_weeks",
        "median_playtime_forever",
        "median_playtime_two_weeks",
        "metacritic_score",
        "user_score",
        "peak_ccu",
        "required_age",
        "achievements",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

    for column in ["windows", "mac", "linux"]:
        df[column] = df[column].astype(str).str.lower().eq("true")

    df["name"] = df["name"].astype(str).str.strip()
    df = df[df["name"].ne("")]

    for column in MULTI_VALUE_COLUMNS:
        df[column] = df[column].apply(_normalize_multi_value)

    df["about_the_game"] = df["about_the_game"].apply(_clean_text)
    df["estimated_owners_mid"] = df["estimated_owners"].apply(_owners_to_midpoint)
    df["total_reviews"] = df["positive"] + df["negative"]
    df["positive_ratio"] = np.where(
        df["total_reviews"] > 0,
        df["positive"] / df["total_reviews"],
        0.50,
    )

    median_hours = df["median_playtime_forever"] / 60
    average_hours = df["average_playtime_forever"] / 60
    df["estimated_hours"] = median_hours.where(median_hours > 0, average_hours)
    df["estimated_hours"] = df["estimated_hours"].replace(0, np.nan)

    df["backlog_bucket"] = np.select(
        [
            df["estimated_hours"].le(10),
            df["estimated_hours"].le(30),
            df["estimated_hours"].gt(30),
        ],
        ["short_game", "medium_game", "long_game"],
        default="unknown_length",
    )

    df["price_bucket"] = np.select(
        [df["price"].eq(0), df["price"].le(15), df["price"].gt(15)],
        ["free_to_play", "budget_friendly", "premium_game"],
        default="premium_game",
    )

    df["platforms"] = (
        pd.Series(np.where(df["windows"], "windows ", ""), index=df.index)
        + pd.Series(np.where(df["mac"], "mac ", ""), index=df.index)
        + pd.Series(np.where(df["linux"], "linux ", ""), index=df.index)
    ).str.strip()

    popularity_signal = (
        np.log1p(df["recommendations"] * 3 + df["positive"] + df["estimated_owners_mid"] / 1000)
        + np.log1p(df["peak_ccu"])
    )
    popularity_signal = popularity_signal / max(popularity_signal.max(), 1)

    depth_signal = np.log1p(df["average_playtime_forever"]) / max(
        np.log1p(df["average_playtime_forever"]).max(),
        1,
    )
    df["quality_score"] = (
        df["positive_ratio"] * 0.50
        + popularity_signal * 0.35
        + depth_signal * 0.15
    )

    df["feature_text"] = df.apply(_build_feature_text, axis=1)
    df = df[df["feature_text"].str.len() > 0]
    df = df.sort_values(
        by=["quality_score", "recommendations", "positive"],
        ascending=False,
    )
    df = df.drop_duplicates(subset="name", keep="first")
    df = df.head(max_games).reset_index(drop=True)

    return df
