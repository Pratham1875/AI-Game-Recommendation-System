from __future__ import annotations

import math

import pandas as pd


def format_hours(hours: float) -> str:
    if pd.isna(hours) or hours <= 0:
        return "Unknown"
    if hours < 1:
        return f"{round(hours * 60)} mins"
    if hours < 10:
        return f"{hours:.1f} hrs"
    return f"{round(hours)} hrs"


def format_price(price: float) -> str:
    if pd.isna(price):
        return "Unknown"
    if price == 0:
        return "Free"
    return f"${price:.2f}"


def format_rating(row: pd.Series) -> str:
    total_reviews = int(row.get("total_reviews", 0))
    ratio = float(row.get("positive_ratio", 0.0)) * 100
    if total_reviews == 0:
        return "No user reviews"
    return f"{ratio:.0f}% positive from {total_reviews:,} reviews"


def get_option_values(df: pd.DataFrame, column: str, limit: int = 40) -> list[str]:
    counts: dict[str, int] = {}
    for value in df[column].dropna():
        for item in str(value).split():
            cleaned = item.replace("_", " ").strip()
            if cleaned:
                counts[cleaned] = counts.get(cleaned, 0) + 1

    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [name for name, _ in ranked[:limit]]


def row_to_card(row: pd.Series) -> dict[str, str]:
    estimated_hours = float(row["estimated_hours"]) if pd.notna(row["estimated_hours"]) else float("nan")
    return {
        "name": row["name"],
        "genre": row["genres"].replace("_", ", ") if row["genres"] else "Mixed",
        "price": format_price(float(row["price"])),
        "playtime": format_hours(estimated_hours) if not math.isnan(estimated_hours) else "Unknown",
        "rating": format_rating(row),
        "image": row.get("header_image", ""),
        "why": row.get("why_recommended", ""),
        "platforms": row.get("platforms", "").replace(" ", ", ").title() or "Not listed",
    }


def dict_to_card(item: dict) -> dict[str, str]:
    return {
        "name": item.get("name", "Unknown"),
        "genre": item.get("genre", "Mixed"),
        "price": item.get("price", "Unknown"),
        "playtime": item.get("playtime", "Unknown"),
        "rating": item.get("rating", "No rating"),
        "image": item.get("image", ""),
        "why": item.get("why", ""),
        "platforms": item.get("platforms", "Not listed"),
    }
