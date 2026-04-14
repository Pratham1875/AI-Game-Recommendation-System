from __future__ import annotations

from difflib import get_close_matches
import re

import pandas as pd

from models.recommender import recommend_from_preferences, recommend_similar_games
from utils.online_search import recommend_games_online, search_game_online


def _extract_terms(message: str, options: list[str]) -> list[str]:
    lowered = f" {message.lower()} "
    matches: list[str] = []
    for option in options:
        token = option.lower()
        if f" {token} " in lowered:
            matches.append(option)
    return matches


def _detect_hours(message: str) -> float | None:
    lowered = message.lower()
    if "short" in lowered or "quick" in lowered:
        return 10
    if "medium" in lowered:
        return 20
    if "long" in lowered:
        return 40
    return None


def _detect_price(message: str) -> float | None:
    lowered = message.lower()
    if "free" in lowered:
        return 0
    if "cheap" in lowered or "budget" in lowered:
        return 15
    return None


def _detect_platforms(message: str) -> list[str]:
    lowered = message.lower()
    platforms = [platform for platform in ["windows", "mac", "linux"] if platform in lowered]
    return platforms or ["windows"]


def _find_known_game(message: str, game_names: list[str]) -> str | None:
    lowered_names = {name.lower(): name for name in game_names}

    for name in game_names:
        if name.lower() in message.lower():
            return name

    quoted_parts = []
    current = []
    in_quotes = False
    for char in message:
        if char == '"':
            if in_quotes and current:
                quoted_parts.append("".join(current).strip())
                current = []
            in_quotes = not in_quotes
            continue
        if in_quotes:
            current.append(char)

    for part in quoted_parts:
        exact = lowered_names.get(part.lower())
        if exact:
            return exact
        close = get_close_matches(part.lower(), lowered_names.keys(), n=1, cutoff=0.75)
        if close:
            return lowered_names[close[0]]

    words = [word for word in message.replace(",", " ").split() if len(word) > 2]
    joined = " ".join(words[-5:])
    close = get_close_matches(joined.lower(), lowered_names.keys(), n=1, cutoff=0.82)
    if close:
        return lowered_names[close[0]]

    return None


def _extract_candidate_title(message: str) -> str | None:
    patterns = [
        r"game called\s+(.+?)(?:\?|$)",
        r"similar to\s+(.+?)(?:\?|$)",
        r"like\s+(.+?)(?:\?|$)",
        r"played\s+(.+?)(?:\?|$)",
        r"completed\s+(.+?)(?:\?|$)",
    ]
    lowered = message.strip()
    for pattern in patterns:
        match = re.search(pattern, lowered, flags=re.IGNORECASE)
        if match:
            candidate = match.group(1).strip(" .,!?:;\"'")
            if len(candidate) >= 2:
                return candidate
    return None


def build_chat_response(
    message: str,
    df: pd.DataFrame,
    vectorizer: object,
    matrix: object,
    genre_options: list[str],
    tag_options: list[str],
    rawg_api_key: str | None = None,
    top_n: int = 5,
) -> tuple[str, pd.DataFrame, list[dict]]:
    clean_message = message.strip()
    if not clean_message:
        return "Tell me what kind of game you want to play, and I'll suggest something.", pd.DataFrame(), []

    game_names = df["name"].tolist()
    matched_game = _find_known_game(clean_message, game_names)
    candidate_title = _extract_candidate_title(clean_message) or clean_message
    detected_genres = _extract_terms(clean_message, genre_options)
    detected_tags = _extract_terms(clean_message, tag_options)
    max_hours = _detect_hours(clean_message)
    max_price = _detect_price(clean_message)
    platforms = _detect_platforms(clean_message)

    if rawg_api_key:
        try:
            online_base_game, online_recommendations = recommend_games_online(
                candidate_title,
                rawg_api_key,
                page_size=top_n,
            )
            if online_base_game and online_recommendations:
                reply = (
                    f"I found `{online_base_game['name']}` online and used internet metadata to suggest "
                    "similar games, so these results are not limited by the local dataset."
                )
                return reply, pd.DataFrame(), online_recommendations
        except Exception:
            pass

    if matched_game:
        recommendations = recommend_similar_games(
            matched_game,
            df,
            vectorizer,
            matrix,
            top_n=top_n,
            max_price=max_price,
            max_hours=max_hours,
            platforms=platforms,
        )
        reply = (
            f"I found `{matched_game}` in the dataset, so I recommended similar games. "
            "If you want, you can also mention things like `short`, `free`, `budget`, "
            "`Action`, or `Open World` to make the results more specific."
        )
        return reply, recommendations, []

    if detected_genres or detected_tags:
        recommendations = recommend_from_preferences(
            detected_genres,
            detected_tags,
            df,
            vectorizer,
            matrix,
            top_n=top_n,
            max_price=max_price,
            max_hours=max_hours,
            platforms=platforms,
        )
        reason_parts = []
        if detected_genres:
            reason_parts.append(f"genres: {', '.join(detected_genres)}")
        if detected_tags:
            reason_parts.append(f"tags: {', '.join(detected_tags)}")
        reply = (
            "I could not find that exact title in the dataset, so I switched to preference-based "
            f"recommendation using {' and '.join(reason_parts)}."
        )
        if rawg_api_key:
            try:
                online_game = search_game_online(candidate_title, rawg_api_key)
                if online_game:
                    reply = (
                        f"I found `{online_game['name']}` online, but instead of forcing weak title matching "
                        f"I used your preferences from {' and '.join(reason_parts)} for the suggestions."
                    )
            except Exception:
                pass
        return reply, recommendations, []

    top_games = df.sort_values(
        by=["quality_score", "recommendations", "positive"],
        ascending=False,
    ).head(top_n).copy()
    top_games["why_recommended"] = "Popular high-quality fallback pick from the prepared dataset."
    reply = (
        "I could not match that exact game in the dataset yet. I'm showing fallback picks from the local data. "
        "Add a RAWG API key to enable internet-based game lookup for newer or missing titles."
    )
    return reply, top_games.reset_index(drop=True), []
