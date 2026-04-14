from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


def train_recommender(df: pd.DataFrame) -> tuple[TfidfVectorizer, object]:
    vectorizer = TfidfVectorizer(stop_words="english", max_features=12000, ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(df["feature_text"])
    return vectorizer, matrix


def _apply_filters(
    df: pd.DataFrame,
    max_price: float | None = None,
    max_hours: float | None = None,
    platforms: list[str] | None = None,
) -> pd.DataFrame:
    filtered = df.copy()

    if max_price is not None:
        filtered = filtered[filtered["price"] <= max_price]

    if max_hours is not None:
        filtered = filtered[
            filtered["estimated_hours"].isna() | (filtered["estimated_hours"] <= max_hours)
        ]

    if platforms:
        platform_set = {platform.lower() for platform in platforms}
        mask = filtered.apply(
            lambda row: any(row.get(platform, False) for platform in platform_set),
            axis=1,
        )
        filtered = filtered[mask]

    return filtered


def recommend_similar_games(
    game_name: str,
    df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    matrix: object,
    top_n: int = 10,
    max_price: float | None = None,
    max_hours: float | None = None,
    platforms: list[str] | None = None,
) -> pd.DataFrame:
    del vectorizer
    matches = df[df["name"].str.lower() == game_name.lower()]
    if matches.empty:
        raise ValueError(f"Game '{game_name}' was not found in the prepared dataset.")

    selected_index = matches.index[0]
    similarity_scores = linear_kernel(matrix[selected_index], matrix).flatten()

    result = df.copy()
    result["similarity"] = similarity_scores
    result = result[result.index != selected_index]
    result = _apply_filters(result, max_price=max_price, max_hours=max_hours, platforms=platforms)
    result = result.sort_values(
        by=["similarity", "quality_score", "recommendations", "positive"],
        ascending=False,
    ).head(top_n)

    base_game = matches.iloc[0]
    result["why_recommended"] = result.apply(
        lambda row: (
            f"Matches {base_game['name']} through {row['genres'].replace('_', ', ')} "
            f"and overlapping tags."
        ),
        axis=1,
    )
    return result.reset_index(drop=True)


def recommend_from_preferences(
    preferred_genres: list[str],
    preferred_tags: list[str],
    df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    matrix: object,
    top_n: int = 10,
    max_price: float | None = None,
    max_hours: float | None = None,
    platforms: list[str] | None = None,
) -> pd.DataFrame:
    query_parts = []
    query_parts.extend(item.replace(" ", "_").lower() for item in preferred_genres)
    query_parts.extend(item.replace(" ", "_").lower() for item in preferred_tags)
    query_text = " ".join(query_parts).strip()

    if not query_text:
        raise ValueError("Please select at least one genre or tag to discover new games.")

    query_vector = vectorizer.transform([query_text])
    similarity_scores = linear_kernel(query_vector, matrix).flatten()

    result = df.copy()
    result["similarity"] = similarity_scores
    result = _apply_filters(result, max_price=max_price, max_hours=max_hours, platforms=platforms)
    result = result.sort_values(
        by=["similarity", "quality_score", "recommendations", "positive"],
        ascending=False,
    ).head(top_n)

    readable_genres = ", ".join(preferred_genres) if preferred_genres else "your selected genres"
    result["why_recommended"] = result.apply(
        lambda row: f"Strong fit for {readable_genres} with a solid quality score.",
        axis=1,
    )
    return result.reset_index(drop=True)
