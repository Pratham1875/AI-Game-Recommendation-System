from __future__ import annotations

from functools import lru_cache
from urllib.parse import quote_plus
from urllib.request import urlopen
import json


RAWG_BASE_URL = "https://api.rawg.io/api"


@lru_cache(maxsize=128)
def _fetch_json(url: str) -> dict:
    with urlopen(url, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def _safe_name_list(items: list[dict] | None, key: str = "name") -> list[str]:
    if not items:
        return []
    return [str(item.get(key, "")).strip() for item in items if item.get(key)]


def _normalize_game(result: dict) -> dict:
    genres = _safe_name_list(result.get("genres"))
    platforms = []
    for platform_item in result.get("platforms", []):
        platform_data = platform_item.get("platform", {})
        name = platform_data.get("name")
        if name:
            platforms.append(str(name))

    stores = []
    for store_item in result.get("stores", []):
        store_data = store_item.get("store", {})
        name = store_data.get("name")
        if name:
            stores.append(str(name))

    return {
        "name": result.get("name", "Unknown"),
        "genre": ", ".join(genres) if genres else "Mixed",
        "price": "Check store",
        "playtime": "Unknown",
        "rating": f"RAWG rating: {result.get('rating', 0):.1f}/5 from {result.get('ratings_count', 0):,} ratings",
        "image": result.get("background_image", ""),
        "why": "",
        "platforms": ", ".join(platforms) if platforms else "Not listed",
        "genres": genres,
        "tags": _safe_name_list(result.get("tags")),
        "stores": stores,
        "released": result.get("released", "Unknown"),
        "rawg_slug": result.get("slug", ""),
    }


def search_game_online(game_name: str, api_key: str) -> dict | None:
    search_url = (
        f"{RAWG_BASE_URL}/games?key={quote_plus(api_key)}&search={quote_plus(game_name)}"
        "&page_size=5"
    )
    payload = _fetch_json(search_url)
    results = payload.get("results", [])
    if not results:
        return None
    return _normalize_game(results[0])


def recommend_games_online(
    game_name: str,
    api_key: str,
    page_size: int = 6,
) -> tuple[dict | None, list[dict]]:
    base_game = search_game_online(game_name, api_key)
    if not base_game:
        return None, []

    query_parts = []
    if base_game["genres"]:
        query_parts.extend(base_game["genres"][:2])
    if base_game["tags"]:
        query_parts.extend(base_game["tags"][:3])

    if query_parts:
        search_term = " ".join(query_parts)
    else:
        search_term = base_game["name"]

    recommendation_url = (
        f"{RAWG_BASE_URL}/games?key={quote_plus(api_key)}&search={quote_plus(search_term)}"
        f"&page_size={page_size * 3}&ordering=-rating"
    )
    payload = _fetch_json(recommendation_url)
    results = payload.get("results", [])

    recommendations: list[dict] = []
    for result in results:
        candidate = _normalize_game(result)
        if candidate["name"].lower() == base_game["name"].lower():
            continue
        candidate["why"] = (
            f"Found online from RAWG using overlapping genres/tags with {base_game['name']}."
        )
        recommendations.append(candidate)
        if len(recommendations) >= page_size:
            break

    return base_game, recommendations
