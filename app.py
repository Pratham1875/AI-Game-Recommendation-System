from __future__ import annotations

import os

import streamlit as st

from models.recommender import recommend_from_preferences, recommend_similar_games, train_recommender
from utils.chatbot import build_chat_response
from utils.helper import dict_to_card, get_option_values, row_to_card
from utils.preprocess import preprocess_games


st.set_page_config(page_title="AI Game Recommendation System", layout="wide")

@st.cache_data(show_spinner=False)
def load_games():
    return preprocess_games("data/games.csv")


@st.cache_resource(show_spinner=False)
def load_model():
    games = load_games()
    vectorizer, matrix = train_recommender(games)
    return vectorizer, matrix


def render_card(card: dict[str, str]) -> None:
    with st.container(border=True):
        if card["image"]:
            st.image(card["image"], use_container_width=True)
        st.subheader(card["name"])
        st.caption(card["genre"])
        st.write(card["why"])
        st.write(f"Price: {card['price']}")
        st.write(f"Estimated playtime: {card['playtime']}")
        st.write(f"Platforms: {card['platforms']}")
        st.write(card["rating"])


def get_rawg_api_key() -> str | None:
    secret_key = None
    try:
        secret_key = st.secrets.get("RAWG_API_KEY")
    except Exception:
        secret_key = None
    return secret_key or os.getenv("RAWG_API_KEY")


games_df = load_games()
vectorizer, tfidf_matrix = load_model()
rawg_api_key = get_rawg_api_key()

genre_options = get_option_values(games_df, "genres", limit=30)
tag_options = get_option_values(games_df, "tags", limit=40)

st.title("AI Game Recommendation System")
st.write(
    "Find what to play next from your backlog or discover something new using a "
    "content-based recommendation engine built with Python and Streamlit."
)

with st.sidebar:
    st.header("Filters")
    recommendation_count = st.slider("Number of recommendations", min_value=5, max_value=15, value=8)
    max_price = st.slider("Maximum price ($)", min_value=0, max_value=60, value=30)
    hour_options = {
        "Any length": None,
        "Under 10 hours": 10,
        "Under 20 hours": 20,
        "Under 40 hours": 40,
    }
    selected_hour_label = st.selectbox("Backlog-friendly playtime", options=list(hour_options.keys()))
    selected_platforms = st.multiselect("Platforms", options=["windows", "mac", "linux"], default=["windows"])
    st.divider()
    st.subheader("Internet Search")
    if rawg_api_key:
        st.success("RAWG API key detected. Chat can use internet fallback.")
    else:
        st.info("Add `RAWG_API_KEY` in environment variables or Streamlit secrets to enable internet recommendations.")

col1, col2, col3 = st.columns(3)
col1.metric("Prepared games", f"{len(games_df):,}")
col2.metric("Unique genres", f"{len(genre_options)}")
col3.metric("Unique tags used", f"{len(tag_options)}")

tab1, tab2, tab3, tab4 = st.tabs(["Play Next", "Try Something New", "Chat Assistant", "Project Notes"])

with tab1:
    st.subheader("Recommend games based on one you already like")
    selected_game = st.selectbox("Choose a game from the dataset", options=sorted(games_df["name"].tolist()))

    if st.button("Recommend similar games", type="primary", use_container_width=True):
        recommendations = recommend_similar_games(
            selected_game,
            games_df,
            vectorizer,
            tfidf_matrix,
            top_n=recommendation_count,
            max_price=max_price,
            max_hours=hour_options[selected_hour_label],
            platforms=selected_platforms,
        )
        if recommendations.empty:
            st.warning("No games matched the current filters. Try relaxing the price or playtime limits.")
        else:
            for _, row in recommendations.iterrows():
                render_card(row_to_card(row))

with tab2:
    st.subheader("Discover new games from your taste")
    selected_genres = st.multiselect("Preferred genres", options=genre_options)
    selected_tags = st.multiselect("Preferred tags", options=tag_options)

    if st.button("Find something new", use_container_width=True):
        try:
            recommendations = recommend_from_preferences(
                selected_genres,
                selected_tags,
                games_df,
                vectorizer,
                tfidf_matrix,
                top_n=recommendation_count,
                max_price=max_price,
                max_hours=hour_options[selected_hour_label],
                platforms=selected_platforms,
            )
            if recommendations.empty:
                st.warning("No games matched the current filters. Try broader genre or tag selections.")
            else:
                for _, row in recommendations.iterrows():
                    render_card(row_to_card(row))
        except ValueError as error:
            st.info(str(error))

with tab3:
    st.subheader("Ask the recommendation chatbot")
    st.write(
        "Try prompts like `something like CAIRN`, "
        "`recommend a free action game`, or `I want a cozy indie game for Linux`."
    )

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": (
                    "Tell me a game you like or describe your mood, and I'll suggest what to play next."
                ),
            }
        ]

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("cards"):
                for card in message["cards"]:
                    render_card(card)

    prompt = st.chat_input("Ask for a recommendation")
    if prompt:
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        reply, recommendations, online_cards = build_chat_response(
            prompt,
            games_df,
            vectorizer,
            tfidf_matrix,
            genre_options,
            tag_options,
            rawg_api_key=rawg_api_key,
            top_n=recommendation_count,
        )
        cards = [row_to_card(row) for _, row in recommendations.iterrows()]
        if online_cards:
            cards = [dict_to_card(item) for item in online_cards]

        with st.chat_message("assistant"):
            st.markdown(reply)
            for card in cards:
                render_card(card)

        st.session_state.chat_messages.append(
            {
                "role": "assistant",
                "content": reply,
                "cards": cards,
            }
        )

with tab4:
    st.subheader("How this works")
    st.markdown(
        """
- The dataset is cleaned in `utils/preprocess.py`.
- Game metadata such as genres, tags, categories, studios, platforms, and description are combined into one feature text.
- `models/recommender.py` uses TF-IDF and cosine similarity to find similar games.
- Streamlit provides two user flows:
- `Play Next`: recommend games similar to one title you already know.
- `Try Something New`: recommend titles from preferred genres and tags.
- `Chat Assistant`: can use RAWG internet search for games missing from the local dataset.
        """
    )
