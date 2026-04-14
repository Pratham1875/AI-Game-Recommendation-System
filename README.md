# AI Game Recommendation System

This project is a college-assignment-friendly AI game recommendation system built with Python and Streamlit. It helps players decide what to play next from their backlog and also discover new games based on genres, tags, and other metadata.

## Project Structure

```text
AI Game Recommendation System/
|-- app.py
|-- requirements.txt
|-- README.md
|-- data/
|   `-- games.csv
|-- models/
|   `-- recommender.py
|-- utils/
|   |-- helper.py
|   `-- preprocess.py
`-- notebooks/
    `-- exploration.ipynb
```

## What Each File Does

- `app.py`: Streamlit frontend for selecting games, setting filters, and viewing recommendations.
- `utils/preprocess.py`: Loads the Steam dataset, fixes the broken CSV schema, cleans metadata, and prepares features.
- `models/recommender.py`: Builds the TF-IDF model and returns recommendations using cosine similarity.
- `utils/helper.py`: Contains formatting helpers for displaying game cards in the UI.
- `data/games.csv`: Raw dataset used for training and recommendations.

## Recommendation Logic

1. Load and clean the dataset.
2. Combine genres, tags, categories, developers, publishers, platforms, and description into one feature.
3. Convert the text feature into vectors using TF-IDF.
4. Use cosine similarity to recommend games similar to a selected title or user preferences.

## Features

- Recommend games similar to a game the user already likes.
- Discover new games using preferred genres and tags.
- Chatbot-style free-text recommendation flow.
- Fallback suggestions when the exact requested game is outside the dataset.
- Filter by budget.
- Filter by backlog-friendly playtime.
- Filter by platform.

## How To Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Enable Internet Search With RAWG

To let the chatbot search for games that are missing from the local dataset, add a RAWG API key.

Windows PowerShell:

```powershell
$env:RAWG_API_KEY="your_api_key_here"
streamlit run app.py
```

You can also add it to Streamlit secrets:

```toml
RAWG_API_KEY = "your_api_key_here"
```

When the key is present, the chatbot can search the internet for newer or missing games and return recommendations that are not limited to `games.csv`.

## Future Improvements

- Add collaborative filtering with user ratings.
- Save user history and build more personal recommendations.
- Add charts for genre trends, scores, and playtime.
- Deploy the project on Streamlit Cloud.
