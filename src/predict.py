#!/usr/bin/env python3
"""Predict an IMDb movie rating using the saved scikit-learn pipeline."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "model" / "best_movie_rating_model.joblib"

MODEL_COLUMNS = [
    "Year",
    "Duration",
    "Votes",
    "LogVotes",
    "GenreCount",
    "Genre",
    "PrimaryGenre",
    "Director",
    "Actor 1",
    "Actor 2",
    "Actor 3",
]


def extract_number(value: Any) -> float:
    if value is None:
        return np.nan

    cleaned = str(value).strip().replace(",", "")
    match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    return float(match.group(0)) if match else np.nan


def clean_category(value: Any) -> str:
    cleaned = "" if value is None else str(value).strip()
    return cleaned if cleaned else "Unknown"


def build_input(
    year: Any,
    duration: Any,
    genre: Any,
    votes: Any,
    director: Any,
    actor_1: Any,
    actor_2: Any,
    actor_3: Any,
) -> pd.DataFrame:
    genre_value = clean_category(genre)
    genre_parts = [
        item.strip()
        for item in genre_value.split(",")
        if item.strip()
    ]

    votes_value = extract_number(votes)

    row = {
        "Year": extract_number(year),
        "Duration": extract_number(duration),
        "Votes": votes_value,
        "LogVotes": (
            np.log1p(max(votes_value, 0.0))
            if not np.isnan(votes_value)
            else np.nan
        ),
        "GenreCount": len(genre_parts) if genre_value != "Unknown" else 0,
        "Genre": genre_value,
        "PrimaryGenre": genre_parts[0] if genre_parts else "Unknown",
        "Director": clean_category(director),
        "Actor 1": clean_category(actor_1),
        "Actor 2": clean_category(actor_2),
        "Actor 3": clean_category(actor_3),
    }

    return pd.DataFrame([row], columns=MODEL_COLUMNS)


def predict_rating(
    model: Any,
    year: Any,
    duration: Any,
    genre: Any,
    votes: Any,
    director: Any = "Unknown",
    actor_1: Any = "Unknown",
    actor_2: Any = "Unknown",
    actor_3: Any = "Unknown",
) -> float:
    movie = build_input(
        year=year,
        duration=duration,
        genre=genre,
        votes=votes,
        director=director,
        actor_1=actor_1,
        actor_2=actor_2,
        actor_3=actor_3,
    )

    prediction = float(model.predict(movie)[0])
    return round(float(np.clip(prediction, 1.0, 10.0)), 2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict an Indian movie's IMDb rating."
    )
    parser.add_argument("--year", required=True)
    parser.add_argument("--duration", required=True)
    parser.add_argument("--genre", required=True)
    parser.add_argument("--votes", required=True)
    parser.add_argument("--director", default="Unknown")
    parser.add_argument("--actor-1", default="Unknown")
    parser.add_argument("--actor-2", default="Unknown")
    parser.add_argument("--actor-3", default="Unknown")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved model was not found at: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    result = predict_rating(
        model=model,
        year=args.year,
        duration=args.duration,
        genre=args.genre,
        votes=args.votes,
        director=args.director,
        actor_1=args.actor_1,
        actor_2=args.actor_2,
        actor_3=args.actor_3,
    )

    print(f"Predicted IMDb rating: {result}/10")


if __name__ == "__main__":
    main()
