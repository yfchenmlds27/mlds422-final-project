"""Feature engineering.

All functions take a split (train or test) and return features built ONLY from
information that is known before a movie is released. Anything learned from
data (genre list, fill values) is learned on the training set and passed in,
so the exact same transformation is applied to train and test.
"""
import re

import numpy as np
import pandas as pd

KID_FRIENDLY = {"G", "PG"}
SEQUEL_PATTERN = re.compile(r"(?:\b(?:II|III|IV|VI)\b|\b[2-9]\b|\bPart\s|\bChapter\s)", re.IGNORECASE)


def genre_column_name(genre):
    return "genre_" + re.sub(r"[^0-9a-zA-Z]+", "_", genre).strip("_").lower()


# ---------------------------------------------------------------- Q12: base features
def build_base_features(split_df, genres, genre_list):
    """movie_id, movie_title, runtime, kid_friendly and one dummy per training genre."""
    out = split_df[["movie_id", "movie_title", "runtime_in_minutes"]].copy()
    out["kid_friendly"] = split_df["rating"].isin(KID_FRIENDLY).astype(int)

    g = genres[genres["movie_id"].isin(out["movie_id"]) & genres["genre"].isin(genre_list)]
    dummies = pd.crosstab(g["movie_id"], g["genre"]).clip(upper=1)
    dummies = dummies.reindex(columns=genre_list, fill_value=0)  # same columns for train & test
    dummies.columns = [genre_column_name(c) for c in dummies.columns]

    out = out.merge(dummies, left_on="movie_id", right_index=True, how="left")
    out[dummies.columns] = out[dummies.columns].fillna(0).astype(int)
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- director history
def prior_director_pairs(movies, movie_directors):
    """Every (movie, earlier movie by the same director) pair.

    'Earlier' = strictly earlier theater date, so a movie never sees itself or
    anything released on/after its own release. Co-directed earlier movies are
    counted once per movie.
    """
    dated = movies[["movie_id", "in_theaters_date", "critic_rating"]].dropna(subset=["in_theaters_date"])
    md = movie_directors.merge(dated, on="movie_id")
    pairs = md.merge(md, on="director_id", suffixes=("", "_prior"))
    pairs = pairs[pairs["in_theaters_date_prior"] < pairs["in_theaters_date"]]
    return pairs.drop_duplicates(["movie_id", "movie_id_prior"])


def director_experience(movies, movie_directors):
    """Number of earlier theatrical releases by the movie's director(s). Known pre-release."""
    pairs = prior_director_pairs(movies, movie_directors)
    counts = pairs.groupby("movie_id")["movie_id_prior"].nunique()
    return movies["movie_id"].map(counts).fillna(0).astype(int).rename("director_experience")


# ---------------------------------------------------------------- Q13: engineered features
def add_engineered_features(feat, split_df, director_exp):
    """Add the three engineered features (plus helper columns used in later models)."""
    feat = feat.copy()
    info = split_df.set_index("movie_id")
    month = feat["movie_id"].map(info["in_theaters_date"]).dt.month

    # 1) Awards-season release: studios schedule prestige films for Oct-Dec
    feat["awards_season_release"] = month.isin([10, 11, 12]).astype(int)
    # 2) Director experience: how many films the director(s) released before this one
    feat["director_experience"] = feat["movie_id"].map(director_exp).fillna(0).astype(int)
    # 3) Sequel indicator from the title (e.g. 'II', '2', 'Part', 'Chapter')
    feat["is_sequel"] = feat["movie_title"].fillna("").str.contains(SEQUEL_PATTERN).astype(int)

    # Extra columns for model 6 (more detail than kid_friendly alone)
    rating = feat["movie_id"].map(info["rating"])
    feat["rating_r"] = (rating == "R").astype(int)
    feat["rating_nr"] = (rating == "NR").astype(int)
    return feat


# ---------------------------------------------------------------- Q15: final clean-up
def fit_fill_values(train_feat):
    """Learn fill values on the TRAINING data only."""
    return {"runtime_in_minutes": train_feat["runtime_in_minutes"].median()}


def finalize(feat, fill_values, runtime_mean):
    """Fill missing values and add the centered runtime-squared term."""
    feat = feat.copy()
    feat["runtime_in_minutes"] = feat["runtime_in_minutes"].fillna(fill_values["runtime_in_minutes"])
    # centered + scaled so it isn't huge / collinear with runtime itself
    feat["runtime_sq"] = ((feat["runtime_in_minutes"] - runtime_mean) ** 2) / 100
    return feat


# ---------------------------------------------------------------- extra credit
def director_prior_avg_rating(movies, movie_directors):
    """Point-in-time: average critic rating of the director(s)' EARLIER movies.

    Multiple directors: all earlier movies by any of the directors are pooled
    (each earlier movie counted once). No earlier rated movies -> NaN.
    """
    pairs = prior_director_pairs(movies, movie_directors).dropna(subset=["critic_rating_prior"])
    avg = pairs.groupby("movie_id")["critic_rating_prior"].mean()
    return movies["movie_id"].map(avg).rename("director_prior_avg")


def director_leaky_avg_rating(movies, movie_directors):
    """LEAKY version: each director's average across ALL their movies, including this one
    and future ones. For multiple directors, the directors' averages are averaged."""
    md = movie_directors.merge(movies[["movie_id", "critic_rating"]], on="movie_id")
    dir_avg = md.groupby("director_id")["critic_rating"].mean()
    md["dir_avg"] = md["director_id"].map(dir_avg)
    per_movie = md.groupby("movie_id")["dir_avg"].mean()
    return movies["movie_id"].map(per_movie).rename("director_leaky_avg")
