import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

from src.data_load import FEATURE_COLS


def feature_comparison(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("popularity_tier")[FEATURE_COLS].mean().round(3)


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = FEATURE_COLS + ["track_popularity"]
    return df[numeric_cols].corr()


def top_genres_by_popularity(df: pd.DataFrame, tier: str = "High") -> pd.DataFrame:
    conn = sqlite3.connect(":memory:")
    df.to_sql("spotify", conn, index=False)

    query = f"""
        SELECT playlist_genre,
               ROUND(AVG(energy), 3)       AS avg_energy,
               ROUND(AVG(danceability), 3) AS avg_danceability,
               ROUND(AVG(track_popularity), 3) AS avg_popularity,
               COUNT(*) AS track_count
        FROM spotify
        WHERE popularity_tier = '{tier}'
        GROUP BY playlist_genre
        ORDER BY avg_popularity DESC
    """
    result = pd.read_sql(query, conn)
    conn.close()
    return result


def top_artists(df: pd.DataFrame, min_tracks: int = 3, n: int = 10) -> pd.DataFrame:
    grouped = (
        df.groupby("track_artist")
        .agg(avg_popularity=("track_popularity", "mean"), track_count=("track_popularity", "count"))
        .query("track_count >= @min_tracks")
        .sort_values("avg_popularity", ascending=False)
        .head(n)
        .round(2)
    )
    return grouped


def popularity_by_release_year(df: pd.DataFrame) -> pd.DataFrame:
    dates = pd.to_datetime(df["track_album_release_date"], errors="coerce")
    years = dates.dt.year
    yearly = (
        df.assign(release_year=years)
        .dropna(subset=["release_year"])
        .groupby("release_year")["track_popularity"]
        .mean()
        .round(2)
    )
    yearly.index = yearly.index.astype(int)
    return yearly[yearly.index >= 1990]


@dataclass
class ClassifierResult:
    model: RandomForestClassifier
    accuracy: float
    f1: float
    confusion: np.ndarray
    feature_importance: pd.Series


def train_popularity_classifier(df: pd.DataFrame, random_state: int = 42) -> ClassifierResult:
    X = df[FEATURE_COLS]
    y = (df["popularity_tier"] == "High").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, random_state=random_state, max_depth=8)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    importance = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)

    return ClassifierResult(
        model=model,
        accuracy=round(accuracy_score(y_test, preds), 3),
        f1=round(f1_score(y_test, preds), 3),
        confusion=confusion_matrix(y_test, preds),
        feature_importance=importance.round(3),
    )


@dataclass
class RegressorResult:
    model: RandomForestRegressor
    r2: float
    mae: float
    feature_importance: pd.Series


def train_popularity_regressor(df: pd.DataFrame, random_state: int = 42) -> RegressorResult:
    X = df[FEATURE_COLS]
    y = df["track_popularity"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state
    )

    model = RandomForestRegressor(n_estimators=200, random_state=random_state, max_depth=8)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    importance = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)

    return RegressorResult(
        model=model,
        r2=round(r2_score(y_test, preds), 3),
        mae=round(mean_absolute_error(y_test, preds), 2),
        feature_importance=importance.round(3),
    )