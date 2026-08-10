from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

HIGH_FILE = DATA_DIR / "high_popularity_spotify_data.csv"
LOW_FILE = DATA_DIR / "low_popularity_spotify_data.csv"
CLEAN_FILE = DATA_DIR / "spotify_clean.csv"

FEATURE_COLS = [
    "energy",
    "danceability",
    "tempo",
    "loudness",
    "valence",
    "acousticness",
    "speechiness",
    "liveness",
    "instrumentalness",
]


def load_raw() -> pd.DataFrame:
    if HIGH_FILE.exists() and LOW_FILE.exists():
        high = pd.read_csv(HIGH_FILE)
        low = pd.read_csv(LOW_FILE)
        high["popularity_tier"] = "High"
        low["popularity_tier"] = "Low"
        df = pd.concat([high, low], ignore_index=True)
    elif CLEAN_FILE.exists():
        df = pd.read_csv(CLEAN_FILE)
    else:
        raise FileNotFoundError(
            f"Could not find raw data files in {DATA_DIR}. "
            "Place high_popularity_spotify_data.csv and "
            "low_popularity_spotify_data.csv there, or a spotify_clean.csv."
        )
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = [c for c in FEATURE_COLS + ["track_popularity", "popularity_tier"] if c in df.columns]
    df = df.dropna(subset=required_cols).copy()

    if "track_id" in df.columns:
        df = df.drop_duplicates(subset="track_id")
    else:
        df = df.drop_duplicates()

    return df.reset_index(drop=True)


def load_data() -> pd.DataFrame:
    return clean_data(load_raw())


if __name__ == "__main__":
    data = load_data()
    print(f"Loaded {len(data)} rows, {data['popularity_tier'].nunique()} popularity tiers")
    print(data["popularity_tier"].value_counts())