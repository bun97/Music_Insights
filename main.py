from src.data_load import load_data
from src.analysis import (
    correlation_matrix,
    feature_comparison,
    popularity_by_release_year,
    top_artists,
    top_genres_by_popularity,
    train_popularity_classifier,
    train_popularity_regressor,
)
from src.visualize import (
    plot_correlation_heatmap,
    plot_energy_vs_danceability,
    plot_feature_comparison,
    plot_feature_distributions,
    plot_feature_importance,
    plot_genre_popularity,
    plot_popularity_by_year,
)


def main():
    print("Loading and cleaning data...")
    df = load_data()
    print(f"  -> {len(df)} tracks after cleaning ({df['popularity_tier'].value_counts().to_dict()})")

    print("\nRunning statistical analysis...")
    comparison = feature_comparison(df)
    print("\nAverage audio features, High vs Low popularity:")
    print(comparison)

    corr = correlation_matrix(df)

    top_genres = top_genres_by_popularity(df, tier="High")
    print("\nTop genres by average popularity (High tier):")
    print(top_genres)

    artists = top_artists(df)
    print("\nTop artists by average popularity (min 3 tracks):")
    print(artists)

    yearly = popularity_by_release_year(df)

    print("\nTraining classifier (High vs Low popularity)...")
    clf_result = train_popularity_classifier(df)
    print(f"  Accuracy: {clf_result.accuracy}  |  F1: {clf_result.f1}")
    print("  Feature importance:")
    print(clf_result.feature_importance)

    print("\nTraining regressor (predicting track_popularity 0-100)...")
    reg_result = train_popularity_regressor(df)
    print(f"  R^2: {reg_result.r2}  |  MAE: {reg_result.mae}")
    print("  Feature importance:")
    print(reg_result.feature_importance)

    print("\nSaving charts to outputs/charts/ ...")
    saved = [
        plot_feature_comparison(comparison),
        plot_genre_popularity(df),
        plot_correlation_heatmap(corr),
        plot_feature_distributions(df),
        plot_feature_importance(clf_result.feature_importance, "Feature Importance — Popularity Tier Classifier", "classifier_feature_importance.png"),
        plot_feature_importance(reg_result.feature_importance, "Feature Importance — Popularity Score Regressor", "regressor_feature_importance.png"),
        plot_popularity_by_year(yearly),
        plot_energy_vs_danceability(df),
    ]
    for path in saved:
        print(f"  saved {path}")

    print("\nDone.")


if __name__ == "__main__":
    main()