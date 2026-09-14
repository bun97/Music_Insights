import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

FEATURES = ['energy', 'danceability', 'tempo', 'loudness', 'valence',
            'acousticness', 'speechiness', 'liveness', 'instrumentalness']

# Load and label the two datasets, then merge
high = pd.read_csv('high_popularity_spotify_data.csv').assign(popularity_tier='High')
low = pd.read_csv('low_popularity_spotify_data.csv').assign(popularity_tier='Low')
df = pd.concat([high, low], ignore_index=True).dropna()

print(f"Clean dataset shape: {df.shape}")
print(df['popularity_tier'].value_counts())

# Average audio features by popularity tier
comparison = df.groupby('popularity_tier')[FEATURES].mean().round(3)
print(comparison)

# Bar chart: High vs Low feature averages
x = np.arange(len(FEATURES))
width = 0.35
fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(x - width / 2, comparison.loc['High'], width, label='High Popularity', color='#1DB954')
ax.bar(x + width / 2, comparison.loc['Low'], width, label='Low Popularity', color='#535353')
ax.set_xticks(x)
ax.set_xticklabels(FEATURES, rotation=45, ha='right')
ax.set_title('High vs Low Popularity Songs — Audio Feature Comparison', fontsize=14, fontweight='bold')
ax.set_ylabel('Average Value')
ax.legend()
plt.tight_layout()
plt.savefig('popularity_comparison.png', dpi=150)
plt.show()

# Bar chart: song count per genre by popularity tier
df.groupby(['playlist_genre', 'popularity_tier']).size().unstack().plot(
    kind='bar', figsize=(10, 5), color=['#1D9954', '#535353'])
plt.title('Popularity Tier by Genre')
plt.xlabel('Genre')
plt.ylabel('Number of Songs')
plt.xticks(rotation=90)
plt.legend(title='Popularity')
plt.tight_layout()
plt.show()

# SQL: average energy/danceability/popularity per genre, high-popularity songs only
conn = sqlite3.connect(':memory:')
df.to_sql('spotify', conn, index=False)
query = """
    SELECT playlist_genre,
           ROUND(AVG(energy), 3) AS avg_energy,
           ROUND(AVG(danceability), 3) AS avg_danceability,
           ROUND(AVG(track_popularity), 3) AS avg_popularity
    FROM spotify
    WHERE popularity_tier = 'High'
    GROUP BY playlist_genre
    ORDER BY avg_popularity DESC
"""
print(pd.read_sql(query, conn))

# Correlation heatmap between audio features and popularity
corr = df[FEATURES + ['track_popularity']].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Correlation Between Audio Features & Popularity')
plt.tight_layout()
plt.show()

df.to_csv('spotify_clean.csv', index=False)
print("Done!")
