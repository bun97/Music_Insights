# Spotify Data Analysis

## Project Goal
I analyzed Spotify data to find out what makes a song popular — specifically, what audio features separate high popularity songs from low popularity songs.

- **Source:** Kaggle
- **Total songs analyzed:** 4,829
- **Two datasets:** High_popularity and Low_popularity songs

## Process
- Loaded the two datasets (high and low popularity) and merged them into one, with a `popularity_tier` column to tell them apart.
- Cleaned the data by dropping missing values.
- Grouped songs by popularity tier and averaged audio features like energy, danceability, tempo, loudness, valence, acousticness, speechiness, liveness, and instrumentalness — then compared High vs Low with a bar chart.
- Grouped songs by genre and popularity tier to see which genres lean high or low popularity.
- Used SQL (via sqlite3) to query average energy, danceability, and popularity per genre for high-popularity songs, ranked by popularity.
- Built a correlation heatmap (Seaborn) to see which audio features actually relate to popularity.
- Brought everything into Power BI to build an interactive dashboard.

## Key Findings
- Popular songs balance high energy, danceability, and loudness, while low-popularity songs tend to be more acoustic and instrumental.
- Pop genre dominates high popularity; country and folk have the least popular songs.
- Metal has the highest energy, but pop is the most popular — so energy alone doesn't make a song popular. It's a balance of energy, danceability, loudness, and vocals together.

## Tools
- SQL
- Python (Pandas, Matplotlib, Seaborn)
- Power BI

## Dashboard
![Dashboard](image-1.png)

## What I Learned
This was my first data analysis project. I learned how to clean data, find insights using Python and SQL, and present them visually in Power BI.