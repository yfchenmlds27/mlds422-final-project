# Predicting a Movie's Critic Rating Before Release

MLDS 422, Fall 2026, Final Python Project

## Purpose
Build a model that predicts a movie's **critic rating** (0–100) using only information that is available *before* the movie is released, such as genre, runtime, MPAA rating, release timing, and the director's history. The prediction could help a studio decide on marketing spend, critic-screening strategy, and release planning before reviews are published.

The project walks through a full ML workflow: pulling data from Postgres, cleaning and joining five tables, exploratory analysis, leakage-aware feature engineering, a time-based train/test split (before 2010 vs 2010 and later), and comparing a baseline against six linear regression models.

## Repository structure
```
├── data/
│   ├── raw/             # tables exactly as pulled from the database (never edited)
│   │   ├── movies.csv  genres.csv  directors.csv  movie_directors.csv  ratings.csv
│   └── processed/       # cleaned data saved by the notebook
│       ├── movies_clean.csv / .pkl   # one row per movie
│       └── genres_clean.csv  directors_clean.csv  movie_directors_clean.csv
├── notebooks/
│   └── final_project.ipynb   # all questions (Q1–Q22) + Extra Credit #1, with outputs
├── src/
│   ├── db.py          # Postgres connection (psycopg + python-dotenv), pull/load raw tables
│   ├── cleaning.py    # per-table cleaning, issue log, join into one row per movie
│   ├── features.py    # feature engineering applied identically to train and test
│   └── modeling.py    # scoring function (R², MAE, RMSE), model fitting, p-values
├── .env.example       # template for database credentials
├── .gitignore
├── requirements.txt
└── README.md
```

## How to reproduce
1. **Clone the repo**
   ```bash
   git clone <repo-url>
   cd <repo-name>
   ```
2. **Create an environment and install dependencies** (Python 3.10+)
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. **(Optional) Set up database credentials.** This is only needed to re-pull data from the server. The raw CSVs are already in `data/raw/`, so the notebook runs without database access.
   ```bash
   cp .env.example .env    # then edit .env with your credentials
   ```
4. **Run the notebook**
   ```bash
   jupyter notebook notebooks/final_project.ipynb
   ```
   Then choose *Kernel → Restart & Run All*. If `data/raw/` contains all five CSVs, they're loaded from disk. Otherwise the notebook connects to Postgres and saves them there.

## Key results
Train: 9,777 movies released before 2010 · Test: 6,052 movies released 2010 and later

| Model | Test R² | MAE | RMSE |
|---|---|---|---|
| Model 0: baseline (training mean) | 0.000 | 24.33 | 28.32 |
| Model 3: runtime + kid_friendly + genres | 0.152 | 21.99 | 26.07 |
| **Model 6: significant features + runtime² + R/NR (best)** | **0.158** | **21.88** | **25.99** |
| Model 6 + director's point-in-time track record (extra credit) | 0.212 | 21.01 | 25.13 |

Genre is the strongest predictor (Classics, Documentary, Animation and Art House score highest; Faith & Spirituality, Action, Horror and Comedy lowest), and sequels score about 9 points lower. See the notebook for all 7 models, the full data-cleaning log and the leakage analysis.

## Peer Review (Extra Credit #2)
- Issue I received: <https://github.com/yfchenmlds27/mlds422-final-project/issues/1>
- Pull Request I received: <https://github.com/yfchenmlds27/mlds422-final-project/pull/2>
- Issue I opened on my partner's repo: <https://github.com/zhenglin0619/movie-critic-rating-prediction/issues/1>
- Pull Request I opened on my partner's repo: <https://github.com/zhenglin0619/movie-critic-rating-prediction/pull/2>
