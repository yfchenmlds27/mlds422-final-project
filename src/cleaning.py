"""Cleaning functions for the five movie tables.

Every fix is recorded in an IssueLog so the notebook can show a table of
"issue found -> rows affected -> how it was resolved".
"""
import numpy as np
import pandas as pd

MIN_VALID_YEAR = 1900
MAX_VALID_YEAR = 2026  # nothing can have been released in theaters after the current year

VALID_MPAA = ["G", "PG", "PG-13", "R", "NC-17", "NR"]
MPAA_FIXES = {"PG13": "PG-13", "NC17": "NC-17", "NOTRATED": "NR", "UNRATED": "NR"}
# Same genre spelled two ways in the genres table
GENRE_SYNONYMS = {"Mystery and Suspense": "Mystery & Suspense",
                  "Sci-Fi & Fantasy": "Science Fiction & Fantasy"}


class IssueLog:
    """Collects documented data issues and their fixes."""

    def __init__(self):
        self.records = []

    def add(self, table, issue, n_rows, fix):
        if int(n_rows) > 0:
            self.records.append(
                {"table": table, "issue": issue, "rows_affected": int(n_rows), "fix": fix}
            )

    def to_frame(self):
        return pd.DataFrame(self.records, columns=["table", "issue", "rows_affected", "fix"])


# ---------------------------------------------------------------- generic helpers
def _text_columns(df):
    return df.select_dtypes(include=["object", "string"]).columns


def strip_text(df, table, log):
    """Strip leading/trailing whitespace, collapse repeated spaces, turn '' into NaN."""
    df = df.copy()
    for col in _text_columns(df):
        before = df[col]
        after = before.map(lambda x: " ".join(x.split()) if isinstance(x, str) else x)
        after = after.replace("", np.nan)
        changed = (before.fillna("<NA>") != after.fillna("<NA>")).sum()
        log.add(table, f"extra whitespace / blank strings in `{col}`", changed,
                "stripped whitespace; blank strings set to missing")
        df[col] = after
    return df


def drop_exact_duplicates(df, table, log):
    n = df.duplicated().sum()
    log.add(table, "exact duplicate rows", n, "dropped duplicates")
    return df.drop_duplicates().reset_index(drop=True)


def drop_orphans(df, key, valid_keys, table, parent, log):
    """Drop rows whose foreign key does not exist in the parent table."""
    mask = ~df[key].isin(valid_keys)
    log.add(table, f"`{key}` not found in {parent}", mask.sum(),
            f"dropped rows (cannot be linked to {parent})")
    return df[~mask].reset_index(drop=True)


def to_number(series):
    return pd.to_numeric(series, errors="coerce")


# ---------------------------------------------------------------- dates
def fix_theater_years(dates, min_year=MIN_VALID_YEAR, max_year=MAX_VALID_YEAR):
    """Repair impossible release years.

    Assumption: a year in the future (e.g. 2061) is almost always a century
    error from 2-digit-year parsing ('61' read as 2061 instead of 1961), so we
    subtract 100 years when that lands in a plausible range. Anything still
    outside [min_year, max_year] is set to missing.
    Returns (fixed_dates, n_shifted, n_set_missing).
    """
    dates = pd.to_datetime(dates, errors="coerce")
    future = dates.dt.year > max_year
    shifted = dates.copy()
    shifted[future] = dates[future].map(lambda d: d - pd.DateOffset(years=100))
    still_bad = (shifted.dt.year > max_year) | (shifted.dt.year < min_year)
    n_shifted = int((future & ~still_bad).sum())
    shifted[still_bad] = pd.NaT
    return shifted, n_shifted, int(still_bad.sum())


def fix_theater_after_streaming(theater, streaming, max_gap_years=10, last_data_year=2019):
    """Handle theater dates that are decades AFTER the streaming date.

    A film can't reach streaming/DVD decades before it is in theaters, so these
    theater dates are wrong. Two cases:
      * theater year > last_data_year (2020-2026) and after the streaming date:
        the data ends in 2019, so these are 1920s films with the century error
        (e.g. Nosferatu stored as 2022) -> subtract 100 years.
      * theater year <= last_data_year: could be a century error (Intolerance,
        1916, stored as 2016) OR a later re-release date of a modern film
        (Gregory's Girl, 1981, stored as 2019). The dates alone can't tell them
        apart, so the date is set to missing instead of guessing.
    Returns (fixed_dates, n_shifted, n_set_missing).
    """
    gap_years = (theater - streaming).dt.days / 365.25
    # After the data's last year any theater date later than streaming is an error;
    # within the data's years we need a big gap (>10 yrs) to be sure it's wrong.
    shift = (theater.dt.year > last_data_year) & (gap_years > 0)
    unknown = (gap_years > max_gap_years) & ~shift
    fixed = theater.copy()
    fixed[shift] = theater[shift].map(lambda d: d - pd.DateOffset(years=100))
    fixed[unknown] = pd.NaT
    return fixed, int(shift.sum()), int(unknown.sum())


def fix_mojibake(series):
    """Repair text garbled by an encoding mix-up, e.g. 'm√ºde' -> 'müde'
    (UTF-8 bytes that were decoded as Mac Roman)."""
    def repair(x):
        if not isinstance(x, str) or "\u221a" not in x:  # '√' marks the garbling
            return x
        try:
            return x.encode("mac_roman").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return x
    fixed = series.map(repair)
    return fixed, int((fixed.fillna("") != series.fillna("")).sum())


# ---------------------------------------------------------------- table cleaners
def clean_movies(movies, log):
    table = "movies"
    df = strip_text(movies, table, log)
    df = drop_exact_duplicates(df, table, log)

    n_missing_id = df["movie_id"].isna().sum()
    log.add(table, "missing movie_id", n_missing_id, "dropped (cannot be joined)")
    df = df[df["movie_id"].notna()]

    # Garbled accented characters in text ('m√ºde' -> 'müde')
    for col in ["movie_title", "movie_info"]:
        if col in df.columns:
            df[col], n = fix_mojibake(df[col])
            log.add(table, f"garbled accented characters in `{col}` (encoding error)", n,
                    "re-decoded the text as UTF-8")

    # Same movie_id appearing more than once: keep the most complete record
    dup_ids = df["movie_id"].duplicated(keep=False)
    log.add(table, "movie_id appears on more than one row", dup_ids.sum(),
            "kept the row with the fewest missing values per movie_id")
    df = (df.assign(_n_filled=df.notna().sum(axis=1))
            .sort_values(["movie_id", "_n_filled"], ascending=[True, False])
            .drop_duplicates("movie_id")
            .drop(columns="_n_filled"))

    # Dates
    for col in ["in_theaters_date", "on_streaming_date"]:
        if col in df.columns:
            raw = df[col]
            parsed = pd.to_datetime(raw, errors="coerce")
            log.add(table, f"unparseable values in `{col}`", (raw.notna() & parsed.isna()).sum(),
                    "set to missing")
            df[col] = parsed

    fixed, n_shifted, n_bad = fix_theater_years(df["in_theaters_date"])
    log.add(table, f"in_theaters_date in the future (after {MAX_VALID_YEAR})", n_shifted,
            "assumed century error; subtracted 100 years")
    log.add(table, "in_theaters_date still impossible after fix", n_bad, "set to missing")
    df["in_theaters_date"] = fixed

    if "on_streaming_date" in df.columns:
        s_fixed, s_shifted, s_bad = fix_theater_years(df["on_streaming_date"])
        log.add(table, f"on_streaming_date in the future (after {MAX_VALID_YEAR})", s_shifted,
                "assumed century error; subtracted 100 years")
        log.add(table, "on_streaming_date still impossible after fix", s_bad, "set to missing")
        df["on_streaming_date"] = s_fixed

        fixed2, n2, n_unknown = fix_theater_after_streaming(df["in_theaters_date"], df["on_streaming_date"])
        log.add(table, "in_theaters_date in 2020-2026 and after streaming date (1920s film, century error)",
                n2, "subtracted 100 years")
        log.add(table, "in_theaters_date <=2019 but >10 yrs after streaming (century error OR re-release date)",
                n_unknown, "set to missing: true release year can't be determined")
        df["in_theaters_date"] = fixed2

    df["theater_year"] = df["in_theaters_date"].dt.year.astype("Int64")

    # MPAA rating: standardize spelling/case (e.g. 'pg-13', 'PG13', 'Not Rated')
    if "rating" in df.columns:
        before = df["rating"]
        key = before.str.upper().str.replace(r"[\s\)\(]", "", regex=True)
        std = key.replace(MPAA_FIXES)
        invalid = std.notna() & ~std.isin(VALID_MPAA)
        log.add(table, "inconsistent MPAA rating labels (case/spelling)",
                (before.notna() & (before != std) & ~invalid).sum(),
                "standardized to G / PG / PG-13 / R / NC-17 / NR")
        log.add(table, "unrecognized MPAA rating values", invalid.sum(), "set to missing")
        df["rating"] = std.where(~invalid)

    # Runtime: must be a positive, realistic number of minutes
    if "runtime_in_minutes" in df.columns:
        rt = to_number(df["runtime_in_minutes"])
        # 1-3 minutes on feature films (Patch Adams, Hellraiser sequels) is a data-entry
        # error; 2000 minutes (Terror Tract) is too. Short films of 5+ minutes are kept.
        bad = (rt <= 3) | (rt > 600)
        log.add(table, "runtime_in_minutes <= 3 or > 600 (impossible for these films)", bad.sum(),
                "set to missing (later filled with the training median)")
        df["runtime_in_minutes"] = rt.where(~bad)

    return df.reset_index(drop=True)


def clean_ratings(ratings, valid_movie_ids, log):
    table = "ratings"
    df = strip_text(ratings, table, log)
    df = drop_exact_duplicates(df, table, log)

    for col in ["critic_rating", "audience_rating"]:
        if col in df.columns:
            raw_vals = df[col]
            vals = to_number(
                raw_vals.map(
                    lambda x: x.replace("%", "").strip()
                    if isinstance(x, str) else x
                )
            )
            log.add(
                table,
                f"non-numeric values in `{col}`",
                (raw_vals.notna() & vals.isna()).sum(),
                "removed '%' signs where present; anything else non-numeric set to missing",
            )

            if col == "audience_rating":
                # Explicit percentages already use the 0–100 scale.
                has_percent = (
                    raw_vals.astype("string")
                    .str.contains("%", regex=False, na=False)
                )

                # Identify both groups BEFORE changing any values.
                five_point = (
                    vals.gt(0) & vals.lt(5)
                    & vals.mod(1).ne(0) & ~has_percent
                )
                ambiguous = (
                    vals.between(1, 5)
                    & vals.mod(1).eq(0) & ~has_percent
                )

                log.add(
                    table,
                    "audience ratings apparently recorded on a 0–5 scale",
                    five_point.sum(),
                    "assumed non-integer scores between 0 and 5 are five-point ratings; multiplied by 20",
                )
                log.add(
                    table,
                    "ambiguous integer audience ratings from 1 to 5",
                    ambiguous.sum(),
                    "set to missing because the original scale cannot be determined",
                )

                vals.loc[five_point] = vals.loc[five_point] * 20
                vals = vals.mask(ambiguous)

            bad = (vals < 0) | (vals > 100)
            log.add(
                table,
                f"`{col}` outside 0-100",
                bad.sum(),
                "set to missing",
            )
            df[col] = vals.where(~bad)

    for col in [c for c in df.columns if c.endswith("_count")]:
        vals = to_number(df[col])
        bad = vals < 0
        log.add(table, f"negative `{col}`", bad.sum(), "set to missing")
        df[col] = vals.where(~bad)

    # One ratings row per movie: keep the row based on the most reviews
    dup = df["movie_id"].duplicated(keep=False)
    count_cols = [c for c in df.columns if c.endswith("_count")]
    log.add(table, "movie_id has more than one ratings row", dup.sum(),
            "kept the row with the most total reviews")
    df = (df.assign(_n=df[count_cols].fillna(0).sum(axis=1) if count_cols else 0)
            .sort_values(["movie_id", "_n"], ascending=[True, False])
            .drop_duplicates("movie_id")
            .drop(columns="_n"))

    return drop_orphans(df, "movie_id", valid_movie_ids, table, "movies", log)


def clean_genres(genres, valid_movie_ids, log):
    table = "genres"
    df = strip_text(genres, table, log)

    n_null = df["genre"].isna().sum()
    log.add(table, "missing genre", n_null, "dropped")
    df = df[df["genre"].notna()]

    # Case variants ('drama' vs 'Drama'): map each to its most common spelling
    key = df["genre"].str.lower()
    canonical = df.groupby(key)["genre"].agg(lambda s: s.value_counts().idxmax())
    std = key.map(canonical)
    log.add(table, "genre labels differing only by case", (std != df["genre"]).sum(),
            "mapped to the most common spelling")
    df = df.assign(genre=std)

    syn = df["genre"].isin(GENRE_SYNONYMS.keys())
    log.add(table, "same genre under two names (e.g. 'Mystery and Suspense')", syn.sum(),
            "renamed to the main spelling: " + "; ".join(f"{k} -> {v}" for k, v in GENRE_SYNONYMS.items()))
    df["genre"] = df["genre"].replace(GENRE_SYNONYMS)

    dup = df.duplicated(["movie_id", "genre"])
    log.add(table, "same movie-genre pair listed more than once", dup.sum(), "dropped duplicates")
    df = df[~dup]

    return drop_orphans(df, "movie_id", valid_movie_ids, table, "movies", log)


def clean_directors(directors, log):
    """Returns (clean_directors, id_map). id_map sends duplicate director_ids to one id."""
    table = "directors"
    raw_names = directors.set_index("director_id")["director_name"]
    df = strip_text(directors, table, log)
    df = drop_exact_duplicates(df, table, log)
    df["director_name"], n = fix_mojibake(df["director_name"])
    log.add(table, "garbled accented characters in `director_name` (encoding error)", n,
            "re-decoded the text as UTF-8")
    dup_id = df["director_id"].duplicated()
    log.add(table, "director_id appears more than once", dup_id.sum(), "kept the first row")
    df = df[~dup_id]

    # Names that only became identical after removing extra spaces ('Ang Lee ' vs 'Ang Lee')
    # are the same person entered twice -> merge onto the lowest id.
    # Names that were already identical in the raw data are left separate (could be two people).
    id_map = {}
    for name, grp in df[df["director_name"].notna()].groupby("director_name"):
        if len(grp) > 1 and raw_names.loc[grp["director_id"]].nunique() > 1:
            keep = grp["director_id"].min()
            id_map.update({d: keep for d in grp["director_id"] if d != keep})
    log.add(table, "same director under two ids (names differed only by extra spaces)", len(id_map),
            "merged onto one director_id (also updated in movie_directors)")
    df = df[~df["director_id"].isin(id_map)]
    return df.reset_index(drop=True), id_map


def clean_movie_directors(movie_directors, valid_movie_ids, valid_director_ids, log, id_map=None):
    table = "movie_directors"
    df = movie_directors.copy()
    if id_map:
        remapped = df["director_id"].isin(id_map)
        log.add(table, "rows pointing to a merged duplicate director_id", remapped.sum(),
                "re-pointed to the kept director_id")
        df["director_id"] = df["director_id"].replace(id_map)
    df = drop_exact_duplicates(df, table, log)
    df = drop_orphans(df, "movie_id", valid_movie_ids, table, "movies", log)
    return drop_orphans(df, "director_id", valid_director_ids, table, "directors", log)


def clean_all(raw):
    """Clean every table. Returns (dict_of_clean_tables, IssueLog)."""
    log = IssueLog()
    movies = clean_movies(raw["movies"], log)
    ids = set(movies["movie_id"])
    directors, director_id_map = clean_directors(raw["directors"], log)
    clean = {
        "movies": movies,
        "ratings": clean_ratings(raw["ratings"], ids, log),
        "genres": clean_genres(raw["genres"], ids, log),
        "directors": directors,
        "movie_directors": clean_movie_directors(
            raw["movie_directors"], ids, set(directors["director_id"]), log, director_id_map),
    }
    return clean, log


# ---------------------------------------------------------------- combine
def combine_tables(clean):
    """Join the clean tables into one row per movie, recording row counts at each step.

    genres and directors are many-to-one with movies, so they are aggregated to
    one row per movie *before* joining (a direct join would duplicate movies).
    """
    steps = []
    df = clean["movies"].copy()
    steps.append({"step": "start: movies", "rows": len(df)})

    df = df.merge(clean["ratings"], on="movie_id", how="left", validate="one_to_one")
    steps.append({"step": "LEFT JOIN ratings (1:1)", "rows": len(df)})

    genre_agg = (clean["genres"].groupby("movie_id")["genre"]
                 .agg(lambda s: ", ".join(sorted(s))).rename("genres").reset_index())
    df = df.merge(genre_agg, on="movie_id", how="left", validate="one_to_one")
    steps.append({"step": "LEFT JOIN genres (aggregated to 1 row/movie)", "rows": len(df)})

    md = clean["movie_directors"].merge(clean["directors"], on="director_id", how="left")
    dir_agg = (md.groupby("movie_id")
                 .agg(directors=("director_name", lambda s: ", ".join(sorted(s.dropna().astype(str)))),
                      n_directors=("director_id", "nunique"))
                 .reset_index())
    df = df.merge(dir_agg, on="movie_id", how="left", validate="one_to_one")
    df["n_directors"] = df["n_directors"].fillna(0).astype(int)
    steps.append({"step": "LEFT JOIN directors (aggregated to 1 row/movie)", "rows": len(df)})

    return df, pd.DataFrame(steps)
