"""Database helpers: connect to the NU MLDS Postgres server and pull the raw tables.

Credentials are read from a local `.env` file (never committed) via python-dotenv.
See `.env.example` in the repo root for the variable names.
"""
import os
from pathlib import Path

import pandas as pd

TABLES = ["movies", "genres", "directors", "movie_directors", "ratings"]


def get_connection():
    """Open a psycopg connection using credentials stored in .env."""
    import psycopg  # imported here so the rest of the project works without psycopg installed
    from dotenv import load_dotenv

    load_dotenv()  # searches the current folder and its parents for .env
    return psycopg.connect(
        host=os.getenv("PGHOST"),
        port=os.getenv("PGPORT", "5432"),
        dbname=os.getenv("PGDATABASE", "everything2026"),
        user=os.getenv("PGUSER"),
        password=os.getenv("PGPASSWORD"),
    )


def read_table(conn, table, schema="public"):
    """Read an entire table into a DataFrame (identifiers are safely quoted)."""
    from psycopg import sql

    query = sql.SQL("SELECT * FROM {}.{}").format(sql.Identifier(schema), sql.Identifier(table))
    with conn.cursor() as cur:
        cur.execute(query)
        columns = [col.name for col in cur.description]
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=columns)


def pull_raw_tables(raw_dir):
    """Pull all five tables from Postgres and save an untouched copy of each to raw_dir."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    tables = {}
    with get_connection() as conn:
        for name in TABLES:
            df = read_table(conn, name)
            df.to_csv(raw_dir / f"{name}.csv", index=False)
            tables[name] = df
    return tables


def load_raw_tables(raw_dir):
    """Load the saved raw CSVs (lets the project run without database access)."""
    raw_dir = Path(raw_dir)
    return {name: pd.read_csv(raw_dir / f"{name}.csv") for name in TABLES}


def raw_files_exist(raw_dir):
    return all((Path(raw_dir) / f"{name}.csv").exists() for name in TABLES)
