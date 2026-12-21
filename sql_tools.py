"""Small helpers that run SQL in a throwaway in-memory database."""

import re
import sqlite3
import time


def split_statements(script):
    """Split 'CREATE ...; INSERT ...;' into a list of single statements."""
    statements, current = [], ""
    for piece in re.split(r"(;)", script):
        current += piece
        if piece == ";" and sqlite3.complete_statement(current):
            statements.append(current.strip())
            current = ""
    if current.strip():
        statements.append(current.strip())
    return statements


def schema_only(context):
    """Keep the CREATE statements and drop the INSERTs.

    The model sees table and column names, never the rows. That is also how
    you would use it at work: share the schema, not the customer data.
    """
    creates = [s for s in split_statements(context) if s.upper().startswith("CREATE")]
    return "\n".join(creates)


def is_read_query(sql):
    return sql.strip().upper().startswith(("SELECT", "WITH"))


def run_query(context, sql, timeout=2.0):
    """Build the tables, run one read query, return (rows, error)."""
    if not is_read_query(sql):
        return None, "not a SELECT query"

    db = sqlite3.connect(":memory:")
    try:
        db.executescript(context)
        db.execute("PRAGMA query_only = ON")  # the model's SQL cannot change data
        deadline = time.time() + timeout      # stop runaway queries
        db.set_progress_handler(lambda: time.time() > deadline, 10_000)
        return db.execute(sql).fetchall(), None
    except (sqlite3.Error, sqlite3.Warning, OverflowError) as error:
        return None, str(error)
    finally:
        db.close()


def clean_answer(text):
    """Pull the SQL out of a model reply, even if it added extra text."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    fenced = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    start = re.search(r"\bSELECT\b|\bWITH\s+(RECURSIVE\s+)?\w+\s*(\([^)]*\))?\s*AS\s*\(", text, re.IGNORECASE)
    if start:
        text = text[start.start():]
    statements = split_statements(text)
    return statements[0] if statements else ""


def _tidy(rows):
    return [
        tuple(round(v, 4) if isinstance(v, float) else v for v in row) for row in rows
    ]


def same_result(expected, actual, order_matters):
    """Do two queries return the same rows? Order counts only if it was asked for."""
    expected, actual = _tidy(expected), _tidy(actual)
    if order_matters:
        return expected == actual
    return sorted(expected, key=repr) == sorted(actual, key=repr)
