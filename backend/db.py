import sqlite3
from contextlib import closing
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "database" / "allergenai.db"
SCHEMA_PATH = DB_PATH.parent / "schema.sql"
MAX_NAME_LENGTH = 50


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with closing(get_connection()) as conn, conn:
        conn.executescript(SCHEMA_PATH.read_text())


def clean_name(name: str) -> str:
    """Lower-cases and collapses spaces.
    Returns "" if invalid."""
    if not isinstance(name, str):
        return ""
    name = " ".join(name.lower().split())
    if not name or len(name) > MAX_NAME_LENGTH:
        return ""
    return name


def get_profile() -> list[dict]:
    with closing(get_connection()) as conn:
        rows = conn.execute(
            "SELECT name, is_custom FROM user_allergens ORDER BY name"
        ).fetchall()
        return [{"name": r["name"], "is_custom": bool(r["is_custom"])} for r in rows]


def add_allergen(name: str, is_custom: bool) -> bool:
    """True if added. False if invalid or already in profile."""
    cleaned = clean_name(name)
    if not cleaned:
        return False

    with closing(get_connection()) as conn, conn:
        cursor = conn.execute(
            "INSERT OR IGNORE INTO user_allergens (name, is_custom) VALUES (?, ?)",
            (cleaned, int(is_custom)),
        )
        return cursor.rowcount == 1


def remove_allergen(name: str) -> bool:
    """True if something was removed."""
    cleaned = clean_name(name)
    if not cleaned:
        return False

    with closing(get_connection()) as conn, conn:
        cursor = conn.execute(
            "DELETE FROM user_allergens WHERE name = ?", (cleaned,)
        )
        return cursor.rowcount > 0


def lookup_synonym(term: str) -> list[str]:
    """Exact match. Returns every canonical this term maps to ([] if none)."""
    cleaned = clean_name(term)
    if not cleaned:
        return []

    with closing(get_connection()) as conn:
        rows = conn.execute(
            "SELECT canonical FROM synonyms WHERE term = ?", (cleaned,)
        ).fetchall()
        return [r["canonical"] for r in rows]

def get_synonym_terms(canonical: str) -> list[str]:
    """Every term that maps to this allergen ([] if none, e.g. custom ones)."""
    cleaned = clean_name(canonical)
    if not cleaned:
        return []

    with closing(get_connection()) as conn:
        rows = conn.execute(
            "SELECT term FROM synonyms WHERE canonical = ?", (cleaned,)
        ).fetchall()
        return [r["term"] for r in rows]

def lookup_contained(text: str, min_length: int = 5) -> list[tuple[str, str]]:
    """
    Fallback for OCR noise: finds seed terms appearing INSIDE the text,
    e.g. "fpeanuts" -> [("peanuts", "peanuts")]
    Returns (term, canonical) pairs so UI can show which term matched
    """
    cleaned = " ".join(text.lower().split()) if isinstance(text, str) else ""
    if not cleaned:
        return []

    with closing(get_connection()) as conn:
        rows = conn.execute(
            "SELECT term, canonical FROM synonyms "
            "WHERE LENGTH(term) >= ? AND INSTR(?, term) > 0",
            (min_length, cleaned),
        ).fetchall()
        return [(r["term"], r["canonical"]) for r in rows]

def clear_profile() -> None:
    with closing(get_connection()) as conn, conn:
        conn.execute("DELETE FROM user_allergens")