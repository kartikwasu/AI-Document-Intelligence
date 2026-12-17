
import sqlite3

from pathlib import Path
from contextlib import closing

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DB_PATH = DATA_DIR / "document_access.db"


def initialize_document_access():

    with closing(
        sqlite3.connect(DB_PATH)
    ) as connection:

        with connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS
                document_access (
                    user_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    created_at DATETIME
                        DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (
                        user_id,
                        document_id
                    )
                )
            """)


def grant_document_access(
    user_id,
    document_id
):

    with closing(
        sqlite3.connect(DB_PATH)
    ) as connection:

        with connection:

            connection.execute("""
                INSERT OR IGNORE INTO
                document_access (
                    user_id,
                    document_id
                )
                VALUES (?, ?)
            """, (
                user_id,
                document_id
            ))


def has_document_access(
    user_id,
    document_id
):

    with closing(
        sqlite3.connect(DB_PATH)
    ) as connection:

        result = connection.execute("""
            SELECT 1
            FROM document_access
            WHERE user_id = ?
            AND document_id = ?
        """, (
            user_id,
            document_id
        )).fetchone()

    return result is not None


initialize_document_access()
