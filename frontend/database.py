
import sqlite3
import json
import uuid

from pathlib import Path
from contextlib import contextmanager

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "chat_history.db"

DOCUMENT_DIR = DATA_DIR / "chat_documents"
DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)


@contextmanager
def get_connection():

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


# Initialize Database

def initialize_database():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL,
                document_name TEXT,
                document_path TEXT,
                created_at DATETIME
                    DEFAULT CURRENT_TIMESTAMP
            )
        """)

        columns = [
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(conversations)"
            ).fetchall()
        ]

        if "user_id" not in columns:

            conn.execute("""
                ALTER TABLE conversations
                ADD COLUMN user_id TEXT
            """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources TEXT DEFAULT '[]',
                created_at DATETIME
                    DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (conversation_id)
                REFERENCES conversations(id)
                ON DELETE CASCADE
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_conversations_user
            ON conversations(user_id)
        """)


# Create Conversation

def create_conversation(user_id):

    chat_id = str(uuid.uuid4())

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO conversations
            (id, user_id, title)
            VALUES (?, ?, ?)
        """, (
            chat_id,
            user_id,
            "New Chat"
        ))

    return chat_id


# Get User Conversations

def get_conversations(user_id):

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT *
            FROM conversations
            WHERE user_id = ?
            ORDER BY created_at DESC, rowid DESC
        """, (user_id,)).fetchall()

    return [dict(row) for row in rows]


# Get Single Conversation

def get_conversation(chat_id, user_id):

    with get_connection() as conn:

        row = conn.execute("""
            SELECT *
            FROM conversations
            WHERE id = ? AND user_id = ?
        """, (
            chat_id,
            user_id
        )).fetchone()

    return dict(row) if row else None


# Update Conversation Title

def update_title(chat_id, title, user_id):

    with get_connection() as conn:

        conn.execute("""
            UPDATE conversations
            SET title = ?
            WHERE id = ? AND user_id = ?
        """, (
            title,
            chat_id,
            user_id
        ))


# Save Document

def save_document(
    chat_id,
    filename,
    content,
    user_id
):

    if not get_conversation(chat_id, user_id):
        raise PermissionError("Access denied.")

    path = DOCUMENT_DIR / f"{chat_id}.pdf"

    path.write_bytes(content)

    with get_connection() as conn:

        conn.execute("""
            UPDATE conversations
            SET document_name = ?,
                document_path = ?
            WHERE id = ? AND user_id = ?
        """, (
            filename,
            str(path),
            chat_id,
            user_id
        ))


# Save Message

def save_message(
    chat_id,
    role,
    content,
    user_id,
    sources=None
):

    with get_connection() as conn:

        result = conn.execute("""
            INSERT INTO messages (
                conversation_id,
                role,
                content,
                sources
            )
            SELECT id, ?, ?, ?
            FROM conversations
            WHERE id = ? AND user_id = ?
        """, (
            role,
            content,
            json.dumps(sources or []),
            chat_id,
            user_id
        ))

        if result.rowcount != 1:
            raise PermissionError("Access denied.")


# Get Conversation Messages

def get_messages(chat_id, user_id):

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT
                m.role,
                m.content,
                m.sources,
                m.created_at
            FROM messages m
            JOIN conversations c
            ON m.conversation_id = c.id
            WHERE c.id = ?
            AND c.user_id = ?
            ORDER BY m.id ASC
        """, (
            chat_id,
            user_id
        )).fetchall()

    messages = []

    for row in rows:

        message = dict(row)

        message["sources"] = json.loads(
            message["sources"] or "[]"
        )

        messages.append(message)

    return messages


# Delete Conversation

def delete_conversation(chat_id, user_id):

    with get_connection() as conn:

        result = conn.execute("""
            DELETE FROM conversations
            WHERE id = ? AND user_id = ?
        """, (
            chat_id,
            user_id
        ))

        deleted = result.rowcount == 1

    if deleted:

        path = DOCUMENT_DIR / f"{chat_id}.pdf"

        if path.exists():
            path.unlink()


if __name__ == "__main__":

    initialize_database()

    print("User-specific chat database ready.")
