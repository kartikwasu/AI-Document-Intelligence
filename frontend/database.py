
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

# Create database tables
def initialize_database():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                document_name TEXT,
                document_path TEXT,
                created_at DATETIME
                    DEFAULT CURRENT_TIMESTAMP
            )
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

# Create a new conversation
def create_conversation():

    chat_id = str(uuid.uuid4())

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO conversations (id, title)
            VALUES (?, ?)
        """, (chat_id, "New Chat"))

    return chat_id

# Retrieve all conversations
def get_conversations():

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT * FROM conversations
            ORDER BY created_at DESC, rowid DESC
        """).fetchall()

        return [dict(row) for row in rows]

# Retrieve one conversation
def get_conversation(chat_id):

    with get_connection() as conn:

        row = conn.execute("""
            SELECT * FROM conversations
            WHERE id = ?
        """, (chat_id,)).fetchone()

        return dict(row) if row else None

# Update conversation title
def update_title(chat_id, title):

    with get_connection() as conn:

        conn.execute("""
            UPDATE conversations
            SET title = ?
            WHERE id = ?
        """, (title, chat_id))

# Save document information
def save_document(chat_id, filename, content):

    path = DOCUMENT_DIR / f"{chat_id}.pdf"

    path.write_bytes(content)

    with get_connection() as conn:

        conn.execute("""
            UPDATE conversations
            SET document_name = ?,
                document_path = ?
            WHERE id = ?
        """, (filename, str(path), chat_id))

# Save messages permanently
def save_message(chat_id, role, content, sources=None):

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO messages (
                conversation_id,
                role,
                content,
                sources
            )
            VALUES (?, ?, ?, ?)
        """, (
            chat_id,
            role,
            content,
            json.dumps(sources or [])
        ))

# Retrieve previous messages
def get_messages(chat_id):

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT role, content, sources, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
        """, (chat_id,)).fetchall()

        messages = []

        for row in rows:

            message = dict(row)

            message["sources"] = json.loads(
                message["sources"]
            )

            messages.append(message)

        return messages

# Delete a conversation and its messages
def delete_conversation(chat_id):

    with get_connection() as conn:

        conn.execute("""
            DELETE FROM conversations
            WHERE id = ?
        """, (chat_id,))

    path = DOCUMENT_DIR / f"{chat_id}.pdf"

    if path.exists():
        path.unlink()

if __name__ == "__main__":

    initialize_database()

    print("Chat history database created successfully.")
    print("Database location:", DB_PATH)