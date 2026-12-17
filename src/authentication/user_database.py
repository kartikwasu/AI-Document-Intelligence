
import sqlite3
import uuid

from pathlib import Path
from contextlib import contextmanager


# ----------------------------------------
# Database Configuration
# ----------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"

DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "users.db"


# ----------------------------------------
# Database Connection
# ----------------------------------------

@contextmanager
def get_connection():

    connection = sqlite3.connect(DB_PATH)

    connection.row_factory = sqlite3.Row

    try:

        yield connection

        connection.commit()

    except Exception:

        connection.rollback()

        raise

    finally:

        connection.close()


# ----------------------------------------
# Initialize User Database
# ----------------------------------------

def initialize_user_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (

                id TEXT PRIMARY KEY,

                full_name TEXT NOT NULL,

                email TEXT NOT NULL UNIQUE,

                password_hash TEXT NOT NULL,

                created_at DATETIME
                    DEFAULT CURRENT_TIMESTAMP

            )
        """)


# ----------------------------------------
# Create New User
# ----------------------------------------

def create_user(full_name, email, password_hash):

    user_id = str(uuid.uuid4())

    email = email.lower().strip()

    with get_connection() as connection:

        connection.execute("""
            INSERT INTO users (
                id,
                full_name,
                email,
                password_hash
            )

            VALUES (?, ?, ?, ?)

        """, (
            user_id,
            full_name.strip(),
            email,
            password_hash
        ))

    return user_id


# ----------------------------------------
# Find User by Email
# ----------------------------------------

def get_user_by_email(email):

    email = email.lower().strip()

    with get_connection() as connection:

        user = connection.execute("""
            SELECT *
            FROM users
            WHERE email = ?

        """, (email,)).fetchone()

    return dict(user) if user else None


# ----------------------------------------
# Find User by ID
# ----------------------------------------

def get_user_by_id(user_id):

    with get_connection() as connection:

        user = connection.execute("""
            SELECT *
            FROM users
            WHERE id = ?

        """, (user_id,)).fetchone()

    return dict(user) if user else None


# ----------------------------------------
# Test Database Initialization
# ----------------------------------------

if __name__ == "__main__":

    initialize_user_database()

    print("User database created successfully.")

    print("Database location:", DB_PATH)
