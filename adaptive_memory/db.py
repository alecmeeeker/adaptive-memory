"""
Database connection management for Adaptive Memory.

Provides a get_connection() context manager compatible with psycopg3.
Reads DB_DSN from environment variables.
"""

import os
import logging
from contextlib import contextmanager
from typing import Generator

import psycopg
from psycopg.rows import dict_row

logger = logging.getLogger(__name__)

# Default DSN for local development (matches docker-compose.yml)
DEFAULT_DSN = "dbname=adaptive_memory user=postgres host=localhost port=5432"


@contextmanager
def get_connection() -> Generator[psycopg.Connection, None, None]:
    """
    Get a database connection as a context manager.

    Reads DB_DSN from environment. Falls back to local defaults.

    Usage:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(...)
    """
    dsn = os.environ.get("DB_DSN", DEFAULT_DSN)
    conn = None
    try:
        conn = psycopg.connect(dsn, row_factory=dict_row)
        yield conn
    finally:
        if conn is not None:
            conn.close()
