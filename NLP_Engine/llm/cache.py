# NLP_Engine/llm/cache.py
import os
import sqlite3
import json
import time
import hashlib
import threading
from typing import Optional, Dict, Any, Tuple
from pathlib import Path


def is_mock_identifier(identifier: Optional[str]) -> bool:
    """Returns True if the provider or model string identifies a test or mock harness."""
    if not identifier:
        return False
    name_low = identifier.lower().strip()
    return any(k in name_low for k in ["mock", "scripted", "fake", "test", "dummy"])


class LLMCache:
    """
    SQLite persistent cache for live LLM responses with provider isolation
    and mock quarantine.
    Caches responses keyed on (provider, task, prompt_ver, schema_ver, input_hash).
    """

    def __init__(self, db_path: str = "cache/llm_cache.db", default_ttl_seconds: int = 604800):
        self.db_path = db_path
        self.default_ttl = default_ttl_seconds
        self._lock = threading.Lock()
        self._ensure_table()

    def _ensure_table(self):
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        with self._lock, sqlite3.connect(self.db_path, timeout=15.0) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS response_cache (
                    cache_key TEXT PRIMARY KEY,
                    task_name TEXT,
                    provider TEXT DEFAULT '',
                    model TEXT,
                    response_json TEXT,
                    created_at REAL,
                    expires_at REAL
                )
            """)
            # Migration check: if provider column missing from existing table, add it
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(response_cache)")
            columns = [col[1] for col in cursor.fetchall()]
            if "provider" not in columns:
                cursor.execute("ALTER TABLE response_cache ADD COLUMN provider TEXT DEFAULT ''")

            conn.execute("CREATE INDEX IF NOT EXISTS idx_cache_expires ON response_cache(expires_at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_cache_provider ON response_cache(provider)")
            conn.commit()

    @staticmethod
    def compute_key(
        task_name: str,
        prompt_version: str,
        schema_version: str,
        input_text: str,
        provider: str = ""
    ) -> str:
        """Computes SHA-256 cache key including provider identity to guarantee isolation."""
        input_hash = hashlib.sha256(input_text.encode("utf-8")).hexdigest()
        provider_clean = (provider or "").lower().strip()
        raw_key = f"{provider_clean}:{task_name}:{prompt_version}:{schema_version}:{input_hash}"
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def get(self, cache_key: str, caller_provider: str = "") -> Optional[Tuple[Dict[str, Any], str]]:
        """
        Returns (response_dict, model) if cache hit and not expired.
        Strictly enforces quarantine: mock entries are never served to live callers.
        """
        now = time.time()
        try:
            with sqlite3.connect(self.db_path, timeout=10.0) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT response_json, model, expires_at, provider FROM response_cache WHERE cache_key = ?",
                    (cache_key,)
                )
                row = cursor.fetchone()
                if not row:
                    return None
                response_json, model, expires_at, stored_provider = row

                # Check expiration
                if expires_at and expires_at < now:
                    cursor.execute("DELETE FROM response_cache WHERE cache_key = ?", (cache_key,))
                    conn.commit()
                    return None

                is_entry_mock = is_mock_identifier(stored_provider) or is_mock_identifier(model)
                is_caller_mock = is_mock_identifier(caller_provider)

                # Strict quarantine: mock entries must NEVER be served to live callers
                if is_entry_mock and not is_caller_mock:
                    cursor.execute("DELETE FROM response_cache WHERE cache_key = ?", (cache_key,))
                    conn.commit()
                    return None

                # Live entries should not be returned to mock callers either
                if not is_entry_mock and is_caller_mock and stored_provider:
                    return None

                return json.loads(response_json), model
        except Exception:
            return None

    def set(
        self,
        cache_key: str,
        task_name: str,
        model: str,
        response_dict: Dict[str, Any],
        provider: str = "",
        ttl_seconds: Optional[int] = None
    ) -> None:
        """
        Stores response in cache with TTL and provider identity.
        Refuses to write mock or scripted provider entries to production SQLite cache.
        """
        # Quarantine: never write mock entries to persistent SQLite cache
        if is_mock_identifier(provider) or is_mock_identifier(model):
            return

        now = time.time()
        ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl
        expires_at = now + ttl if ttl > 0 else 0.0

        try:
            with self._lock, sqlite3.connect(self.db_path, timeout=15.0) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO response_cache
                    (cache_key, task_name, provider, model, response_json, created_at, expires_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (cache_key, task_name, provider.lower().strip(), model, json.dumps(response_dict), now, expires_at)
                )
                conn.commit()
        except Exception:
            pass

    def scan_and_purge_mock_entries(self) -> int:
        """
        Scans SQLite cache for any entries containing mock or scripted identifiers
        in provider or model, reports and deletes them. Returns count of purged rows.
        """
        try:
            with sqlite3.connect(self.db_path, timeout=10.0) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT COUNT(*) FROM response_cache
                    WHERE lower(provider) LIKE '%mock%'
                       OR lower(provider) LIKE '%scripted%'
                       OR lower(provider) LIKE '%fake%'
                       OR lower(provider) LIKE '%test%'
                       OR lower(model) LIKE '%mock%'
                       OR lower(model) LIKE '%scripted%'
                       OR lower(model) LIKE '%fake%'
                       OR lower(model) LIKE '%test%'
                """)
                count = cursor.fetchone()[0]
                if count > 0:
                    cursor.execute("""
                        DELETE FROM response_cache
                        WHERE lower(provider) LIKE '%mock%'
                           OR lower(provider) LIKE '%scripted%'
                           OR lower(provider) LIKE '%fake%'
                           OR lower(provider) LIKE '%test%'
                           OR lower(model) LIKE '%mock%'
                           OR lower(model) LIKE '%scripted%'
                           OR lower(model) LIKE '%fake%'
                           OR lower(model) LIKE '%test%'
                    """)
                    conn.commit()
                return count
        except Exception:
            return 0
