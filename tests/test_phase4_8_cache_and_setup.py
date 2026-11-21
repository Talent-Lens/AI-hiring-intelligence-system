# tests/test_phase4_8_cache_and_setup.py
import os
import sqlite3
import pytest
from pydantic import BaseModel

from NLP_Engine.llm.cache import LLMCache, is_mock_identifier
from NLP_Engine.llm.orchestrator import LLMOrchestrator, LLMProvider


class SimpleTestSchema(BaseModel):
    greeting: str
    number: int


class ScriptedProvider(LLMProvider):
    def __init__(self, name: str, response_dict: dict):
        super().__init__(name, {})
        self.response_dict = response_dict
        self.call_count = 0

    def generate_structured(self, prompt, system_prompt, schema, task_name, model_override=None):
        self.call_count += 1
        obj = schema.model_validate(self.response_dict)
        usage = {
            "latency_ms": 5.0,
            "input_tokens": 10,
            "output_tokens": 10,
            "model": f"{self.name}-model",
            "provider": self.name
        }
        return obj, usage


def test_cache_key_changes_with_provider():
    """Cache key must incorporate provider identity so different providers never collide."""
    task = "resume_assessment"
    prompt_ver = "v1.0"
    schema_ver = "v1.0"
    input_text = "Software Engineer with Python experience"

    key_gemini = LLMCache.compute_key(task, prompt_ver, schema_ver, input_text, provider="gemini")
    key_groq = LLMCache.compute_key(task, prompt_ver, schema_ver, input_text, provider="groq")
    key_mock = LLMCache.compute_key(task, prompt_ver, schema_ver, input_text, provider="mock_prov")

    assert key_gemini != key_groq
    assert key_gemini != key_mock
    assert key_groq != key_mock


def test_mock_run_does_not_poison_production_cache(tmp_path):
    """
    A mock run followed by a live (or simulated live) run of the same task and input
    must NOT return the mock result; mock runs must never write to SQLite cache.
    """
    db_file = str(tmp_path / "test_cache.db")
    cache = LLMCache(db_path=db_file)

    mock_resp = {"greeting": "hello_from_mock", "number": 100}
    live_resp = {"greeting": "hello_from_live", "number": 200}

    mock_prov = ScriptedProvider("mock_test_provider", mock_resp)
    live_prov = ScriptedProvider("gemini_live_provider", live_resp)

    # 1. Run with mock provider
    orch_mock = LLMOrchestrator(providers=[mock_prov])
    orch_mock.cache = cache
    orch_mock.cache_enabled = True

    res1, usage1 = orch_mock.execute_structured(
        prompt="evaluate candidate",
        system_prompt="sys",
        schema=SimpleTestSchema,
        task_name="test_task"
    )
    assert res1.greeting == "hello_from_mock"
    assert usage1["cache_hit"] is False
    assert mock_prov.call_count == 1

    # Verify SQLite cache is EMPTY because mock providers are quarantined to in-memory cache
    with sqlite3.connect(db_file) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM response_cache")
        sqlite_count = cursor.fetchone()[0]
        assert sqlite_count == 0, "Mock provider must never write to production SQLite cache!"

    # 2. Run with live provider on the EXACT same prompt
    orch_live = LLMOrchestrator(providers=[live_prov])
    orch_live.cache = cache
    orch_live.cache_enabled = True

    res2, usage2 = orch_live.execute_structured(
        prompt="evaluate candidate",
        system_prompt="sys",
        schema=SimpleTestSchema,
        task_name="test_task"
    )
    assert res2.greeting == "hello_from_live"
    assert usage2["cache_hit"] is False  # Must NOT be a cache hit from mock!
    assert live_prov.call_count == 1

    # Verify SQLite cache now has the live entry
    with sqlite3.connect(db_file) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT provider, model FROM response_cache")
        row = cursor.fetchone()
        assert row is not None
        assert row[0] == "gemini_live_provider"


def test_sqlite_refuses_to_serve_mock_entry_to_live_caller(tmp_path):
    """Even if an entry with mock provider is manually inserted into SQLite, live callers refuse it."""
    db_file = str(tmp_path / "test_cache.db")
    cache = LLMCache(db_path=db_file)

    task = "test_task"
    input_text = "test prompt"
    key = LLMCache.compute_key(task, "v1.0", "v1.0", input_text, provider="mock")

    # Manually inject a mock row
    with sqlite3.connect(db_file) as conn:
        conn.execute(
            """
            INSERT INTO response_cache (cache_key, task_name, provider, model, response_json, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (key, task, "mock_provider", "mock-model", '{"greeting": "poison", "number": 999}', 1000.0, 9999999999.0)
        )
        conn.commit()

    # Live caller attempts to fetch this key
    entry = cache.get(key, caller_provider="gemini_live")
    assert entry is None, "Cache get must reject mock entries when called by live provider!"

    # And verify the mock entry was purged from the database
    with sqlite3.connect(db_file) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM response_cache WHERE cache_key = ?", (key,))
        assert cursor.fetchone()[0] == 0, "Malicious/stale mock entry must be purged upon detection."


def test_scan_and_purge_mock_entries(tmp_path):
    """Startup sweep scans and deletes all legacy mock entries in SQLite."""
    db_file = str(tmp_path / "test_cache.db")
    cache = LLMCache(db_path=db_file)

    with sqlite3.connect(db_file) as conn:
        conn.execute(
            "INSERT INTO response_cache (cache_key, task_name, provider, model, response_json, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("k1", "task", "scripted_prov", "m1", "{}", 1.0, 9999999999.0)
        )
        conn.execute(
            "INSERT INTO response_cache (cache_key, task_name, provider, model, response_json, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("k2", "task", "gemini", "mock-model", "{}", 1.0, 9999999999.0)
        )
        conn.execute(
            "INSERT INTO response_cache (cache_key, task_name, provider, model, response_json, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("k3", "task", "gemini", "gemini-1.5-flash", "{}", 1.0, 9999999999.0)
        )
        conn.commit()

    purged = cache.scan_and_purge_mock_entries()
    assert purged == 2

    with sqlite3.connect(db_file) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT cache_key, provider FROM response_cache")
        remaining = cursor.fetchall()
        assert len(remaining) == 1
        assert remaining[0][0] == "k3"
        assert remaining[0][1] == "gemini"
