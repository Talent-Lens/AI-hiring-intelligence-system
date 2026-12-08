#!/usr/bin/env sh
set -eu

if [ "${RUN_MIGRATIONS:-true}" = "true" ] && [ -n "${DATABASE_URL:-}" ]; then
  echo "[Entrypoint] Running Alembic database migrations..."
  alembic upgrade head || echo "[Entrypoint] Warning: Alembic migration skipped or failed; verify DATABASE_URL."
fi

exec python start.py
