import asyncio
import os
import sys
from typing import Any, Dict, List, Optional

if "pytest" not in sys.modules and "PYTEST_CURRENT_TEST" not in os.environ:
    from dotenv import load_dotenv

    load_dotenv()

from arq import create_pool
from arq.connections import RedisSettings

from Backend.redis_client import get_redis_url
from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.job_parser import build_job_data
from NLP_Engine.decision.scorer import load_scoring_config
from NLP_Engine.jobs.job_service import JobService

_job_service: Optional[JobService] = None


def get_worker_job_service() -> JobService:
    global _job_service
    if _job_service is None:
        _job_service = JobService()
    return _job_service


def get_arq_redis_settings() -> RedisSettings:
    url = get_redis_url() or "redis://localhost:6379/0"
    settings = RedisSettings.from_dsn(url)
    if url.startswith("rediss://"):
        cert_reqs = (os.getenv("REDIS_SSL_CERT_REQS") or "none").strip().lower()
        if cert_reqs == "none":
            settings.ssl = True
    return settings


async def run_screen_job_task(ctx: Dict[str, Any], job_id: str) -> Dict[str, Any]:
    """
    ARQ async task: processes all remaining 'pending' candidates for `job_id` concurrently
    with bounded LLM concurrency, then finalizes the pool summary.
    On crash recovery, completed candidates are skipped atomically via claim_pending_candidate().
    """
    service = ctx.get("job_service") or get_worker_job_service()
    job = service.store.get_job(job_id)
    if not job or job.get("status") == "cancelled":
        return {"job_id": job_id, "status": "cancelled_or_missing"}

    service.store.reset_stuck_processing_candidates(job_id)
    pending_ids = service.store.get_pending_candidate_ids(job_id)
    if not pending_ids:
        return await asyncio.to_thread(service.finalize_screen_job, job_id)

    service.store.update_job_status(job_id, status="running")

    job_ctx = {
        "jd_text": job["jd_text"],
        "job_data": build_job_data(job["jd_text"]),
        "jd_profile": build_deterministic_profile(job["jd_text"]),
        "criteria": job.get("criteria", []),
        "scoring_cfg": load_scoring_config(),
    }

    concurrency = max(1, int(os.getenv("LLM_CONCURRENCY", "8")))
    sem = asyncio.Semaphore(concurrency)

    async def _run_one(cid: str):
        async with sem:
            cur = await asyncio.to_thread(service.store.get_job, job_id)
            if cur and cur.get("status") == "cancelled":
                return {"candidate_id": cid, "skipped": "cancelled"}
            return await asyncio.to_thread(service.process_single_candidate, job_id, cid, job_ctx)

    await asyncio.gather(*(_run_one(cid) for cid in pending_ids))
    return await asyncio.to_thread(service.finalize_screen_job, job_id)


async def process_single_candidate_task(ctx: Dict[str, Any], job_id: str, candidate_id: str) -> Dict[str, Any]:
    service = ctx.get("job_service") or get_worker_job_service()
    return await asyncio.to_thread(service.process_single_candidate, job_id, candidate_id)


async def process_interview_submission_task(
    ctx: Dict[str, Any],
    token: str,
    recording_keys: List[str],
    client_transcripts: List[str],
    is_written_mode: bool,
    proctoring_events: Dict[str, Any],
) -> Dict[str, Any]:
    """ARQ async task replacing raw threading.Thread for interview recording evaluation."""
    from Backend.main import process_interview_submission_from_storage

    return await asyncio.to_thread(
        process_interview_submission_from_storage,
        token,
        recording_keys,
        client_transcripts,
        is_written_mode,
        proctoring_events,
    )


async def on_worker_startup(ctx: Dict[str, Any]) -> None:
    service = get_worker_job_service()
    ctx["job_service"] = service
    # Preload lightweight NLP singletons once per worker process (no prefork duplication)
    try:
        from NLP_Engine.model_singleton import get_model
        from NLP_Engine.skill_extractor import _ensure_nlp_and_matcher

        await asyncio.to_thread(get_model)
        await asyncio.to_thread(_ensure_nlp_and_matcher)
    except Exception as exc:
        print(f"[Worker Startup] Non-fatal NLP warmup warning: {exc}")

    # Reconcile any interrupted jobs after crash/restart
    try:
        for job in service.store.list_interrupted_jobs():
            service.store.reset_stuck_processing_candidates(job["id"])
            asyncio.create_task(run_screen_job_task(ctx, job["id"]))
    except Exception as exc:
        print(f"[Worker Startup] Job reconciliation warning: {exc}")


async def enqueue_screen_job_async(job_id: str) -> bool:
    url = get_redis_url()
    if not url:
        return False
    pool = await create_pool(get_arq_redis_settings())
    try:
        await pool.enqueue_job("run_screen_job_task", job_id)
        return True
    finally:
        await pool.aclose()


def dispatch_screen_job_sync(job_id: str) -> bool:
    """Thread-safe dispatch wrapper callable from sync JobService or FastAPI."""
    url = get_redis_url()
    if not url:
        return False
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # Run in separate event loop on worker thread if called inside active loop
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(lambda: asyncio.run(enqueue_screen_job_async(job_id))).result(timeout=5)
    return asyncio.run(enqueue_screen_job_async(job_id))


async def enqueue_interview_submission_async(
    token: str,
    recording_keys: List[str],
    client_transcripts: List[str],
    is_written_mode: bool,
    proctoring_events: Dict[str, Any],
) -> bool:
    url = get_redis_url()
    if not url:
        return False
    pool = await create_pool(get_arq_redis_settings())
    try:
        await pool.enqueue_job(
            "process_interview_submission_task",
            token,
            recording_keys,
            client_transcripts,
            is_written_mode,
            proctoring_events,
        )
        return True
    finally:
        await pool.aclose()


class WorkerSettings:
    functions = [
        run_screen_job_task,
        process_single_candidate_task,
        process_interview_submission_task,
    ]
    on_startup = on_worker_startup
    redis_settings = get_arq_redis_settings()
    max_jobs = int(os.getenv("ARQ_MAX_JOBS", "4"))
    job_timeout = int(os.getenv("ARQ_JOB_TIMEOUT_SECONDS", "1800"))
