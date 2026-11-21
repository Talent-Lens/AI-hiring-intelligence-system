# NLP_Engine/llm/observability.py
import json
import logging
import time
from typing import Optional, Dict, Any

logger = logging.getLogger("hirevision.llm")

class LLMObservability:
    """
    Structured JSON logger for LLM calls.
    Ensures telemetry (latency, tokens, provider, cache) is logged
    without leaking PII or raw resume content.
    """

    @staticmethod
    def log_call(
        task_name: str,
        provider: str,
        model: str,
        latency_ms: float,
        success: bool,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        cache_hit: bool = False,
        retries: int = 0,
        error: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None
    ) -> None:
        payload = {
            "timestamp": time.time(),
            "event": "llm_call",
            "task": task_name,
            "provider": provider,
            "model": model,
            "latency_ms": round(latency_ms, 2),
            "success": success,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_hit": cache_hit,
            "retries": retries,
            "error": error
        }
        if extra:
            # Filter out any sensitive-looking fields
            safe_extra = {k: v for k, v in extra.items() if k not in ("prompt", "resume_text", "raw_response", "candidate_name")}
            payload["extra"] = safe_extra

        log_line = json.dumps(payload)
        if success:
            logger.info(log_line)
        else:
            logger.warning(log_line)
