# NLP_Engine/llm/orchestrator.py
import os
import sys
import time
import yaml
from pathlib import Path
from typing import Type, TypeVar, Tuple, Dict, Any, Optional, List, Set
from pydantic import BaseModel
from dotenv import load_dotenv

# Automatically load environment variables from .env if present (skipped under pytest)
if "pytest" not in sys.modules and "PYTEST_CURRENT_TEST" not in os.environ:
    load_dotenv()

from NLP_Engine.llm.base_provider import (
    LLMProvider, RateLimited, DailyQuotaExhausted,
    ProviderDown, InvalidOutput, LLMUnavailable, ModelNotFound
)
from NLP_Engine.llm.gemini_provider import GeminiProvider
from NLP_Engine.llm.groq_provider import GroqProvider
from NLP_Engine.llm.cache import LLMCache
from NLP_Engine.llm.observability import LLMObservability
from NLP_Engine.llm.schemas import SCHEMA_VERSION

T = TypeVar("T", bound=BaseModel)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "llm.yaml"

class QuotaEstimator:
    """
    Estimates daily call requirements for bulk screening batches against configured quotas.
    """

    @classmethod
    def estimate(
        cls,
        num_resumes: int,
        calls_per_resume: Optional[int] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        cfg = config or {}
        cpr = calls_per_resume or cfg.get("feature_flags", {}).get("calls_per_resume", 1)
        # 1 JD parsing call + (num_resumes * calls_per_resume)
        total_calls = 1 + (num_resumes * cpr)

        primary_rpd = cfg.get("providers", {}).get("primary", {}).get("rate_limits", {}).get("requests_per_day", 1500)
        fallback_rpd = cfg.get("providers", {}).get("fallback", {}).get("rate_limits", {}).get("requests_per_day", 14400)

        primary_covered = total_calls <= primary_rpd
        fallback_covered = total_calls <= fallback_rpd

        return {
            "resumes_count": num_resumes,
            "calls_per_resume": cpr,
            "estimated_calls": total_calls,
            "primary_rpd_limit": primary_rpd,
            "primary_sufficient": primary_covered,
            "fallback_rpd_limit": fallback_rpd,
            "fallback_sufficient": fallback_covered,
            "daily_limits_cover_batch": primary_covered or fallback_covered
        }

class LLMOrchestrator:
    """
    Orchestrates primary and fallback LLM providers, rate limiting,
    automatic retries on validation failure, daily quota tracking,
    SQLite caching, and observability.
    """

    def __init__(self, config_path: Optional[str] = None, providers: Optional[List[LLMProvider]] = None):
        self.config = self._load_config(config_path or str(DEFAULT_CONFIG_PATH))
        cache_cfg = self.config.get("cache", {})
        backend = str(cache_cfg.get("backend", "auto")).lower()
        use_redis = True if backend == "redis" else (False if backend == "sqlite" else None)
        self.cache = LLMCache(
            db_path=cache_cfg.get("db_path") if backend == "sqlite" else None,
            default_ttl_seconds=cache_cfg.get("default_ttl_seconds", 604800),
            use_redis=use_redis,
        )
        self.cache_enabled = self.config.get("cache", {}).get("enabled", True)
        self.max_retries = self.config.get("resilience", {}).get("max_retries", 2)
        self.retry_delay = self.config.get("resilience", {}).get("retry_delay_seconds", 1.5)
        self.exhausted_providers: Set[str] = set()
        self.mock_cache: Dict[str, Tuple[Dict[str, Any], str]] = {}

        # Scan and purge any stale mock/scripted entries on startup
        self.cache.scan_and_purge_mock_entries()

        if providers is not None:
            self.providers = providers
        else:
            self.providers = self._init_default_providers()

    def _load_config(self, path_str: str) -> Dict[str, Any]:
        p = Path(path_str)
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    def _init_default_providers(self) -> List[LLMProvider]:
        provs = []
        cfg_providers = self.config.get("providers", {})
        if "primary" in cfg_providers:
            provs.append(GeminiProvider(cfg_providers["primary"]))
        if "fallback" in cfg_providers:
            provs.append(GroqProvider(cfg_providers["fallback"]))
        return provs

    def is_enabled(self) -> bool:
        env_val = os.getenv("USE_LLM_LAYER")
        if env_val is not None:
            return env_val.strip().lower() in ("true", "1", "yes")
        return bool(self.config.get("feature_flags", {}).get("use_llm_layer", False))

    def reset_exhausted_providers(self):
        """Clears memory of daily-exhausted providers (e.g. for testing or after midnight)."""
        self.exhausted_providers.clear()

    def execute_structured(
        self,
        prompt: str,
        system_prompt: str,
        schema: Type[T],
        task_name: str,
        prompt_version: str = "v1.0"
    ) -> Tuple[T, Dict[str, Any]]:
        """
        Executes structured generation using cache -> primary -> fallback chain.
        """
        from NLP_Engine.llm.cache import is_mock_identifier

        # 1. Check cache across providers in priority order (deterministic reuse even after failover)
        if self.cache_enabled:
            for prov in self.providers:
                prov_name = prov.name
                is_prov_mock = is_mock_identifier(prov_name)
                prov_model = getattr(prov, "default_eval_model", "") if "eval" in task_name.lower() else getattr(prov, "default_extraction_model", "")
                prov_cache_key = LLMCache.compute_key(
                    task_name=task_name,
                    prompt_version=f"{prompt_version}:{prov_model}" if prov_model else prompt_version,
                    schema_version=SCHEMA_VERSION,
                    input_text=prompt,
                    provider=prov_name
                )
                cached_entry = (
                    self.mock_cache.get(prov_cache_key)
                    if is_prov_mock
                    else self.cache.get(prov_cache_key, caller_provider=prov_name)
                )
                if cached_entry:
                    resp_dict, cached_model = cached_entry
                    try:
                        obj = schema.model_validate(resp_dict)
                        usage = {
                            "latency_ms": 0.0,
                            "cache_hit": True,
                            "model": cached_model,
                            "provider": "cache",
                            "retries": 0
                        }
                        LLMObservability.log_call(
                            task_name=task_name,
                            provider="cache",
                            model=cached_model,
                            latency_ms=0.0,
                            success=True,
                            cache_hit=True
                        )
                        return obj, usage
                    except Exception:
                        pass

        # 2. Iterate through provider chain
        last_error = None
        for prov_idx, provider in enumerate(self.providers):
            if provider.name in self.exhausted_providers:
                # Daily limit reached earlier in session, fail over immediately
                continue

            curr_prompt = prompt
            retries_used = 0

            for attempt in range(self.max_retries + 1):
                try:
                    validated_obj, usage = provider.generate_structured(
                        prompt=curr_prompt,
                        system_prompt=system_prompt,
                        schema=schema,
                        task_name=task_name
                    )

                    usage["cache_hit"] = False
                    usage["retries"] = retries_used
                    usage["fallback_used"] = (prov_idx > 0)

                    # Store in cache (using identical model key calculation as lookup)
                    if self.cache_enabled:
                        key_model = getattr(provider, "default_eval_model", "") if "eval" in task_name.lower() else getattr(provider, "default_extraction_model", "")
                        stored_model = usage.get("model", "") or key_model
                        prov_key = LLMCache.compute_key(
                            task_name=task_name,
                            prompt_version=f"{prompt_version}:{key_model}" if key_model else prompt_version,
                            schema_version=SCHEMA_VERSION,
                            input_text=prompt,
                            provider=provider.name
                        )
                        if is_mock_identifier(provider.name):
                            self.mock_cache[prov_key] = (validated_obj.model_dump(), stored_model)
                        else:
                            self.cache.set(
                                cache_key=prov_key,
                                task_name=task_name,
                                model=stored_model,
                                response_dict=validated_obj.model_dump(),
                                provider=provider.name
                            )

                    import hashlib
                    prompt_hash = hashlib.sha256(curr_prompt.encode("utf-8")).hexdigest()

                    LLMObservability.log_call(
                        task_name=task_name,
                        provider=provider.name,
                        model=usage.get("model", ""),
                        latency_ms=usage.get("latency_ms", 0.0),
                        success=True,
                        input_tokens=usage.get("input_tokens"),
                        output_tokens=usage.get("output_tokens"),
                        cache_hit=False,
                        retries=retries_used,
                        extra={"prompt_sha256": prompt_hash}
                    )
                    return validated_obj, usage

                except InvalidOutput as err:
                    retries_used += 1
                    last_error = err
                    if attempt < self.max_retries:
                        curr_prompt = (
                            f"{prompt}\n\n"
                            f"[SYSTEM CORRECTION REQUIRED]: Your previous response failed schema validation:\n"
                            f"{str(err)}\n"
                            f"Please output strictly conforming JSON matching the required schema."
                        )
                        time.sleep(self.retry_delay)
                        continue
                    else:
                        break

                except ModelNotFound as err:
                    last_error = err
                    print(f"[Orchestrator] Model '{err.model}' not found on provider '{err.provider}'. Failing over immediately without retry.")
                    break

                except DailyQuotaExhausted as err:
                    last_error = err
                    # Daily quota exhausted: do NOT sleep/retry, mark exhausted immediately and fail over
                    self.exhausted_providers.add(provider.name)
                    break

                except RateLimited as err:
                    last_error = err
                    if err.retry_after and err.retry_after <= 2.0:
                        time.sleep(err.retry_after)
                        continue
                    break

                except ProviderDown as err:
                    retries_used += 1
                    last_error = err
                    if attempt < 1 and self.max_retries >= 1:
                        time.sleep(self.retry_delay)
                        continue
                    break

                except Exception as err:
                    last_error = err
                    break

        # If we reach here, all providers in the chain failed or were exhausted
        LLMObservability.log_call(
            task_name=task_name,
            provider="chain",
            model="none",
            latency_ms=0.0,
            success=False,
            error=str(last_error)
        )
        if isinstance(last_error, InvalidOutput):
            raise last_error
        raise LLMUnavailable(f"All configured LLM providers failed. Last error: {str(last_error)}")
