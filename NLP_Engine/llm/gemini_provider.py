# NLP_Engine/llm/gemini_provider.py
import os
import time
import json
import re
from typing import Type, TypeVar, Tuple, Dict, Any, Optional
import httpx
from pydantic import BaseModel, ValidationError

from NLP_Engine.llm.base_provider import (
    LLMProvider, RateLimited, DailyQuotaExhausted, ProviderDown, InvalidOutput, ModelNotFound
)

T = TypeVar("T", bound=BaseModel)

class GeminiProvider(LLMProvider):
    """
    Direct REST provider for Google Gemini API via official v1beta endpoints.
    Eliminates SDK Python 3.10+ requirement for Python 3.9 environments.
    """

    def __init__(self, config: Dict[str, Any], api_key: Optional[str] = None):
        super().__init__("gemini", config)
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.base_url = config.get("base_url", "https://generativelanguage.googleapis.com/v1beta")
        self.default_extraction_model = config.get("extraction_model", "gemini-2.0-flash")
        self.default_eval_model = config.get("evaluation_model", "gemini-2.0-flash")
        self.timeout = config.get("timeout_seconds", 30.0)
        self.temperature = config.get("temperature", 0.0)
        self.max_output_tokens = config.get("max_output_tokens", 4096)
        self._client = httpx.Client(
            timeout=self.timeout,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )

    def _strip_markdown_fences(self, text: str) -> str:
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        return text.strip()

    def generate_structured(
        self,
        prompt: str,
        system_prompt: str,
        schema: Type[T],
        task_name: str,
        model_override: Optional[str] = None
    ) -> Tuple[T, Dict[str, Any]]:
        if not self.api_key:
            raise ProviderDown("GEMINI_API_KEY is not configured", provider=self.name)

        model = model_override or (
            self.default_eval_model if "eval" in task_name.lower() else self.default_extraction_model
        )
        url = f"{self.base_url}/models/{model}:generateContent"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json"
        }

        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}]
                }
            ],
            "generationConfig": {
                "temperature": self.temperature,
                "responseMimeType": "application/json",
                "maxOutputTokens": self.max_output_tokens,
                "thinkingConfig": {"thinkingBudget": 0}
            }
        }
        if system_prompt:
            payload["systemInstruction"] = {
                "parts": [{"text": system_prompt}]
            }

        start_time = time.time()
        try:
            response = self._client.post(url, json=payload, headers=headers)
        except (httpx.ConnectError, httpx.TimeoutException) as err:
            raise ProviderDown(f"Gemini connection error: {str(err)}", provider=self.name)

        latency_ms = (time.time() - start_time) * 1000

        # Handle rate limiting & quota exhaustion
        if response.status_code == 429:
            resp_lower = response.text.lower()
            if any(q in resp_lower for q in ["per day", "daily", "day limit", "quota exceeded for 24h", "rpd"]):
                raise DailyQuotaExhausted(f"Gemini daily quota exhausted: {response.text}", provider=self.name)

            retry_after = None
            if "Retry-After" in response.headers:
                try:
                    retry_after = float(response.headers["Retry-After"])
                except ValueError:
                    pass
            raise RateLimited(f"Gemini rate limit: {response.text}", retry_after=retry_after, provider=self.name)

        # Handle Model Not Found (404)
        if response.status_code == 404 or "not found" in response.text.lower():
            raise ModelNotFound(f"Gemini model '{model}' not found: {response.text}", model=model, provider=self.name)

        # Handle 5xx
        if response.status_code >= 500:
            raise ProviderDown(f"Gemini server error {response.status_code}: {response.text}", provider=self.name)

        if response.status_code != 200:
            raise ProviderDown(f"Gemini unexpected status {response.status_code}: {response.text}", provider=self.name)

        resp_data = response.json()
        try:
            candidate = resp_data["candidates"][0]
            finish_reason = candidate.get("finishReason", "")
            if finish_reason == "MAX_TOKENS":
                raise InvalidOutput("Gemini response truncated: MAX_TOKENS reached", provider=self.name)
            raw_text = candidate["content"]["parts"][0]["text"]
        except (KeyError, IndexError):
            raise InvalidOutput(f"Gemini returned empty or unexpected structure: {resp_data}", provider=self.name)

        cleaned_text = self._strip_markdown_fences(raw_text)
        try:
            data_dict = json.loads(cleaned_text)
            validated = schema.model_validate(data_dict)
        except (json.JSONDecodeError, ValidationError) as err:
            raise InvalidOutput(f"Schema validation error: {str(err)}", raw_response=raw_text, provider=self.name)

        # Extract token usage if available
        usage_meta = resp_data.get("usageMetadata", {})
        usage = {
            "latency_ms": latency_ms,
            "input_tokens": usage_meta.get("promptTokenCount"),
            "output_tokens": usage_meta.get("candidatesTokenCount"),
            "model": model,
            "provider": self.name
        }

        return validated, usage
