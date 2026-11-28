# NLP_Engine/llm/groq_provider.py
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

class GroqProvider(LLMProvider):
    """
    Direct REST provider for Groq Cloud API via OpenAI-compatible endpoints.
    High-speed fallback provider for structured extraction and evaluation.
    """

    def __init__(self, config: Dict[str, Any], api_key: Optional[str] = None):
        super().__init__("groq", config)
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.base_url = config.get("base_url", "https://api.groq.com/openai/v1")
        self.default_extraction_model = config.get("extraction_model", "llama-3.1-8b-instant")
        self.default_eval_model = config.get("evaluation_model", "llama-3.3-70b-versatile")
        self.timeout = config.get("timeout_seconds", 25.0)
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
            raise ProviderDown("GROQ_API_KEY is not configured", provider=self.name)

        model = model_override or (
            self.default_eval_model if "eval" in task_name.lower() else self.default_extraction_model
        )
        url = f"{self.base_url}/chat/completions"

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model,
            "messages": messages,
            "temperature": self.temperature,
            "seed": 42,
            "max_tokens": self.max_output_tokens,
            "response_format": {"type": "json_object"}
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        start_time = time.time()
        try:
            response = self._client.post(url, json=payload, headers=headers)
        except (httpx.ConnectError, httpx.TimeoutException) as err:
            raise ProviderDown(f"Groq connection error: {str(err)}", provider=self.name)

        latency_ms = (time.time() - start_time) * 1000

        # Handle rate limiting & quota exhaustion
        if response.status_code == 429:
            resp_lower = response.text.lower()
            if any(q in resp_lower for q in ["per day", "daily", "day limit", "quota exceeded for 24h", "rpd", "tpd"]):
                raise DailyQuotaExhausted(f"Groq daily quota exhausted: {response.text}", provider=self.name)

            retry_after = None
            if "retry-after" in response.headers:
                try:
                    retry_after = float(response.headers["retry-after"])
                except ValueError:
                    pass
            raise RateLimited(f"Groq rate limit: {response.text}", retry_after=retry_after, provider=self.name)

        # Handle Model Not Found (404)
        if response.status_code == 404 or "model_not_found" in response.text.lower() or "does not exist" in response.text.lower():
            raise ModelNotFound(f"Groq model '{model}' not found: {response.text}", model=model, provider=self.name)

        # Handle 5xx
        if response.status_code >= 500:
            raise ProviderDown(f"Groq server error {response.status_code}: {response.text}", provider=self.name)

        if response.status_code != 200:
            raise ProviderDown(f"Groq unexpected status {response.status_code}: {response.text}", provider=self.name)

        resp_data = response.json()
        try:
            choice = resp_data["choices"][0]
            if choice.get("finish_reason") == "length":
                raise InvalidOutput("Groq response truncated: max_tokens length reached", provider=self.name)
            raw_text = choice["message"]["content"]
        except (KeyError, IndexError):
            raise InvalidOutput(f"Groq returned empty or unexpected structure: {resp_data}", provider=self.name)

        cleaned_text = self._strip_markdown_fences(raw_text)
        try:
            data_dict = json.loads(cleaned_text)
            validated = schema.model_validate(data_dict)
        except (json.JSONDecodeError, ValidationError) as err:
            raise InvalidOutput(f"Schema validation error: {str(err)}", raw_response=raw_text, provider=self.name)

        # Extract token usage
        usage_meta = resp_data.get("usage", {})
        usage = {
            "latency_ms": latency_ms,
            "input_tokens": usage_meta.get("prompt_tokens"),
            "output_tokens": usage_meta.get("completion_tokens"),
            "model": model,
            "provider": self.name
        }

        return validated, usage
