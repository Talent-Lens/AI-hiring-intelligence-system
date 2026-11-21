# NLP_Engine/llm/base_provider.py
from abc import ABC, abstractmethod
from typing import Type, TypeVar, Tuple, Dict, Any, Optional
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

class LLMException(Exception):
    """Base exception for all LLM interactions."""
    pass

class RateLimited(LLMException):
    """Raised when rate limit is encountered (429 or RPM/TPM limit)."""
    def __init__(self, message: str, retry_after: Optional[float] = None, provider: str = ""):
        super().__init__(message)
        self.retry_after = retry_after
        self.provider = provider

class DailyQuotaExhausted(RateLimited):
    """Raised when the 24-hour daily request or token quota (RPD/TPD) is completely exhausted."""
    def __init__(self, message: str, provider: str = ""):
        super().__init__(message, retry_after=None, provider=provider)

class ProviderDown(LLMException):
    """Raised when provider returns 5xx or connection fails."""
    def __init__(self, message: str, provider: str = ""):
        super().__init__(message)
        self.provider = provider

class ModelNotFound(LLMException):
    """Raised when the specified model does not exist or provider returned 404."""
    def __init__(self, message: str, model: str = "", provider: str = ""):
        super().__init__(message)
        self.model = model
        self.provider = provider

class InvalidOutput(LLMException):
    """Raised when provider output cannot be validated into target Pydantic schema."""
    def __init__(self, message: str, raw_response: str = "", provider: str = ""):
        super().__init__(message)
        self.raw_response = raw_response
        self.provider = provider

class LLMUnavailable(LLMException):
    """Raised when all configured LLM providers fail or are exhausted."""
    pass

class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, name: str, config: Dict[str, Any]):
        self.name = name
        self.config = config

    @abstractmethod
    def generate_structured(
        self,
        prompt: str,
        system_prompt: str,
        schema: Type[T],
        task_name: str,
        model_override: Optional[str] = None
    ) -> Tuple[T, Dict[str, Any]]:
        """
        Executes a prompt expecting a structured response matching `schema`.
        
        Returns:
            Tuple of (validated Pydantic instance, usage metadata dict).
            Usage dict includes:
              - 'latency_ms': float
              - 'input_tokens': int (or None)
              - 'output_tokens': int (or None)
              - 'model': str
              - 'provider': str
        """
        pass
