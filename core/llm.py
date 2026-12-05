"""Local Ollama and hosted Gemini model clients."""
from __future__ import annotations

import logging
import os
import time
from typing import Optional

LOGGER = logging.getLogger(__name__)

TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


def _is_transient_api_error(exc: Exception) -> bool:
    """Return True for provider capacity/rate-limit errors worth retrying."""
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code in TRANSIENT_STATUS_CODES:
        return True
    text = str(exc).lower()
    return any(
        marker in text
        for marker in ("503", "429", "unavailable", "high demand", "rate limit", "temporarily")
    )


def _retry_delay_seconds(exc: Exception) -> float | None:
    """Extract a provider-suggested retry delay (for example RetryInfo.retryDelay)."""
    details = getattr(exc, "details", None)
    found: list[str] = []

    def walk(value) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"retryDelay", "retry_delay"} and isinstance(item, str):
                    found.append(item)
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str) and value.endswith(("s", "ms")):
            # Some SDK versions expose the serialized RetryInfo string.
            if "retryDelay" in value:
                found.append(value.split("retryDelay", 1)[1])

    walk(details)
    for raw in found:
        text = raw.strip().strip("'\" :").lower()
        try:
            if text.endswith("ms"):
                return float(text[:-2]) / 1000.0
            if text.endswith("s"):
                return float(text[:-1])
            return float(text)
        except ValueError:
            continue
    return None


class LocalLLM:
    def __init__(self, model: str = "qwen3:8b", base_url: str = "http://localhost:11434"):
        import ollama

        self.model = model
        timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "120"))
        self.client = ollama.Client(host=base_url, timeout=timeout)
    
    def generate(self, prompt: str, system: Optional[str] = None, temperature: float = 0.7) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat(
            model=self.model,
            messages=messages,
            options={"temperature": temperature}
        )
        return response["message"]["content"]
    
    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

    def embed_many(self, texts: list[str], task_type: str | None = None) -> list[list[float]]:
        """Embed a batch of texts in one Ollama request."""
        if not texts:
            return []
        response = self.client.embed(model="nomic-embed-text", input=texts)
        return response["embeddings"]


class GeminiLLM:
    """Hosted chat and embedding client backed by the Gemini Developer API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        embedding_model: str | None = None,
        embedding_dimensions: int | None = None,
    ):
        from google import genai

        api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.embedding_model = embedding_model or os.getenv(
            "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
        )
        self.embedding_dimensions = embedding_dimensions or int(
            os.getenv("GEMINI_EMBEDDING_DIMENSIONS", "768")
        )
        self.client = genai.Client(api_key=api_key)

    def _retry(self, operation, description: str):
        """Retry transient provider errors with exponential backoff."""
        try:
            attempts = max(1, int(os.getenv("GEMINI_MAX_ATTEMPTS", "5")))
        except ValueError:
            attempts = 5
        try:
            base_delay = max(0.0, float(os.getenv("GEMINI_RETRY_BASE_SECONDS", "1")))
        except ValueError:
            base_delay = 1.0
        try:
            max_delay = max(0.0, float(os.getenv("GEMINI_RETRY_MAX_SECONDS", "60")))
        except ValueError:
            max_delay = 60.0

        for attempt in range(attempts):
            try:
                return operation()
            except Exception as exc:
                if attempt == attempts - 1 or not _is_transient_api_error(exc):
                    raise
                delay = base_delay * (2 ** attempt)
                suggested = _retry_delay_seconds(exc)
                if suggested is not None:
                    delay = max(delay, suggested)
                if max_delay:
                    delay = min(delay, max_delay)
                LOGGER.warning(
                    "%s failed with %s (%s); retrying in %.1fs (%d/%d)",
                    description,
                    type(exc).__name__,
                    getattr(exc, "code", "unknown"),
                    delay,
                    attempt + 1,
                    attempts,
                )
                if delay:
                    time.sleep(delay)

    def _throttle(self) -> None:
        """Space out generation calls to stay inside provider per-minute quotas."""
        try:
            interval = float(os.getenv("GEMINI_MIN_INTERVAL_SECONDS", "0"))
        except ValueError:
            interval = 0.0
        if interval <= 0:
            return
        if not hasattr(self, "_throttle_lock"):
            import threading

            self._throttle_lock = threading.Lock()
            self._last_request_at = 0.0
        with self._throttle_lock:
            wait = interval - (time.monotonic() - self._last_request_at)
            if wait > 0:
                time.sleep(wait)
            self._last_request_at = time.monotonic()

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.7,
    ) -> str:
        from google.genai import types

        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system,
        )

        def request():
            self._throttle()
            return self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )

        response = self._retry(request, "Gemini generate")
        return response.text or ""

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text], task_type="RETRIEVAL_QUERY")[0]

    def embed_many(
        self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> list[list[float]]:
        """Embed a batch with Gemini, matching document/query task types."""
        if not texts:
            return []
        from google.genai import types

        response = self._retry(
            lambda: self.client.models.embed_content(
                model=self.embedding_model,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.embedding_dimensions,
                ),
            ),
            "Gemini embed",
        )
        return [embedding.values for embedding in response.embeddings]


def create_llm(provider: str | None = None):
    """Create the configured model client; local Ollama remains the default."""
    provider = (provider or os.getenv("LLM_PROVIDER", "ollama")).lower()
    if provider == "gemini":
        return GeminiLLM()
    if provider == "ollama":
        return LocalLLM(
            model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")
