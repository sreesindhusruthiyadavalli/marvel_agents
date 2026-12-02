"""Local Ollama and hosted Gemini model clients."""
from __future__ import annotations

import os
from typing import Optional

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
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )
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

        response = self.client.models.embed_content(
            model=self.embedding_model,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.embedding_dimensions,
            ),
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
