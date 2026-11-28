"""Local LLM client using Ollama."""
import ollama
from typing import Optional

class LocalLLM:
    def __init__(self, model: str = "qwen3:8b", base_url: str = "http://localhost:11434"):
        self.model = model
        self.client = ollama.Client(host=base_url)
    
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

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts in one Ollama request."""
        if not texts:
            return []
        response = self.client.embed(model="nomic-embed-text", input=texts)
        return response["embeddings"]
