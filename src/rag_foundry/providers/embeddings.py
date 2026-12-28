"""Switchable embedding providers implementing langchain_core.embeddings.Embeddings."""

from __future__ import annotations

import hashlib
import math
from collections import Counter

from langchain_core.embeddings import Embeddings

from rag_foundry.config import Settings
from rag_foundry.providers.text_features import canonical_concepts, extract_raw_tokens, stem_token


class DeterministicHashEmbeddings(Embeddings):
    """Offline deterministic feature-hashing embeddings with concept and char-ngram features.

    Zero external API calls, deterministic across platforms, and L2-normalized for cosine search.
    """

    def __init__(self, dim: int = 384) -> None:
        if dim < 32:
            raise ValueError("embedding dimension must be at least 32")
        self.dim = dim

    def _accumulate(self, vector: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        raw_int = int.from_bytes(digest[:4], byteorder="little", signed=False)
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        index = raw_int % self.dim
        vector[index] += sign * weight

    def _embed_single(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        raw_tokens = extract_raw_tokens(text)
        stems = [stem_token(tok) for tok in raw_tokens if len(tok) >= 2 or tok.isdigit()]
        if not stems:
            return vector

        stem_counts = Counter(stems)
        for tok, count in stem_counts.items():
            tf_weight = (1.0 + math.log(count)) * 2.0
            self._accumulate(vector, f"tok:{tok}", tf_weight)
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    self._accumulate(vector, f"c3:{tok[i : i + 3]}", 0.6)

        for concept in canonical_concepts(text):
            self._accumulate(vector, f"cpt:{concept}", 1.8)

        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0.0:
            return [round(v / norm, 6) for v in vector]
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document texts."""
        return [self._embed_single(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        return self._embed_single(text)


def build_embeddings(settings: Settings) -> Embeddings:
    """Instantiate the configured embedding provider."""
    if settings.embedding_provider == "mock":
        return DeterministicHashEmbeddings(dim=settings.embedding_dim)

    if settings.embedding_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai")
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            openai_api_key=settings.openai_api_key,
            dimensions=settings.embedding_dim,
        )

    if settings.embedding_provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini")
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model,
            google_api_key=settings.gemini_api_key,
            output_dimensionality=settings.embedding_dim,
        )

    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")
