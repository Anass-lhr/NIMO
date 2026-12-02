"""Gemini embedding client with deterministic offline fallback."""

import hashlib
import logging
import math
import re

import httpx

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 768
_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9_]+")


def local_hash_embedding(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Compute a deterministic L2-normalized dense embedding using word/char-trigram hashing."""
    vec = [0.0] * dim
    cleaned = (text or "").strip().lower()
    if not cleaned:
        vec[0] = 1.0
        return vec

    tokens = _TOKEN_RE.findall(cleaned) or [cleaned]
    features: list[str] = list(tokens)
    for tok in tokens:
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                features.append(tok[i : i + 3])

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        vec[0] = 1.0
        return vec
    return [v / norm for v in vec]


class GeminiEmbeddingClient:
    """Computes 768-d semantic embeddings via Gemini API with local deterministic fallback."""

    dimension: int = EMBEDDING_DIM

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-embedding-001",
        timeout_s: float = 15.0,
    ):
        self._api_key = api_key.strip().strip("\"'") if api_key else None
        self._model = model
        self._timeout_s = timeout_s

    def embed(self, text: str) -> list[float]:
        cleaned = (text or "").strip()
        if not cleaned:
            return local_hash_embedding("", dim=self.dimension)

        if not self._api_key:
            return local_hash_embedding(cleaned, dim=self.dimension)

        models_to_try = [self._model]
        for fallback in ("gemini-embedding-001", "text-embedding-004"):
            if fallback not in models_to_try:
                models_to_try.append(fallback)

        for current_model in models_to_try:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{current_model}:embedContent?key={self._api_key}"
            )
            payload = {
                "content": {"parts": [{"text": cleaned[:8000]}]},
                "outputDimensionality": self.dimension,
            }
            try:
                with httpx.Client(timeout=self._timeout_s) as client:
                    resp = client.post(url, json=payload)
                    if resp.status_code == 404 and current_model != models_to_try[-1]:
                        continue
                    resp.raise_for_status()
                    values = resp.json()["embedding"]["values"]
                    if len(values) == self.dimension:
                        return [float(v) for v in values]
                    if len(values) > self.dimension:
                        sliced = [float(v) for v in values[: self.dimension]]
                        norm = math.sqrt(sum(v * v for v in sliced)) or 1.0
                        return [v / norm for v in sliced]
                    padded = [float(v) for v in values] + [0.0] * (self.dimension - len(values))
                    return padded
            except Exception as exc:
                logger.warning("Gemini embedding (%s) failed, falling back: %s", current_model, exc)

        return local_hash_embedding(cleaned, dim=self.dimension)
