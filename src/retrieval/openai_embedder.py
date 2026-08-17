"""
openai_embedder.py
------------------
Optional OpenAI-API embedding backend with the same interface as the local
Embedder (``encode(texts, show_progress) -> L2-normalized np.ndarray``). Results
are cached on disk by SHA1(text) per model, so re-runs are effectively free. The
default SynAnchor configuration uses the local BGE-M3 embedder, not this one.
"""

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import openai

from ..utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_MODEL = "text-embedding-3-large"
BATCH_SIZE = 100


class OpenAIEmbedder:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cache_dir: str | Path = "data/cache/embeddings",
        api_key_env: str = "OPENAI_API_KEY",
    ):
        self.model_name = model_name
        self.client = openai.OpenAI(api_key=os.getenv(api_key_env))
        self.cache_dir = Path(cache_dir) / model_name.replace("/", "_")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"OpenAIEmbedder ready — model: {model_name}, cache: {self.cache_dir}")

    def _cache_path(self, text: str) -> Path:
        h = hashlib.sha1(text.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{h}.npy"

    def encode(
        self, texts: list[str], show_progress: bool = True, role: str = "query"
    ) -> np.ndarray:
        # role غير مستخدم هنا (embeddings OpenAI ما تحتاج بادئات) — موجود فقط
        # لتوافق الواجهة مع Embedder المحلي (E5).
        results: list[np.ndarray | None] = [None] * len(texts)
        to_fetch_idx, to_fetch_texts = [], []

        for i, t in enumerate(texts):
            cp = self._cache_path(t)
            if cp.exists():
                results[i] = np.load(cp)
            else:
                to_fetch_idx.append(i)
                to_fetch_texts.append(t)

        if to_fetch_texts and show_progress:
            logger.info(f"Embedding {len(to_fetch_texts)}/{len(texts)} uncached texts via OpenAI API...")

        for start in range(0, len(to_fetch_texts), BATCH_SIZE):
            batch_texts = to_fetch_texts[start:start + BATCH_SIZE]
            batch_idx   = to_fetch_idx[start:start + BATCH_SIZE]
            vectors = self._embed_batch_with_retry(batch_texts)
            for idx, vec, original_text in zip(batch_idx, vectors, batch_texts):
                results[idx] = vec
                np.save(self._cache_path(original_text), vec)

        arr = np.array(results, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def _embed_batch_with_retry(self, batch_texts: list[str], retries: int = 3) -> list[np.ndarray]:
        for attempt in range(retries):
            try:
                response = self.client.embeddings.create(model=self.model_name, input=batch_texts)
                return [np.array(d.embedding, dtype=np.float32) for d in response.data]
            except Exception as e:
                if attempt == retries - 1:
                    logger.warning(f"OpenAI embeddings call failed permanently: {e}")
                    raise
                wait_s = 2 ** attempt
                logger.warning(
                    f"OpenAI embeddings call failed (attempt {attempt + 1}/{retries}): {e} "
                    f"— retrying in {wait_s}s"
                )
                time.sleep(wait_s)
