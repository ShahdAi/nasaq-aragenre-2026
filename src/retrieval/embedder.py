"""
embedder.py
-----------
تحميل نموذج الـ embeddings وتحويل النصوص لـ vectors.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from ..utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        # عائلة E5 تتطلب بادئات "query:"/"passage:" وإلا ينهار أداؤها. باقي
        # الموديلات (BGE-M3، MiniLM...) ما تستخدم بادئات — فتبقى مطابقة تماماً.
        self._is_e5 = "e5" in model_name.lower()

    def _apply_prefix(self, texts: list[str], role: str) -> list[str]:
        if not self._is_e5:
            return texts
        prefix = "query: " if role == "query" else "passage: "
        return [prefix + t for t in texts]

    def encode(
        self, texts: list[str], show_progress: bool = True, role: str = "query"
    ) -> np.ndarray:
        """role: 'query' للنص المُصنَّف، 'passage' للـanchors/المستندات — يُستخدم
        فقط لبادئات E5؛ مُتجاهَل لباقي الموديلات."""
        return self.model.encode(
            self._apply_prefix(texts, role),
            convert_to_numpy=True,
            show_progress_bar=show_progress,
            normalize_embeddings=True,   # L2 normalization مدمجة
        )


def build_embedder(provider: str = "local", model_name: str = DEFAULT_MODEL, **kwargs):
    """Factory for the embedding backend: 'local' (sentence-transformers, e.g.
    BGE-M3) or 'openai' (API with on-disk cache). Both expose the same encode()."""
    if provider == "local":
        return Embedder(model_name)
    if provider == "openai":
        from .openai_embedder import OpenAIEmbedder
        return OpenAIEmbedder(model_name=model_name, **kwargs)
    raise ValueError(f"Unknown embedding_provider: {provider!r} (expected 'local' or 'openai')")
