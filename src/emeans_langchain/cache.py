"""``EmbeddingCache`` now lives in emeans-core; this module keeps the ``emeans_langchain.cache`` import path."""

from emeans_core.cache import EmbeddingCache

__all__ = ["EmbeddingCache"]
