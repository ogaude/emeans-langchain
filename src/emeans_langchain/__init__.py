"""e-means (k-means) document transformers and a diversity compressor for LangChain.

Importing this package never imports faiss, torch or emeans-rocm: the clustering backend
(emeans-core) loads on first use.
"""

from emeans_langchain.cache import EmbeddingCache
from emeans_langchain.clustering_filter import EMeansClusteringFilter
from emeans_langchain.dedup import DedupReport, DuplicateDrop, EMeansDedupTransformer, ReferenceVectors
from emeans_langchain.diversity import EMeansDiversityCompressor

__version__ = "0.1.3"

__all__ = [
    "DedupReport",
    "DuplicateDrop",
    "EMeansClusteringFilter",
    "EMeansDedupTransformer",
    "EMeansDiversityCompressor",
    "EmbeddingCache",
    "ReferenceVectors",
    "__version__",
]
