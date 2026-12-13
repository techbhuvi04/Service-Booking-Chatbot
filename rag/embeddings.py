"""Embedding model: BAAI/bge-small-en-v1.5 running locally through fastembed.

Why local?  Groq has no embeddings API.
Why fastembed instead of sentence-transformers/torch?
  torch and faiss-cpu each ship their own OpenMP runtime (libomp). On macOS,
  loading both into one process aborts with "OMP: Error #15". fastembed runs
  the same model with ONNX Runtime, which doesn't use OpenMP, so it can live
  alongside faiss. It's also a much smaller install (no torch).

The class implements LangChain's `Embeddings` interface, so the rest of the
RAG code (and tests using LangChain's fake embeddings) don't care which
library produces the vectors.
"""

from functools import lru_cache

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings


class FastEmbedEmbeddings(Embeddings):
    """LangChain Embeddings backed by a local fastembed (ONNX) model."""

    def __init__(self, model_name: str):
        # Downloads the model once (~130 MB) into the fastembed cache, then works offline.
        self._model = TextEmbedding(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # bge models use a different prompt for queries vs passages;
        # fastembed's query_embed applies the right one for us.
        return next(iter(self._model.query_embed(text))).tolist()


@lru_cache(maxsize=2)
def get_embeddings(model_name: str) -> Embeddings:
    """Return a cached embedding model. Loading takes a few seconds, so do it once."""
    return FastEmbedEmbeddings(model_name)
