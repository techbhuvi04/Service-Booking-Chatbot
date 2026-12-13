"""FAISS vector store for the knowledge base: build, save, load, rebuild, search.

DISTANCE METRIC (important for the threshold):
  We L2-normalise every vector and use `faiss.IndexFlatIP` (inner product).
  For unit vectors, inner product == cosine similarity, so the score FAISS
  returns is directly a cosine similarity in [-1, 1] (higher = more similar).
  That is why RAG_MIN_SIMILARITY can be a plain cosine value like 0.35.
  (With the default `IndexFlatL2`, FAISS returns *squared L2 distance* where
  lower = better; for unit vectors cosine = 1 - d/2. We avoid that conversion.)

FILES in data/faiss_index/:
  index.faiss    - the vectors
  chunks.json    - the text + metadata for each vector (same order)
  manifest.json  - KB hash + embedding model + pipeline version; any change -> rebuild
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.document_loader import file_fingerprint, load_knowledge_base

logger = logging.getLogger(__name__)

INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.json"
MANIFEST_FILE = "manifest.json"
# Bump whenever chunking or embedding code changes, so saved indexes get rebuilt.
PIPELINE_VERSION = 3


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    section: str
    score: float  # cosine similarity


def _to_unit_vectors(vectors: list[list[float]]) -> np.ndarray:
    """Convert to float32 and L2-normalise in place (FAISS requires float32)."""
    array = np.asarray(vectors, dtype="float32")
    faiss.normalize_L2(array)
    return array


class KnowledgeBaseIndex:
    """A FAISS inner-product index plus the documents it was built from."""

    def __init__(self, index: faiss.Index, chunks: list[Document], embeddings: Embeddings):
        self.index = index
        self.chunks = chunks
        self.embeddings = embeddings

    @classmethod
    def build(cls, chunks: list[Document], embeddings: Embeddings) -> "KnowledgeBaseIndex":
        vectors = _to_unit_vectors(embeddings.embed_documents([c.page_content for c in chunks]))
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(index, chunks, embeddings)

    def save(self, index_dir: Path, manifest: dict) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / INDEX_FILE))
        chunk_data = [{"text": c.page_content, "metadata": c.metadata} for c in self.chunks]
        (index_dir / CHUNKS_FILE).write_text(json.dumps(chunk_data, indent=2), encoding="utf-8")
        # Manifest is written LAST: if saving crashes midway, the manifest is
        # missing/stale and the next start will simply rebuild.
        (index_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: Path, embeddings: Embeddings) -> "KnowledgeBaseIndex":
        index = faiss.read_index(str(index_dir / INDEX_FILE))
        chunk_data = json.loads((index_dir / CHUNKS_FILE).read_text(encoding="utf-8"))
        chunks = [Document(page_content=c["text"], metadata=c["metadata"]) for c in chunk_data]
        if index.ntotal != len(chunks):
            raise ValueError("FAISS index and chunks.json are out of sync")
        return cls(index, chunks, embeddings)

    def search(self, query: str, top_k: int, min_similarity: float) -> list[RetrievedChunk]:
        """Return up to top_k chunks whose cosine similarity >= min_similarity.

        An empty list means "the knowledge base doesn't cover this" — the caller
        must then answer "I don't know" instead of letting the LLM guess.
        """
        if not query.strip():
            return []
        query_vector = _to_unit_vectors([self.embeddings.embed_query(query)])
        scores, ids = self.index.search(query_vector, min(top_k, self.index.ntotal))

        results = []
        for score, chunk_id in zip(scores[0], ids[0]):
            if chunk_id == -1 or score < min_similarity:
                continue
            chunk = self.chunks[chunk_id]
            results.append(RetrievedChunk(chunk.page_content, chunk.metadata["section"], float(score)))
        return results


def _read_manifest(index_dir: Path) -> dict | None:
    try:
        return json.loads((index_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_or_build_index(
    kb_path: Path, index_dir: Path, embeddings: Embeddings, embedding_model_name: str
) -> KnowledgeBaseIndex:
    """Load the saved index if it matches the current KB + model; otherwise rebuild.

    Rebuild triggers: index missing, files corrupted, knowledge base edited,
    embedding model changed, or chunking/embedding code changed (PIPELINE_VERSION).
    """
    expected_manifest = {
        "kb_sha256": file_fingerprint(kb_path),
        "embedding_model": embedding_model_name,
        "pipeline_version": PIPELINE_VERSION,
    }

    if _read_manifest(index_dir) == expected_manifest:
        try:
            return KnowledgeBaseIndex.load(index_dir, embeddings)
        except Exception as error:  # corrupted/partial files: any read error means rebuild
            logger.warning("Saved FAISS index is unreadable (%s); rebuilding.", error)
    else:
        logger.info("FAISS index missing or out of date; building from %s.", kb_path.name)

    kb_index = KnowledgeBaseIndex.build(load_knowledge_base(kb_path), embeddings)
    kb_index.save(index_dir, expected_manifest)
    return kb_index
