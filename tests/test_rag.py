"""Phase 3 tests: document ingestion, FAISS persistence/rebuild, retrieval + fallback.

Two kinds of tests:
- Mechanics (chunking, save/load, rebuild, corruption) use LangChain's
  DeterministicFakeEmbedding: fast and needs no model download.
- Semantic retrieval uses the real local bge-small model (no API key needed;
  the model is downloaded once and then cached).
"""

import shutil

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from backend.config import STARTER_DATA_DIR, get_settings
from rag import vector_store
from rag.document_loader import load_knowledge_base, table_row_texts
from rag.embeddings import get_embeddings
from rag.vector_store import KnowledgeBaseIndex, load_or_build_index

STARTER_KB = STARTER_DATA_DIR / "knowledge_base.md"
FAKE_MODEL_NAME = "fake-embedding"


@pytest.fixture
def fake_embeddings():
    return DeterministicFakeEmbedding(size=32)


@pytest.fixture
def kb_copy(tmp_path):
    """A temporary copy of the knowledge base that tests may edit."""
    path = tmp_path / "knowledge_base.md"
    shutil.copyfile(STARTER_KB, path)
    return path


# ---------- Document ingestion ----------

def test_one_chunk_per_section_plus_one_per_service_row():
    chunks = load_knowledge_base(STARTER_KB)
    sections = {c.metadata["section"] for c in chunks}

    assert sections == {
        "Hours", "Services & Pricing", "Loaner Cars", "Waiting Area",
        "Cancellation Policy", "Pick-up & Drop", "Payment", "Contact",
    }
    assert len(chunks) == 8 + 6  # 8 sections + 6 service rows


def test_table_rows_become_readable_text_with_section_notes():
    rows = table_row_texts(
        "| Service | Price |\n|---|---|\n| Tyre rotation | ₹1,200 |\nPrices include taxes."
    )
    assert rows == ["Service: Tyre rotation, Price: ₹1,200. Prices include taxes."]


def test_text_without_table_has_no_row_chunks():
    assert table_row_texts("Cash, UPI, and all major credit/debit cards accepted.") == []


def test_chunks_contain_the_real_kb_facts():
    all_text = " ".join(c.page_content for c in load_knowledge_base(STARTER_KB))
    for fact in ("₹1,200", "080-1234-5678", "9:00 AM – 2:00 PM", "₹300", "10 km"):
        assert fact in all_text


# ---------- FAISS build / save / load / rebuild ----------

def test_scores_are_cosine_similarity(fake_embeddings):
    chunks = load_knowledge_base(STARTER_KB)
    kb_index = KnowledgeBaseIndex.build(chunks, fake_embeddings)

    # Searching with a chunk's exact text must give cosine similarity ~1.0.
    results = kb_index.search(chunks[0].page_content, top_k=1, min_similarity=0.0)
    assert results[0].score == pytest.approx(1.0, abs=1e-5)


def test_save_and_load_round_trip(tmp_path, fake_embeddings):
    built = KnowledgeBaseIndex.build(load_knowledge_base(STARTER_KB), fake_embeddings)
    built.save(tmp_path / "index", manifest={"any": "thing"})

    loaded = KnowledgeBaseIndex.load(tmp_path / "index", fake_embeddings)

    query = "loaner car"
    assert loaded.search(query, 3, -1.0) == built.search(query, 3, -1.0)


def test_saved_index_is_reused_when_nothing_changed(kb_copy, tmp_path, fake_embeddings, monkeypatch):
    index_dir = tmp_path / "index"
    load_or_build_index(kb_copy, index_dir, fake_embeddings, FAKE_MODEL_NAME)

    def fail_build(*args, **kwargs):
        raise AssertionError("index should have been loaded, not rebuilt")

    monkeypatch.setattr(KnowledgeBaseIndex, "build", fail_build)
    load_or_build_index(kb_copy, index_dir, fake_embeddings, FAKE_MODEL_NAME)


def test_index_rebuilds_when_knowledge_base_changes(kb_copy, tmp_path, fake_embeddings):
    index_dir = tmp_path / "index"
    load_or_build_index(kb_copy, index_dir, fake_embeddings, FAKE_MODEL_NAME)

    kb_copy.write_text(kb_copy.read_text() + "\n## Parking\nFree customer parking.\n")
    rebuilt = load_or_build_index(kb_copy, index_dir, fake_embeddings, FAKE_MODEL_NAME)

    assert any(c.metadata["section"] == "Parking" for c in rebuilt.chunks)


def test_index_rebuilds_when_embedding_model_changes(kb_copy, tmp_path, fake_embeddings, monkeypatch):
    index_dir = tmp_path / "index"
    load_or_build_index(kb_copy, index_dir, fake_embeddings, FAKE_MODEL_NAME)

    build_calls = []
    original_build = KnowledgeBaseIndex.build.__func__
    monkeypatch.setattr(
        KnowledgeBaseIndex, "build",
        classmethod(lambda cls, *a: build_calls.append(1) or original_build(cls, *a)),
    )
    load_or_build_index(kb_copy, index_dir, fake_embeddings, "another-model")

    assert build_calls == [1]


def test_corrupted_index_is_rebuilt(kb_copy, tmp_path, fake_embeddings):
    index_dir = tmp_path / "index"
    load_or_build_index(kb_copy, index_dir, fake_embeddings, FAKE_MODEL_NAME)
    (index_dir / vector_store.INDEX_FILE).write_bytes(b"not a faiss index")

    recovered = load_or_build_index(kb_copy, index_dir, fake_embeddings, FAKE_MODEL_NAME)

    assert recovered.index.ntotal == len(recovered.chunks) > 0


def test_missing_index_is_built(kb_copy, tmp_path, fake_embeddings):
    index_dir = tmp_path / "does-not-exist"
    load_or_build_index(kb_copy, index_dir, fake_embeddings, FAKE_MODEL_NAME)
    assert (index_dir / vector_store.MANIFEST_FILE).exists()


def test_empty_query_returns_nothing(fake_embeddings):
    kb_index = KnowledgeBaseIndex.build(load_knowledge_base(STARTER_KB), fake_embeddings)
    assert kb_index.search("   ", top_k=3, min_similarity=-1.0) == []


# ---------- Semantic retrieval with the real local embedding model ----------

@pytest.fixture(scope="module")
def real_index():
    settings = get_settings()
    embeddings = get_embeddings(settings.embedding_model)
    return KnowledgeBaseIndex.build(load_knowledge_base(STARTER_KB), embeddings), settings


@pytest.mark.parametrize(
    "question, expected_section",
    [
        ("What time do you open on Saturday?", "Hours"),
        ("How much is a tyre rotation?", "Services & Pricing"),
        ("How long does a general service take?", "Services & Pricing"),
        ("Can I get a loaner car?", "Loaner Cars"),
        ("Do you accept UPI?", "Payment"),
        ("What's your phone number?", "Contact"),
        ("Is there wifi while I wait?", "Waiting Area"),
        ("Can you pick up my car from home?", "Pick-up & Drop"),
        ("What if I cancel my appointment?", "Cancellation Policy"),
    ],
)
def test_question_retrieves_correct_section_first(real_index, question, expected_section):
    kb_index, settings = real_index
    results = kb_index.search(question, settings.rag_top_k, settings.rag_min_similarity)
    assert results, f"nothing retrieved for {question!r}"
    assert results[0].section == expected_section


def test_price_row_chunk_contains_the_answer(real_index):
    kb_index, settings = real_index
    top = kb_index.search("How much is a tyre rotation?", 1, settings.rag_min_similarity)[0]
    assert "Tyre rotation" in top.text and "₹1,200" in top.text


@pytest.mark.parametrize(
    "question",
    ["Write me a poem", "What's the capital of France?", "Who is the CEO?"],
)
def test_unrelated_questions_fall_back_to_no_results(real_index, question):
    kb_index, settings = real_index
    assert kb_index.search(question, settings.rag_top_k, settings.rag_min_similarity) == []
