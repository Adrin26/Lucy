"""Knowledge base tests. No Ollama: a bag-of-words embedding stands in for the
real model, so similarity = word overlap. Qdrant runs in local mode in a temp dir."""

import math
import re
import shutil
import zlib
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from lucy.config import Settings
from lucy.knowledge.chunking import chunk_id, cite, split_documents
from lucy.knowledge.embeddings import PrefixedEmbeddings
from lucy.knowledge.hybrid import bm25_rank, reciprocal_rank_fusion, tokenize
from lucy.knowledge.index import open_knowledge
from lucy.knowledge.loaders import clean_markdown, discover, load_file
from lucy.knowledge.tool import make_knowledge_tool

EXAMPLES = Path(__file__).parent.parent / "examples" / "knowledge"


class BagOfWordsEmbeddings(Embeddings):
    DIM = 256

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.DIM
        for w in tokenize(text):
            v[zlib.crc32(w.encode()) % self.DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


# ---------- loaders ----------


def test_clean_markdown_strips_frontmatter_and_links():
    text = "---\ntags: [a]\n---\n# Title\nSee [[penang-trip]] and [[work/goals|my goals]]."
    assert clean_markdown(text) == "# Title\nSee penang-trip and my goals."


def test_discover_skips_obsidian_and_unsupported(tmp_path):
    (tmp_path / ".obsidian").mkdir()
    (tmp_path / ".obsidian" / "x.md").write_text("settings")
    (tmp_path / "a.md").write_text("a")
    (tmp_path / "b.png").write_bytes(b"img")
    assert [p.name for p in discover(tmp_path)] == ["a.md"]


def test_load_pdf_by_page():
    docs = load_file(EXAMPLES / "home" / "aircond-warranty.pdf", "home/aircond-warranty.pdf")
    assert len(docs) == 1 and docs[0].metadata["page"] == 1
    assert "10 June 2030" in docs[0].page_content


# ---------- chunking ----------


def test_markdown_chunks_keep_heading_and_context():
    doc = Document(
        "# Trip\n\n## Getting there\nTake the ETS train.\n\n## Food\nAssam laksa.",
        metadata={"source": "k/trip.md"},
    )
    chunks = split_documents([doc], chunk_size=200, chunk_overlap=0)
    getting = next(c for c in chunks if c.metadata.get("heading") == "Trip > Getting there")
    # contextual header: the chunk says which document/section it came from
    assert getting.page_content.startswith("[Trip > Getting there]")
    assert cite(getting.metadata) == "k/trip.md · Trip > Getting there"
    assert [c.metadata["chunk"] for c in chunks] == list(range(len(chunks)))


def test_long_text_is_split_with_overlap():
    doc = Document(" ".join(f"word{i}" for i in range(400)), metadata={"source": "k/long.txt"})
    chunks = split_documents([doc], chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 3
    assert all(len(c.page_content) <= 300 + len("[long]\n") for c in chunks)


def test_chunk_ids_are_stable_uuids():
    a, b = chunk_id("s", 0, "text"), chunk_id("s", 0, "text")
    assert a == b and re.fullmatch(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", a
    )
    assert chunk_id("s", 1, "text") != a


# ---------- hybrid search helpers ----------


def test_bm25_finds_exact_terms_and_ignores_single_common_word():
    texts = ["Plate number: WXY 1234", "1 cup coconut milk", "Run a 10 km race"]
    assert bm25_rank("WXY 1234", texts)[0][0] == 0
    assert bm25_rank("Who won the World Cup?", texts) == []  # only "cup" matches


def test_rrf_rewards_items_found_by_both():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]])
    assert max(fused, key=fused.get) == "a"
    assert fused["c"] > fused["b"]


def test_prefixed_embeddings_adds_prefixes():
    seen = []

    class Spy(Embeddings):
        def embed_documents(self, texts):
            seen.extend(texts)
            return [[0.0]] * len(texts)

        def embed_query(self, text):
            seen.append(text)
            return [0.0]

    emb = PrefixedEmbeddings(Spy(), query_prefix="q: ", document_prefix="d: ")
    emb.embed_documents(["x"])
    emb.embed_query("y")
    assert seen == ["d: x", "q: y"]


# ---------- index: ingest + search ----------


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, data_dir=tmp_path / "data", min_score=0.35)


@pytest.fixture
def notes(tmp_path):
    folder = tmp_path / "knowledge"
    shutil.copytree(EXAMPLES, folder)
    return folder


def test_ingest_is_incremental_and_syncs_deletes(settings, notes):
    with open_knowledge(settings, BagOfWordsEmbeddings()) as kb:
        first = kb.ingest(notes)
        assert len(first.added) == 5 and first.chunks > 5
        assert not any(".obsidian" in s for s in first.added)

        again = kb.ingest(notes)
        assert again.added == [] and again.updated == [] and len(again.unchanged) == 5

        (notes / "car.md").write_text("# My car\nSold the car in 2027.", encoding="utf-8")
        (notes / "recipes" / "nasi-lemak.md").unlink()
        changed = kb.ingest(notes)
        assert changed.updated == ["knowledge/car.md"]
        assert changed.removed == ["knowledge/recipes/nasi-lemak.md"]
        assert kb.stats()["files"] == 4


def test_search_finds_relevant_and_rejects_unrelated(settings, notes):
    with open_knowledge(settings, BagOfWordsEmbeddings()) as kb:
        kb.ingest(notes)
        hits = kb.search("compressor warranty aircond")
        assert hits[0].document.metadata["source"] == "knowledge/home/aircond-warranty.pdf"
        assert kb.search("WXY 1234")[0].keyword is not None  # found by keywords
        assert kb.search("quantum chromodynamics lecture") == []


def test_knowledge_tool_output(settings, notes):
    with open_knowledge(settings, BagOfWordsEmbeddings()) as kb:
        kb.ingest(notes)
        tool = make_knowledge_tool(kb)
        out = tool.invoke({"query": "sambal chillies shallots"})
        assert "(source: knowledge/recipes/nasi-lemak.md" in out and "cite" in out
        assert tool.invoke({"query": "quantum chromodynamics"}).startswith("No relevant notes")


def test_clear(settings, notes):
    with open_knowledge(settings, BagOfWordsEmbeddings()) as kb:
        kb.ingest(notes)
        kb.clear()
        assert kb.stats() == {"files": 0, "chunks": 0}
