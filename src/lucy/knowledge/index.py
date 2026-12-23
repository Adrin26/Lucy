"""Step 3 of ingest (embed + store) and the search used by Lucy.

Vector database: Qdrant in "local mode": an embedded database in data/qdrant,
no server. The same code works against a Qdrant server (Phase 9) by changing
how the client is created.
"""

import hashlib
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from lucy.config import Settings, get_settings
from lucy.knowledge.chunking import CHUNKER_VERSION, split_documents
from lucy.knowledge.embeddings import get_embeddings
from lucy.knowledge.hybrid import bm25_rank, reciprocal_rank_fusion
from lucy.knowledge.loaders import discover, load_file

COLLECTION = "knowledge"
CORPUS_SECONDS = 15


class KnowledgeBaseBusyError(RuntimeError):
    """Local Qdrant allows one process at a time."""


@dataclass
class Hit:
    document: Document
    score: float  # fused rank score (for ordering only)
    similarity: float | None = None  # cosine similarity, if found by vector search
    keyword: float | None = None  # BM25 score, if found by keyword search


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    chunks: int = 0


def file_hash(path: Path, settings: Settings) -> str:
    """Changes when the file OR the way it is indexed changes (chunking, model)."""
    recipe = (
        f"|v{CHUNKER_VERSION}|{settings.chunk_size}|{settings.chunk_overlap}"
        f"|{settings.embed_model}|{settings.embed_document_prefix}"
    )
    return hashlib.sha256(path.read_bytes() + recipe.encode()).hexdigest()


def _source_filter(source: str) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key="metadata.source", match=models.MatchValue(value=source))]
    )


class KnowledgeBase:
    def __init__(self, client: QdrantClient, embeddings: Embeddings, settings: Settings):
        self.client, self.embeddings, self.settings = client, embeddings, settings
        # On a shared server every user has a collection of their own.
        self.shared = settings.qdrant_url is not None
        self.collection = f"{COLLECTION}_{settings.user_id}" if self.shared else COLLECTION
        self._corpus: list[Document] | None = None  # cache for BM25
        self._read_at = 0.0
        # The embedded index is not safe for two threads at once; a server is.
        self._lock = nullcontext() if self.shared else threading.RLock()

    # ---------- setup ----------

    @cached_property
    def store(self) -> QdrantVectorStore:
        """Made on first use, because it needs the embedding model. So a user without notes
        can use Lucy, and see their tasks, while the model server is down."""
        self._ensure_collection()
        return QdrantVectorStore(self.client, self.collection, self.embeddings)

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        # The vector size depends on the embedding model: ask it once.
        size = len(self.embeddings.embed_query("size probe"))
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
        )

    # ---------- ingest ----------

    def indexed_files(self) -> dict[str, str]:
        """source -> file hash, for every file in the index."""
        return {d.metadata["source"]: d.metadata.get("file_hash", "") for d in self.all_chunks()}

    def ingest(self, root: Path) -> IngestReport:
        """Add new files, re-index changed files, drop deleted files. Unchanged
        files are skipped, so re-running is cheap (incremental ingest)."""
        with self._lock:
            return self._ingest(root)

    def _ingest(self, root: Path) -> IngestReport:
        root = root.resolve()
        base = root.parent if root.is_file() else root
        prefix = f"{base.name}/"
        known = self.indexed_files()
        report = IngestReport()
        seen: set[str] = set()

        for path in discover(root):
            source = prefix + path.relative_to(base).as_posix()
            seen.add(source)
            digest = file_hash(path, self.settings)
            if known.get(source) == digest:
                report.unchanged.append(source)
                continue
            if source in known:
                self.client.delete(self.collection, points_selector=_source_filter(source))
            chunks = split_documents(
                load_file(path, source), self.settings.chunk_size, self.settings.chunk_overlap
            )
            for c in chunks:
                c.metadata["file_hash"] = digest
            if chunks:
                self.store.add_documents(chunks, ids=[c.id for c in chunks])
            (report.updated if source in known else report.added).append(source)
            report.chunks += len(chunks)

        if root.is_dir():  # a file that was deleted from the folder leaves the index too
            for source in known:
                if source.startswith(prefix) and source not in seen:
                    self.client.delete(self.collection, points_selector=_source_filter(source))
                    report.removed.append(source)

        self._corpus = None
        return report

    # ---------- read ----------

    def all_chunks(self) -> list[Document]:
        # On a server, the worker process may have added files: read again after a while.
        old = self.shared and time.monotonic() - self._read_at > CORPUS_SECONDS
        if self._corpus is None or old:
            docs, offset = [], None
            while self.client.collection_exists(self.collection):
                points, offset = self.client.scroll(
                    self.collection, limit=256, offset=offset, with_payload=True
                )
                docs += [
                    Document(
                        p.payload["page_content"], metadata=p.payload["metadata"], id=str(p.id)
                    )
                    for p in points
                ]
                if offset is None:
                    break
            self._corpus, self._read_at = docs, time.monotonic()
        return self._corpus

    def stats(self) -> dict[str, int]:
        chunks = self.all_chunks()
        return {"files": len({d.metadata["source"] for d in chunks}), "chunks": len(chunks)}

    def clear(self) -> None:
        if not self.client.collection_exists(self.collection):
            return
        # Delete every point (an empty filter matches all). Deleting and recreating
        # the collection in Qdrant local mode brought the old points back.
        self.client.delete(
            self.collection, points_selector=models.FilterSelector(filter=models.Filter())
        )
        self._corpus = None

    def search(self, query: str, k: int | None = None) -> list[Hit]:
        """Hybrid search with a relevance gate.

        1. Vector search: keep chunks with cosine similarity >= min_score.
        2. Keyword search (BM25): keep chunks that share rare words with the query.
        3. Merge both rankings with Reciprocal Rank Fusion; return the top k.
        If neither search finds anything relevant, return [] so Lucy says
        "I couldn't find that in your notes" instead of guessing.
        """
        with self._lock:
            return self._search(query, k or self.settings.retrieve_k)

    def _search(self, query: str, k: int) -> list[Hit]:
        if not self.all_chunks():
            return []

        vector = [
            (doc, score)
            for doc, score in self.store.similarity_search_with_score(query, k=max(10, 3 * k))
            if score >= self.settings.min_score
        ]
        corpus = self.all_chunks()
        keyword = [(corpus[i], s) for i, s in bm25_rank(query, [d.page_content for d in corpus])]

        # Identify chunks by source + chunk number (vector results carry no .id).
        def key(d: Document) -> str:
            return f"{d.metadata['source']}#{d.metadata.get('chunk', 0)}"

        fused = reciprocal_rank_fusion([[key(d) for d, _ in vector], [key(d) for d, _ in keyword]])
        by_key = {key(d): d for d, _ in vector + keyword}
        sim = {key(d): s for d, s in vector}
        kw = {key(d): s for d, s in keyword}
        ranked = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Hit(by_key[i], fused[i], sim.get(i), kw.get(i)) for i in ranked]


@contextmanager
def open_knowledge(
    settings: Settings | None = None, embeddings: Embeddings | None = None
) -> Iterator[KnowledgeBase]:
    settings = settings or get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    try:
        client = (
            QdrantClient(url=settings.qdrant_url, timeout=20)
            if settings.qdrant_url
            else QdrantClient(path=str(settings.qdrant_path), force_disable_check_same_thread=True)
        )
    except (RuntimeError, BlockingIOError) as e:
        raise KnowledgeBaseBusyError(
            "The knowledge base is open in another Lucy window. Close it and try again."
        ) from e
    try:
        yield KnowledgeBase(client, embeddings or get_embeddings(settings), settings)
    finally:
        client.close()
