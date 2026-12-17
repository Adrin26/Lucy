"""Embeddings: text -> a list of numbers (a vector) that captures its meaning.
Texts with similar meaning get vectors pointing in similar directions, measured
by cosine similarity (1 = same direction, 0 = unrelated).
"""

from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from lucy.config import Settings, get_settings


class PrefixedEmbeddings(Embeddings):
    """Adds task prefixes. Some embedding models (nomic-embed-text, e5, bge) are
    trained to embed questions and documents slightly differently."""

    def __init__(self, inner: Embeddings, query_prefix: str = "", document_prefix: str = ""):
        self.inner, self.query_prefix, self.document_prefix = inner, query_prefix, document_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(self.query_prefix + text)


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    settings = settings or get_settings()
    return PrefixedEmbeddings(
        OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_host),
        query_prefix=settings.embed_query_prefix,
        document_prefix=settings.embed_document_prefix,
    )
