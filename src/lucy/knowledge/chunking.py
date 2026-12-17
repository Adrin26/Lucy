"""Step 2 of ingest: split documents into chunks small enough to search well.

Why chunk? An embedding is ONE vector for the whole text. A vector of a 20-page
file is a blur of every topic in it; a vector of one paragraph is sharp.
Too small, though, and a chunk loses its context. ~800 characters with overlap
is a common starting point; measure and tune it for your own documents.
"""

import hashlib
from pathlib import PurePosixPath

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]

# Bump this when chunking changes, so `kb ingest` re-indexes every file.
CHUNKER_VERSION = 2


def chunk_id(source: str, index: int, text: str) -> str:
    """Stable id: the same chunk text in the same place always gets the same id."""
    digest = hashlib.sha256(f"{source}|{index}|{text}".encode()).hexdigest()
    # Qdrant ids must be UUIDs or integers; format the hash as a UUID.
    return f"{digest[:8]}-{digest[8:12]}-{digest[12:16]}-{digest[16:20]}-{digest[20:32]}"


def split_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Try to break at paragraphs first, then lines, then sentences, then words.
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    md_splitter = MarkdownHeaderTextSplitter(_HEADERS, strip_headers=False)

    chunks: list[Document] = []
    for doc in docs:
        is_markdown = doc.metadata["source"].lower().endswith((".md", ".markdown"))
        # Markdown: split by headings first, so a chunk never mixes two sections,
        # and remember the heading path ("Car > Service history") for citations.
        sections = md_splitter.split_text(doc.page_content) if is_markdown else [doc]
        for section in sections:
            heading = " > ".join(
                section.metadata[k] for k in ("h1", "h2", "h3") if k in section.metadata
            )
            # Contextual header: a chunk cut out of its file loses context ("Getting
            # there: take the ETS train" never says "Penang"). Put the file title and
            # heading path at the top of every chunk, so search can still find it.
            context = heading or PurePosixPath(doc.metadata["source"]).stem.replace("-", " ")
            for piece in splitter.split_text(section.page_content):
                meta = {**doc.metadata}
                if heading:
                    meta["heading"] = heading
                chunks.append(Document(f"[{context}]\n{piece}", metadata=meta))

    # Number chunks per source and give each a stable id.
    counters: dict[str, int] = {}
    for c in chunks:
        src = c.metadata["source"]
        c.metadata["chunk"] = counters.get(src, 0)
        counters[src] = c.metadata["chunk"] + 1
        c.id = chunk_id(src, c.metadata["chunk"], c.page_content)
    return chunks


def cite(metadata: dict) -> str:
    """How a chunk is cited: file, plus page (PDF) or heading (Markdown)."""
    parts = [metadata["source"]]
    if "page" in metadata:
        parts.append(f"p.{metadata['page']}")
    if "heading" in metadata:
        parts.append(metadata["heading"])
    return " · ".join(parts)
