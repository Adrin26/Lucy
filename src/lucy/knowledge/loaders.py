"""Step 1 of ingest: read files into LangChain Documents (text + metadata)."""

import re
from collections.abc import Iterator
from pathlib import Path

from langchain_core.documents import Document

SUPPORTED = {".md", ".markdown", ".txt", ".pdf"}
# Folders that hold app settings, not notes (Obsidian, git, editors).
SKIP_DIRS = {".obsidian", ".git", ".trash", ".venv", "node_modules", "__pycache__"}

# A file from somebody else can be made to fill the memory.
MAX_PAGES = 1000
MAX_CHARS = 5_000_000

_FRONTMATTER = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.S)
_WIKILINK = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")  # [[Page]] or [[Page|label]]


def discover(root: Path) -> Iterator[Path]:
    """All supported files under a folder (or the file itself)."""
    if root.is_file():
        if root.suffix.lower() in SUPPORTED:
            yield root
        return
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            yield path


def clean_markdown(text: str) -> str:
    """Remove YAML frontmatter and turn Obsidian [[links]] into plain words."""
    text = _FRONTMATTER.sub("", text)
    return _WIKILINK.sub(lambda m: m.group(2) or m.group(1), text)


def load_file(path: Path, source: str) -> list[Document]:
    """`source` is the name shown in citations (path relative to the ingest root)."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        docs = []
        for number, page in enumerate(PdfReader(path).pages, 1):
            if number > MAX_PAGES or sum(len(d.page_content) for d in docs) > MAX_CHARS:
                break
            text = (page.extract_text() or "").strip()
            if text:  # scanned PDFs have no text layer (OCR is out of scope)
                docs.append(Document(text, metadata={"source": source, "page": number}))
        return docs

    text = path.read_text(encoding="utf-8", errors="replace")[:MAX_CHARS]
    if suffix in (".md", ".markdown"):
        text = clean_markdown(text)
    return [Document(text, metadata={"source": source})] if text.strip() else []
