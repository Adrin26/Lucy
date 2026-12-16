"""Web search tool using DuckDuckGo (free, no API key)."""

from ddgs import DDGS
from langchain_core.tools import tool


def _search(query: str, max_results: int) -> list[dict]:
    # A function so tests can replace it.
    return DDGS(timeout=10).text(query, max_results=max_results)


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web for current or factual information you do not know for sure:
    news, prices, definitions of new tools, opening hours. Returns titles, links
    and snippets. Write a short keyword query, e.g. "LangChain framework".
    """
    try:
        results = _search(query, max(1, min(max_results, 8)))
    except Exception as e:  # the library raises several error types
        return f"Error: search failed: {e}"
    if not results:
        return "No results found."
    return "\n\n".join(
        f"{i}. {r.get('title', '')}\n   {r.get('href', '')}\n   {r.get('body', '')}"
        for i, r in enumerate(results, 1)
    )
