"""The tool that gives Lucy's agent access to the knowledge base."""

from langchain_core.tools import BaseTool, tool

from lucy.knowledge.chunking import cite
from lucy.knowledge.index import Hit, KnowledgeBase
from lucy.safety import REMINDER, outside


def format_hits(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{n}] (source: {cite(h.document.metadata)})\n{outside(h.document.page_content.strip())}"
        for n, h in enumerate(hits, 1)
    )


def make_knowledge_tool(kb: KnowledgeBase) -> BaseTool:
    @tool
    def search_knowledge(query: str) -> str:
        """Search the user's own notes and documents: plans, records, receipts,
        manuals, work notes, recipes. Use it for any question about the user's own
        things or anything they may have written down. Use a short query with the
        key words, e.g. "car service history" or "Penang trip budget".
        """
        hits = kb.search(query)
        if not hits:
            return (
                f"No relevant notes found for '{query}'. Tell the user it is not in "
                "their notes. Do not guess."
            )
        # Instructions next to the data are followed better than ones far away
        # in the system prompt.
        return (
            format_hits(hits)
            + f"\n\n{REMINDER}\nAnswer only from these notes. After each fact, cite its source in "
            "brackets exactly as shown, e.g. (source: knowledge/car.md · My car > Details). "
            "If they do not answer the question, say so."
        )

    return search_knowledge
