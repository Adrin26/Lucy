"""Phase 4: knowledge base (RAG = Retrieval-Augmented Generation).

INGEST (once per file change)              ASK (every question)
files -> load -> chunk -> embed -> store   question -> search -> top chunks
                                                     -> model answers FROM them,
                                                        with citations
"""
