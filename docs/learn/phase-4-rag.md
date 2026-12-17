# Phase 4 notes: RAG (answers from your own documents)

**RAG = Retrieval-Augmented Generation.** Find the relevant pieces of your documents
first, put them in the prompt, and let the model answer *from them*, with citations.
The model's memory of the world is not used for your personal facts.

```
INGEST (when files change)                    ASK (every question)
files → load → chunk → embed → Qdrant         question → embed → vector search ┐
                                                        → keyword search (BM25) ┴→ fuse → top 4
                                                        → model answers from them + cites
```
Code: `src/lucy/knowledge/` (loaders → chunking → embeddings → index → hybrid → tool).

## 1. Loading
`loaders.py` reads `.md`, `.txt`, `.pdf` (one Document per PDF page, so citations can
say `p.3`). Markdown is cleaned: YAML frontmatter removed, Obsidian `[[links]]` turned
into plain words, `.obsidian/` settings skipped. Scanned PDFs have no text layer and
need OCR (Docling / Unstructured are the heavier tools for that).

## 2. Chunking
An embedding is **one vector per text**. A whole file blurs every topic into one
vector; a paragraph keeps one clear meaning. Lucy:
1. splits Markdown by headings first (a chunk never mixes two sections),
2. then splits long sections to ~800 characters with 120 overlap,
3. adds a **contextual header** to every chunk: `[Penang trip > Getting there]`.

Why #3 mattered (a real bug we hit): the chunk "## Getting there / Take the ETS train
from KL Sentral…" never says "Penang". The query "Penang trip plan" did not find it,
and Lucy told you your notes did not say how you're travelling. With the header, it
ranked #3 and the answer was complete.

## 3. Embeddings
`nomic-embed-text` (local, Ollama) turns text into 768 numbers. Similar meaning →
similar direction → high **cosine similarity**. nomic was trained with prefixes
(`search_query: ` / `search_document: `), so `PrefixedEmbeddings` adds them.
If you change the embedding model you must **re-index everything**: vectors from two
models are not comparable. `kb ingest` detects this (the file hash includes the model
and chunk settings).

## 4. Vector database
Qdrant in **local mode** (`data/qdrant`, no server). Stores each chunk's vector +
text + metadata (source, page, heading, file hash). Phase 9 can point the same code at
a Qdrant server. Note: local mode allows **one process at a time**, so close
`lucy assistant` before `lucy kb ingest` in another window.

## 5. Similarity scores never reach zero (measured)
| Query | Type | Best cosine |
|---|---|---|
| "aircond compressor warranty" | relevant | 0.818 |
| "What food do I want to try in Penang?" | relevant | 0.776 |
| "When is my next car service due?" | relevant | 0.715 |
| "what are my running goals" | relevant | 0.614 |
| "What is my passport number?" | unrelated | 0.581 |
| "What is my favourite colour?" | unrelated | 0.545 |
| "Who won the 2022 World Cup?" | unrelated | 0.520 |
| **"WXY 1234"** (exact plate number) | **relevant** | **0.519** |

Two lessons:
- Unrelated questions still score 0.5+. Without a **threshold** (`LUCY_MIN_SCORE=0.60`)
  every question gets "relevant" notes and the model starts using junk.
- Embeddings are **bad at exact strings** (plate numbers, IDs, codes). That is why…

## 6. Hybrid search: vectors + keywords
- **Vector** finds meaning: "car maintenance" → "service the Myvi".
- **BM25** finds exact words: "WXY 1234" → the car note (vector score was only 0.52).
- **Reciprocal Rank Fusion** merges the two ranked lists using only rank positions
  (`1/(60+rank)`), so the different score scales don't matter. A chunk found by
  both ranks highest.
- Keyword gate: a chunk must contain ≥60% of the query's key words. With "any word",
  "Who won the World Cup?" matched the recipe because of "1 **cup** coconut milk".

## 7. Agentic RAG vs automatic retrieval (the big design choice)
| | Agentic: model calls `search_knowledge` | Automatic: code searches every message |
|---|---|---|
| Who decides to search | the model | your code |
| Tested result | skipped searches (passport), searched only half of a two-part question (road tax "not found") | both parts answered, plate number found |
| Model calls per answer | 2–3 | 1 (faster, cheaper) |
| Cost | none when not needed | one embedding + search per message |

Lucy uses **both**: automatic retrieval in the prompt (`LUCY_AUTO_RETRIEVE=true`), and the
tool for follow-up searches. Rule of thumb again: if a step must always happen, do
it in code, not by asking the model.

## 8. Citations
Instructions placed **right next to the data** (end of tool result / after the notes)
were followed far better than the same rule in the long system prompt. The model
still varies the format (sometimes a Markdown link). Phase 8 measures this.

## Not done (yet), on purpose
- **Reranking** with a cross-encoder (e.g. `bge-reranker`) would re-score the top ~20
  chunks more accurately; it needs PyTorch (~2 GB). Worth it when the corpus grows.
- **Query rewriting** (the model rewrites the question before searching).
- Metadata filters ("only search work/"), and OCR for scanned PDFs.

## Exercises
1. `lucy kb ingest examples/knowledge`, then `lucy kb search "…"` with your own
   questions. Watch `sim` and `bm25`. Which questions are found by only one of them?
2. Set `LUCY_MIN_SCORE=0.5` and search "Who won the 2022 World Cup?". What comes back?
3. Set `LUCY_AUTO_RETRIEVE=false` and ask the two-part car question with `-v`.
   Compare tool calls and the answer.
4. Change `LUCY_CHUNK_SIZE=300`, re-ingest (watch it say "updated"), and compare.
5. Ingest a copy of a real folder of your notes (not the company vault without
   checking what is in it: everything indexed can be sent to the model).
6. Try `LUCY_EMBED_MODEL=mxbai-embed-large` (already installed). Its query prefix is
   `"Represent this sentence for searching relevant passages: "` and no document
   prefix. Re-measure the score table above; the threshold will change.

## Done-when check
- [ ] Answers cite the source file.
- [ ] Lucy says it can't find it when the answer is not in the documents.
- [ ] I can explain chunking, embeddings, cosine similarity, BM25 and RRF.
- [ ] I know why the threshold had to be measured, not guessed.
