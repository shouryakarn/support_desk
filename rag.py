"""SupportDesk AI - RAG (Retrieval-Augmented Generation) for the Knowledge Agent.

No LLM is called in this file. It contains two separate pipelines:

INDEXING (at startup; only new or changed chunks are embedded):
    knowledge_base/*.md -> load_documents -> chunk_document -> embed -> ChromaDB (on disk)

RETRIEVAL (each time the Knowledge Agent calls search_knowledge_base):
    query -> embed -> cosine similarity search in ChromaDB -> top-K chunks -> filter -> tool result

The LLM's part happens elsewhere: it writes the search query (tool call) and then writes the
grounded answer from the returned chunks (KNOWLEDGE_AGENT_PROMPT in prompts.py).

Embeddings are created locally with the free all-MiniLM-L6-v2 model, using the ONNX
version that ships with ChromaDB (no PyTorch, no API key, no cost). The model is
downloaded once (about 80 MB) to ~/.cache/chroma the first time it is used.

Run this file directly to manage the index:
    python rag.py                      Index new or changed documents (skips unchanged ones)
    python rag.py --rebuild            Delete the index and build it again from scratch
    python rag.py --search "question"  Show the chunks retrieved for a question
"""

import hashlib
import re
import sys
from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

# 1. RAG settings
PROJECT_DIR = Path(__file__).resolve().parent
KNOWLEDGE_BASE_DIR = PROJECT_DIR / "knowledge_base"  # The company documents (input)
CHROMA_DIR = PROJECT_DIR / "chroma_db"               # The persistent vector database (output)
COLLECTION_NAME = "support_desk_kb"
DOCUMENT_EXTENSIONS = {".md", ".txt"}

CHUNK_SIZE = 80        # Words per chunk (the model reads at most ~256 tokens)
CHUNK_OVERLAP = 20     # Words repeated between neighbouring chunks, so no sentence loses its context
TOP_K = 4              # Number of chunks returned per search
MIN_SIMILARITY = 0.40  # Chunks less similar than this are treated as "not relevant"


# ---------------------------------------------------------------------------
# INDEXING PIPELINE
# ---------------------------------------------------------------------------


def load_documents(directory=KNOWLEDGE_BASE_DIR):
    """2. Read every .md / .txt file in the folder. Returns a list of {"source", "text"}."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Knowledge base folder not found: {directory}")

    documents = []
    for path in sorted(directory.iterdir()):  # sorted = the same order on every run
        if path.suffix.lower() in DOCUMENT_EXTENSIONS and path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                documents.append({"source": path.name, "text": text})
    return documents


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """3. Split text into chunks of at most chunk_size words, with overlap words shared.

    Example with chunk_size=5 and overlap=2:
        "a b c d e f g h"  ->  ["a b c d e", "d e f g h"]
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size.")

    words = text.split()
    chunks = []
    step = chunk_size - overlap  # How far the window moves each time
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + chunk_size]))
        if start + chunk_size >= len(words):  # This window already reached the last word
            break
    return chunks


def split_sections(text):
    """4. Split a Markdown document into (title, [(section_heading, section_text), ...]).

    Chunks never cross a "## " heading, so each chunk is about one topic.
    """
    title = None
    sections = []
    heading, lines = None, []
    for line in text.splitlines():
        if line.startswith("# ") and title is None:
            title = line[2:].strip()
        elif line.startswith("## "):
            if heading is not None or "".join(lines).strip():
                sections.append((heading, "\n".join(lines).strip()))
            heading, lines = line[3:].strip(), []
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines).strip()))
    return title, [(heading, body) for heading, body in sections if body]


def chunk_document(document, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """5. Turn one document into chunks, each with a stable ID and metadata.

    The ID is a hash of the source file, position and text, so an unchanged chunk
    always gets the same ID. That is how build_index knows what is already indexed.
    """
    title, sections = split_sections(document["text"])
    title = title or Path(document["source"]).stem.replace("_", " ").title()

    chunks = []
    for heading, body in sections:
        heading = heading or title
        for piece in chunk_text(body, chunk_size, overlap):
            # 5a. Put the title and heading in the chunk text: it helps the search find it
            text = f"{title} - {heading}\n{piece}"
            index = len(chunks)
            digest = hashlib.sha256(f"{document['source']}|{index}|{text}".encode("utf-8")).hexdigest()[:16]
            chunks.append({
                "id": f"{document['source']}-{index}-{digest}",
                "text": text,
                "metadata": {"source": document["source"], "title": title, "section": heading, "chunk_index": index},
            })
    return chunks


def get_collection(path=CHROMA_DIR, name=COLLECTION_NAME, embedding_function=None):
    """6. Open (or create) the persistent ChromaDB collection that stores the chunks.

    - PersistentClient saves the database in the chroma_db/ folder, so it survives restarts.
    - "space": "cosine" makes ChromaDB rank results by cosine distance (1 - cosine similarity).
    - The embedding function turns text into 384-number vectors, locally.
    """
    client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
    return client.get_or_create_collection(
        name=name,
        embedding_function=embedding_function or ONNXMiniLM_L6_V2(),
        configuration={"hnsw": {"space": "cosine"}},
    )


def build_index(collection, directory=KNOWLEDGE_BASE_DIR):
    """7. Bring the collection in line with the documents, embedding ONLY what changed.

    - New or edited chunks are embedded and added.
    - Chunks whose text no longer exists (edited or deleted files) are removed.
    - Unchanged chunks are skipped, so restarting the app does not re-embed anything.
    """
    # 7a. Load and chunk every document
    chunks = [chunk for document in load_documents(directory) for chunk in chunk_document(document)]
    wanted = {chunk["id"]: chunk for chunk in chunks}

    # 7b. Compare with the IDs already stored in ChromaDB
    existing = set(collection.get(include=[])["ids"])
    stale_ids = sorted(existing - wanted.keys())
    new_chunks = [chunk for chunk_id, chunk in wanted.items() if chunk_id not in existing]

    # 7c. Delete outdated chunks, then embed and store the new ones
    if stale_ids:
        collection.delete(ids=stale_ids)
    if new_chunks:
        collection.add(
            ids=[chunk["id"] for chunk in new_chunks],
            documents=[chunk["text"] for chunk in new_chunks],
            metadatas=[chunk["metadata"] for chunk in new_chunks],
        )

    return {
        "documents": len({chunk["metadata"]["source"] for chunk in chunks}),
        "total_chunks": len(wanted),
        "added": len(new_chunks),
        "removed": len(stale_ids),
        "unchanged": len(wanted) - len(new_chunks),
    }


# ---------------------------------------------------------------------------
# RETRIEVAL PIPELINE
# ---------------------------------------------------------------------------


def retrieve(collection, query, top_k=TOP_K):
    """8. Semantic search: return the top_k chunks closest in meaning to the query.

    ChromaDB embeds the query with the same model and compares it with every chunk
    vector. Cosine distance is converted to cosine similarity (1.0 = same meaning).
    """
    count = collection.count()
    if count == 0:
        return []
    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for text, metadata, distance in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        hits.append({
            "source": f"{metadata['source']} ({metadata['section']})",
            "text": text,
            "similarity": round(1 - distance, 3),
        })
    return hits  # Already sorted: most similar first


_knowledge_base = None  # the collection used by the agent, opened once per program run


def get_knowledge_base():
    """9. Return the shared knowledge base collection, opening it on first use only."""
    global _knowledge_base
    if _knowledge_base is None:
        _knowledge_base = get_collection()
    return _knowledge_base


def sync_knowledge_base():
    """10. Index new or changed documents (called once at startup: app/main.py and main.py)."""
    return build_index(get_knowledge_base())


def search_knowledge_base(query, top_k=TOP_K):
    """11. AGENT TOOL: search the company documents and return the relevant chunks.

    Returns a plain dictionary, like every other tool:
    - {"success": True, "found": True, "results": [...]}   relevant chunks found
    - {"success": True, "found": False, "message": ...}     nothing relevant: do not guess
    - {"success": False, "error": ...}                     invalid query
    """
    # 11a. Validate the query the LLM wrote
    if not isinstance(query, str) or not query.strip():
        return {"success": False, "error": "Please provide a question to search the knowledge base."}
    query = query.strip()[:500]

    # 11b. Index on first use only if the database is empty (normally done at startup)
    collection = get_knowledge_base()
    if collection.count() == 0:
        sync_knowledge_base()

    # 11c. Retrieve the top-K chunks and keep only the relevant ones
    hits = [hit for hit in retrieve(collection, query, top_k) if hit["similarity"] >= MIN_SIMILARITY]
    if not hits:
        return {
            "success": True,
            "query": query,
            "found": False,
            "results": [],
            "message": "No relevant information was found in the company knowledge base.",
        }
    return {"success": True, "query": query, "found": True, "results": hits}


def main():
    """12. Command line: index, rebuild or test a search (see the module docstring)."""
    args = sys.argv[1:]

    # 12a. --rebuild: delete the whole collection first, then index everything again
    if "--rebuild" in args:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
        if COLLECTION_NAME in [c.name for c in client.list_collections()]:
            client.delete_collection(COLLECTION_NAME)
            print("Deleted the existing index.")

    # 12b. Index new or changed documents
    stats = sync_knowledge_base()
    print(
        f"Knowledge base ready: {stats['documents']} documents, {stats['total_chunks']} chunks "
        f"({stats['added']} added, {stats['removed']} removed, {stats['unchanged']} unchanged)."
    )

    # 12c. --search "question": print what the retriever finds
    if "--search" in args:
        position = args.index("--search")
        query = " ".join(args[position + 1:]).strip()
        if not query:
            print('Usage: python rag.py --search "your question"')
            return
        print(f"\nTop {TOP_K} chunks for: {query!r} (relevant if similarity >= {MIN_SIMILARITY})")
        for rank, hit in enumerate(retrieve(get_knowledge_base(), query), start=1):
            preview = re.sub(r"\s+", " ", hit["text"])[:160]
            print(f"\n{rank}. [{hit['similarity']:.3f}] {hit['source']}\n   {preview}...")


if __name__ == "__main__":
    main()
