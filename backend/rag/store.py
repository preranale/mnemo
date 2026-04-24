# ============================================================
# backend/rag/store.py
# ============================================================
# Stores document chunks in ChromaDB and retrieves
# relevant chunks for a given query.
# ============================================================

import chromadb
import uuid
import logging
from config import get_settings

logger   = logging.getLogger(__name__)
settings = get_settings()


def get_collection():
    client = chromadb.HttpClient(
        host=settings.chroma_host,
        port=settings.chroma_port
    )
    return client.get_or_create_collection(
        name=settings.docs_collection,
        metadata={"hnsw:space": "cosine"}
    )


def store_document_chunks(
    user_id:     str,
    document_id: str,
    filename:    str,
    chunks:      list[str]
) -> int:
    """Store all chunks of a document in ChromaDB."""
    if not chunks:
        return 0

    collection = get_collection()
    ids        = [f"{document_id}_chunk_{i}" for i in range(len(chunks))]
    metadatas  = [
        {
            "user_id":     user_id,
            "document_id": document_id,
            "filename":    filename,
            "chunk_index": i,
        }
        for i in range(len(chunks))
    ]

    collection.add(ids=ids, documents=chunks, metadatas=metadatas)
    logger.info(f"Stored {len(chunks)} chunks for document {filename}")
    return len(chunks)


def retrieve_relevant_chunks(
    user_id:  str,
    query:    str,
    n:        int = 5
) -> list[dict]:
    """
    Find document chunks most relevant to the query.

    Returns list of dicts with chunk text and source info.
    """
    collection = get_collection()

    try:
        results = collection.query(
            query_texts=[query],
            n_results=n,
            where={"user_id": user_id},
        )

        chunks = []
        docs      = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for doc, meta, dist in zip(docs, metadatas, distances):
            chunks.append({
                "text":      doc,
                "filename":  meta.get("filename", "unknown"),
                "chunk_idx": meta.get("chunk_index", 0),
                "relevance": round(1 - dist, 3),
            })

        logger.info(f"Retrieved {len(chunks)} relevant chunks for query")
        return chunks

    except Exception as e:
        logger.warning(f"RAG retrieval failed: {e}")
        return []
