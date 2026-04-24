# ============================================================
# backend/memory/store.py
# ============================================================
# Stores and retrieves memories from ChromaDB.
#
# Memory schema in ChromaDB:
#   document: the memory text
#   metadata: {user_id, created_at, category}
#   id: unique memory ID
#
# WHY ChromaDB for memory?
# We want semantic search — "find memories related to
# this question". ChromaDB embeds memories as vectors
# so we can find semantically similar ones, not just
# exact keyword matches.
# ============================================================

import chromadb
import uuid
import logging
from datetime import datetime
from config import get_settings

logger   = logging.getLogger(__name__)
settings = get_settings()


def get_collection():
    client = chromadb.HttpClient(
        host=settings.chroma_host,
        port=settings.chroma_port
    )
    return client.get_or_create_collection(
        name=settings.memory_collection,
        metadata={"hnsw:space": "cosine"}
    )


def save_memories(user_id: str, memories: list[str]) -> int:
    """
    Save new memories to ChromaDB.

    Returns number of memories saved.
    """
    if not memories:
        return 0

    collection = get_collection()
    ids        = [str(uuid.uuid4()) for _ in memories]
    metadatas  = [
        {
            "user_id":    user_id,
            "created_at": datetime.utcnow().isoformat(),
        }
        for _ in memories
    ]

    collection.add(
        ids=ids,
        documents=memories,
        metadatas=metadatas,
    )

    logger.info(f"Saved {len(memories)} memories for user {user_id}")
    return len(memories)


def get_relevant_memories(user_id: str, query: str, n: int = 5) -> list[str]:
    """
    Retrieve memories most relevant to the current query.

    Uses semantic similarity — finds memories that are
    conceptually related to the query, not just keyword matches.
    """
    collection = get_collection()

    try:
        results = collection.query(
            query_texts=[query],
            n_results=n,
            where={"user_id": user_id},
        )
        memories = results.get("documents", [[]])[0]
        logger.info(f"Retrieved {len(memories)} relevant memories")
        return memories
    except Exception as e:
        logger.warning(f"Memory retrieval failed: {e}")
        return []


def get_all_memories(user_id: str) -> list[dict]:
    """Get all memories for a user — used by the UI memory panel."""
    collection = get_collection()
    results    = collection.get(where={"user_id": user_id})
    memories   = []
    for i, doc in enumerate(results.get("documents", [])):
        memories.append({
            "id":         results["ids"][i],
            "memory":     doc,
            "created_at": results["metadatas"][i].get("created_at", ""),
        })
    return memories
