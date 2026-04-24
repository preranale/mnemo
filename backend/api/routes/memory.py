from fastapi import APIRouter
from config import get_settings
import chromadb

router   = APIRouter()
settings = get_settings()

def get_chroma():
    return chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)

@router.get("/{user_id}")
def get_memories(user_id: str):
    client     = get_chroma()
    collection = client.get_or_create_collection(settings.memory_collection)
    results    = collection.get(where={"user_id": user_id})
    memories   = []
    for i, doc in enumerate(results.get("documents", [])):
        memories.append({
            "id":       results["ids"][i],
            "memory":   doc,
            "metadata": results["metadatas"][i],
        })
    return {"user_id": user_id, "memories": memories, "count": len(memories)}

@router.delete("/{user_id}/{memory_id}")
def delete_memory(user_id: str, memory_id: str):
    client     = get_chroma()
    collection = client.get_or_create_collection(settings.memory_collection)
    collection.delete(ids=[memory_id])
    return {"deleted": True, "memory_id": memory_id}
