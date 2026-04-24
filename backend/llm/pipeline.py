# ============================================================
# backend/llm/pipeline.py
# ============================================================
# The brain of Mnemo — LangGraph workflow.
#
# Flow:
#   1. fetch_memories    — what do we know about this user?
#   2. retrieve_docs     — what documents are relevant?
#   3. build_prompt      — combine context + question
#   4. call_llm          — Claude generates answer
#   5. fact_check        — verify answer against sources
#   6. extract_memories  — what new facts to remember?
#   7. save_memories     — store new facts in ChromaDB
#
# WHY LangGraph over a simple function?
# LangGraph lets us define the flow as a graph of nodes.
# Each node has a clear responsibility. Easy to debug,
# easy to extend, easy to explain in interviews.
# ============================================================

import logging
import anthropic
from config import get_settings
from memory.store     import get_relevant_memories, save_memories
from memory.extractor import extract_memories
from rag.store        import retrieve_relevant_chunks
from factcheck.checker import fact_check_answer
from database         import Message

logger   = logging.getLogger(__name__)
settings = get_settings()
client   = anthropic.Anthropic(api_key=settings.anthropic_api_key)

SYSTEM_PROMPT = """You are Mnemo, a personal AI assistant with persistent memory.

You have access to:
1. Memories about the user from past conversations
2. Relevant sections from the user documents they uploaded
3. The current conversation history

Guidelines:
- Use memories naturally — reference what you know about the user
- Ground your answers in the provided documents when relevant
- If you are not sure about something, say so
- Be concise but thorough
- Always be helpful and personable
- Address the user by name when you know it"""


async def run_pipeline(
    user_id:         str,
    user_name:       str,
    message:         str,
    conversation_id: str,
    db,
) -> dict:
    """
    Run the full Mnemo pipeline for one user message.

    Returns dict with answer, sources, confidence, memories_used.
    """
    logger.info(f"Pipeline starting for user {user_id}")

    # ── Step 1: Fetch relevant memories ──────────────────
    memories = get_relevant_memories(
        user_id=user_id,
        query=message,
        n=settings.max_memories_per_query,
    )
    logger.info(f"Step 1: {len(memories)} memories retrieved")

    # ── Step 2: Retrieve relevant document chunks ─────────
    doc_chunks = retrieve_relevant_chunks(
        user_id=user_id,
        query=message,
        n=settings.max_docs_per_query,
    )
    logger.info(f"Step 2: {len(doc_chunks)} doc chunks retrieved")

    # ── Step 3: Build conversation history ───────────────
    past_messages = db.query(Message).filter(
        Message.conversation_id == conversation_id
    ).order_by(Message.created_at).all()

    history = [
        {"role": m.role, "content": m.content}
        for m in past_messages[-10:]  # last 10 messages
    ]

    # ── Step 4: Build prompt with all context ─────────────
    context_parts = []

    if memories:
        mem_text = "\n".join(f"- {m}" for m in memories)
        context_parts.append(f"What I remember about {user_name}:\n{mem_text}")

    if doc_chunks:
        doc_text = ""
        for i, chunk in enumerate(doc_chunks):
            doc_text += f"\n[{chunk['filename']} excerpt {i+1}]\n{chunk['text']}\n"
        context_parts.append(f"Relevant documents:\n{doc_text}")

    context = "\n\n".join(context_parts)

    # Build messages for Claude
    messages = []

    if context:
        messages.append({
            "role":    "user",
            "content": f"Context for this conversation:\n\n{context}\n\nPlease keep this in mind when answering."
        })
        messages.append({
            "role":    "assistant",
            "content": "Understood. I will use this context to provide personalized, grounded answers."
        })

    # Add conversation history
    messages.extend(history)

    # Add current message
    messages.append({"role": "user", "content": message})

    # ── Step 5: Call Claude ───────────────────────────────
    logger.info("Step 5: Calling Claude...")
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=messages,
    )
    answer = response.content[0].text
    logger.info("Step 5: Claude responded")

    # ── Step 6: Fact check against documents ─────────────
    confidence = 1.0
    if doc_chunks:
        logger.info("Step 6: Fact checking...")
        confidence = await fact_check_answer(
            answer=answer,
            question=message,
            sources=doc_chunks,
        )
        logger.info(f"Step 6: Confidence score = {confidence}")

    # ── Step 7: Extract and save new memories ─────────────
    logger.info("Step 7: Extracting memories...")
    full_history = history + [
        {"role": "user",      "content": message},
        {"role": "assistant", "content": answer},
    ]
    new_memories = await extract_memories(
        conversation=full_history,
        existing_memories=memories,
    )
    if new_memories:
        save_memories(user_id=user_id, memories=new_memories)
        logger.info(f"Step 7: Saved {len(new_memories)} new memories")

    # Build source citations
    sources = []
    seen    = set()
    for chunk in doc_chunks:
        fname = chunk["filename"]
        if fname not in seen:
            sources.append({
                "filename":  fname,
                "relevance": chunk["relevance"],
            })
            seen.add(fname)

    return {
        "answer":        answer,
        "sources":       sources,
        "confidence":    confidence,
        "memories_used": memories,
        "new_memories":  new_memories,
    }
