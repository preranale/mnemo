# ============================================================
# backend/memory/extractor.py
# ============================================================
# Extracts memorable facts from conversations using Claude.
#
# WHY extract memories from conversations?
# Users should never have to repeat themselves. If you mention
# you are a software engineer once, Mnemo remembers forever.
#
# HOW it works:
# After every assistant response, we send the conversation
# to Claude with a prompt asking it to extract new facts
# worth remembering. Only genuinely new facts get stored.
# ============================================================

import json
import logging
import anthropic
from config import get_settings

logger   = logging.getLogger(__name__)
settings = get_settings()
client   = anthropic.Anthropic(api_key=settings.anthropic_api_key)

EXTRACTION_PROMPT = """You are a memory extraction system.
Given a conversation, extract facts worth remembering long-term about the user.

Rules:
- Only extract facts that are personal, professional, or preferential
- Do NOT extract facts about general topics
- Do NOT extract questions the user asked
- Only extract things the USER said about themselves
- Return JSON array of strings, each a single clear fact
- Return empty array [] if nothing worth remembering
- Maximum 5 facts per extraction

Examples of good memories:
- "Works as a software engineer at ASU"
- "Prefers Python over JavaScript"
- "Building a data flywheel project"
- "Graduating May 2026"
- "Likes dark mode interfaces"

Examples of bad memories:
- "Asked about machine learning"
- "Wants to know how Redis works"
- "The weather is nice"

Conversation:
{conversation}

Return ONLY a JSON array, no other text."""


async def extract_memories(
    conversation: list[dict],
    existing_memories: list[str]
) -> list[str]:
    """
    Extract new memorable facts from a conversation.

    Args:
        conversation: list of {role, content} dicts
        existing_memories: already stored memories to avoid duplicates

    Returns:
        list of new memory strings to store
    """
    if len(conversation) < 2:
        return []

    # Format conversation for the prompt
    conv_text = ""
    for msg in conversation[-6:]:  # Last 6 messages only
        role = "User" if msg["role"] == "user" else "Assistant"
        conv_text += f"{role}: {msg['content']}\n\n"

    existing_text = "\n".join(f"- {m}" for m in existing_memories)

    prompt = EXTRACTION_PROMPT.format(conversation=conv_text)
    if existing_memories:
        prompt += f"\n\nAlready stored memories (do not duplicate):\n{existing_text}"

    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}]
        )
        text = response.content[0].text.strip()

        # Parse JSON
        if text.startswith("["):
            memories = json.loads(text)
        else:
            # Find JSON array in response
            start = text.find("[")
            end   = text.rfind("]") + 1
            if start != -1 and end > start:
                memories = json.loads(text[start:end])
            else:
                memories = []

        # Filter out duplicates
        new_memories = []
        for mem in memories:
            if isinstance(mem, str) and mem.strip():
                is_dup = any(
                    mem.lower() in existing.lower() or
                    existing.lower() in mem.lower()
                    for existing in existing_memories
                )
                if not is_dup:
                    new_memories.append(mem.strip())

        logger.info(f"Extracted {len(new_memories)} new memories")
        return new_memories

    except Exception as e:
        logger.error(f"Memory extraction failed: {e}")
        return []
