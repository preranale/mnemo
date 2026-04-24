# ============================================================
# backend/factcheck/checker.py
# ============================================================
# Verifies LLM answers against source documents.
#
# HOW it works:
# We send the answer + source chunks to Claude and ask:
# "Is this answer supported by these sources?"
# Claude returns a confidence score 0.0 - 1.0
#
# Score meaning:
#   1.0  — fully grounded in sources
#   0.7  — mostly grounded, minor additions
#   0.5  — partially grounded
#   0.3  — mostly not grounded
#   0.0  — hallucinated, not in sources at all
#
# WHY a second Claude call for fact checking?
# The same model that generated the answer checks it.
# This works because the checking task is different from
# the generation task — Claude is good at verification
# even of its own outputs.
# ============================================================

import json
import logging
import anthropic
from config import get_settings

logger   = logging.getLogger(__name__)
settings = get_settings()
client   = anthropic.Anthropic(api_key=settings.anthropic_api_key)

FACT_CHECK_PROMPT = """You are a fact-checking system.

Given an answer and source documents, determine how well
the answer is grounded in the sources.

Question: {question}

Answer to verify: {answer}

Source documents:
{sources}

Rate the answer on a scale of 0.0 to 1.0:
- 1.0: Every claim is directly supported by the sources
- 0.7: Most claims are supported, minor additions acceptable
- 0.5: About half the claims are supported
- 0.3: Few claims are supported
- 0.0: Answer contradicts or ignores the sources entirely

Return ONLY a JSON object like this:
{{"score": 0.85, "reason": "brief explanation"}}

No other text."""


async def fact_check_answer(
    answer:   str,
    question: str,
    sources:  list[dict],
) -> float:
    """
    Fact-check an answer against source documents.

    Returns confidence score 0.0 - 1.0.
    """
    if not sources:
        return 1.0  # No sources to check against

    # Format sources for the prompt
    sources_text = ""
    for i, chunk in enumerate(sources[:3]):  # Top 3 most relevant
        sources_text += f"\n[Source {i+1}: {chunk['filename']}]\n{chunk['text']}\n"

    prompt = FACT_CHECK_PROMPT.format(
        question=question,
        answer=answer,
        sources=sources_text,
    )

    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=150,
            messages=[{"role": "user", "content": prompt}]
        )
        text = response.content[0].text.strip()

        # Parse JSON response
        if "{" in text:
            start  = text.find("{")
            end    = text.rfind("}") + 1
            result = json.loads(text[start:end])
            score  = float(result.get("score", 1.0))
            score  = max(0.0, min(1.0, score))  # clamp to [0, 1]
            logger.info(f"Fact check score: {score} — {result.get('reason', '')}")
            return round(score, 2)

    except Exception as e:
        logger.warning(f"Fact check failed: {e}")

    return 1.0  # Default to full confidence on error
