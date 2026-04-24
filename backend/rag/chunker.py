# ============================================================
# backend/rag/chunker.py
# ============================================================
# Splits documents into chunks for embedding.
#
# WHY chunk documents?
# LLMs have context limits. A 200-page PDF cannot fit in
# one prompt. We split it into overlapping chunks, embed
# each chunk as a vector, and at query time retrieve only
# the relevant chunks — not the whole document.
#
# Chunk size: 500 tokens
# Overlap:    50 tokens
# WHY overlap? So sentences at chunk boundaries are not
# split across two chunks losing their context.
# ============================================================

import os
import logging
import pymupdf
import docx

logger = logging.getLogger(__name__)

CHUNK_SIZE    = 500   # characters per chunk
CHUNK_OVERLAP = 50    # overlap between chunks


def extract_text(filepath: str) -> str:
    """Extract raw text from PDF, DOCX, TXT, or MD file."""
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".pdf":
        doc  = pymupdf.open(filepath)
        text = ""
        for page in doc:
            text += page.get_text()
        return text

    elif ext == ".docx":
        doc  = docx.Document(filepath)
        text = "\n".join(p.text for p in doc.paragraphs)
        return text

    elif ext in (".txt", ".md"):
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    else:
        raise ValueError(f"Unsupported file type: {ext}")


def chunk_text(text: str) -> list[str]:
    """
    Split text into overlapping chunks.

    Simple character-based chunking — good enough for
    a portfolio project. Production systems use token-based
    chunking with tiktoken.
    """
    text   = text.strip()
    chunks = []
    start  = 0

    while start < len(text):
        end   = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - CHUNK_OVERLAP

    logger.info(f"Created {len(chunks)} chunks from {len(text)} chars")
    return chunks


def process_document(filepath: str) -> list[str]:
    """Extract text and chunk it. Returns list of chunks."""
    text   = extract_text(filepath)
    chunks = chunk_text(text)
    return chunks
