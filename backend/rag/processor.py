# ============================================================
# backend/rag/processor.py
# ============================================================
# Background document processor.
# Called after a file is uploaded — extracts, chunks,
# and stores in ChromaDB, then updates the DB chunk count.
# ============================================================

import logging
from rag.chunker import process_document
from rag.store   import store_document_chunks

logger = logging.getLogger(__name__)


async def process_and_store_document(
    user_id:     str,
    document_id: str,
    filename:    str,
    filepath:    str,
    db,
) -> int:
    """
    Full pipeline: file → chunks → ChromaDB.

    Returns number of chunks stored.
    """
    try:
        logger.info(f"Processing document: {filename}")
        chunks = process_document(filepath)

        n = store_document_chunks(
            user_id=user_id,
            document_id=document_id,
            filename=filename,
            chunks=chunks,
        )

        # Update chunk count in Postgres
        from database import Document
        doc = db.query(Document).filter(Document.id == document_id).first()
        if doc:
            doc.chunk_count = n
            db.commit()

        logger.info(f"Document {filename} processed: {n} chunks stored")
        return n

    except Exception as e:
        logger.error(f"Document processing failed: {e}", exc_info=True)
        return 0
