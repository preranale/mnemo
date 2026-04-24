from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session
from database import get_db, Document
from config import get_settings
from rag.processor import process_and_store_document
import uuid, os, shutil

router   = APIRouter()
settings = get_settings()

@router.post("/upload/{user_id}")
async def upload_document(
    user_id:          str,
    background_tasks: BackgroundTasks,
    file:             UploadFile = File(...),
    db:               Session = Depends(get_db)
):
    allowed = [".pdf", ".txt", ".md", ".docx"]
    ext     = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed:
        raise HTTPException(400, f"File type {ext} not supported. Use: {allowed}")

    os.makedirs(settings.upload_path, exist_ok=True)
    file_id  = str(uuid.uuid4())
    filename = f"{file_id}{ext}"
    filepath = os.path.join(settings.upload_path, filename)

    with open(filepath, "wb") as f:
        shutil.copyfileobj(file.file, f)

    doc = Document(
        id=file_id, user_id=user_id,
        filename=file.filename, filepath=filepath
    )
    db.add(doc)
    db.commit()

    # Process in background so upload returns immediately
    background_tasks.add_task(
        process_and_store_document,
        user_id=user_id,
        document_id=file_id,
        filename=file.filename,
        filepath=filepath,
        db=db,
    )

    return {
        "document_id": file_id,
        "filename":    file.filename,
        "status":      "uploaded — processing in background"
    }

@router.get("/{user_id}")
def list_documents(user_id: str, db: Session = Depends(get_db)):
    docs = db.query(Document).filter(Document.user_id == user_id).all()
    return [
        {
            "id":         d.id,
            "filename":   d.filename,
            "chunks":     d.chunk_count,
            "created_at": d.created_at
        }
        for d in docs
    ]
