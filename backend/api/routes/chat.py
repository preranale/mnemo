from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel
from database import get_db, Conversation, Message, User
from config import get_settings
import uuid, json, logging

router   = APIRouter()
settings = get_settings()
logger   = logging.getLogger(__name__)

class ChatRequest(BaseModel):
    user_id:         str
    conversation_id: str | None = None
    message:         str

@router.post("")
async def chat(body: ChatRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.id == body.user_id).first()
    if not user:
        raise HTTPException(404, "User not found. Create a user first.")

    if body.conversation_id:
        convo = db.query(Conversation).filter(
            Conversation.id == body.conversation_id
        ).first()
        if not convo:
            raise HTTPException(404, "Conversation not found")
    else:
        convo = Conversation(
            id=str(uuid.uuid4()),
            user_id=body.user_id,
            title=body.message[:50],
        )
        db.add(convo)
        db.commit()

    user_msg = Message(
        id=str(uuid.uuid4()),
        conversation_id=convo.id,
        role="user",
        content=body.message,
    )
    db.add(user_msg)
    db.commit()

    try:
        from llm.pipeline import run_pipeline
        result = await run_pipeline(
            user_id=body.user_id,
            user_name=user.name,
            message=body.message,
            conversation_id=convo.id,
            db=db,
        )
    except Exception as e:
        logger.error(f"Pipeline error: {e}", exc_info=True)
        result = {
            "answer":        "Sorry, I encountered an error. Please try again.",
            "sources":       [],
            "confidence":    0.0,
            "memories_used": [],
        }

    assistant_msg = Message(
        id=str(uuid.uuid4()),
        conversation_id=convo.id,
        role="assistant",
        content=result["answer"],
        confidence=result.get("confidence"),
        sources=json.dumps(result.get("sources", [])),
    )
    db.add(assistant_msg)
    db.commit()

    return {
        "conversation_id": convo.id,
        "answer":          result["answer"],
        "sources":         result.get("sources", []),
        "confidence":      result.get("confidence", 1.0),
        "memories_used":   result.get("memories_used", []),
    }

@router.get("/{conversation_id}/history")
def get_history(conversation_id: str, db: Session = Depends(get_db)):
    messages = db.query(Message).filter(
        Message.conversation_id == conversation_id
    ).order_by(Message.created_at).all()
    return [
        {
            "role":       m.role,
            "content":    m.content,
            "confidence": m.confidence,
            "sources":    json.loads(m.sources) if m.sources else [],
            "created_at": m.created_at,
        }
        for m in messages
    ]
