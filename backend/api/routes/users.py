from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel
from database import get_db, User
import uuid

router = APIRouter()

class UserCreate(BaseModel):
    name: str

@router.post("")
def create_user(body: UserCreate, db: Session = Depends(get_db)):
    user = User(id=str(uuid.uuid4()), name=body.name)
    db.add(user)
    db.commit()
    db.refresh(user)
    return {"id": user.id, "name": user.name, "created_at": user.created_at}

@router.get("/{user_id}")
def get_user(user_id: str, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return {"id": user.id, "name": user.name, "created_at": user.created_at}
