# ============================================================
# backend/api/main.py
# ============================================================
# FastAPI entry point for Mnemo backend.
#
# Endpoints:
#   POST /users                    — create user
#   GET  /users/{user_id}          — get user profile
#   POST /conversations            — start conversation
#   GET  /conversations/{id}       — get conversation history
#   POST /chat                     — send message, get response
#   POST /documents/upload         — upload a document
#   GET  /documents/{user_id}      — list user documents
#   GET  /memory/{user_id}         — view user memories
#   DELETE /memory/{user_id}/{id}  — delete a memory
#   GET  /health                   — health check
# ============================================================

import os
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from database import create_tables
from config import get_settings
from api.routes import chat, users, documents, memory

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting Mnemo backend...")
    os.makedirs(settings.upload_path, exist_ok=True)
    create_tables()
    logger.info("Database tables ready")
    logger.info("Mnemo backend ready")
    yield
    # Shutdown
    logger.info("Mnemo backend shutting down")


app = FastAPI(
    title="Mnemo API",
    description="AI assistant with persistent memory, RAG, and hallucination detection",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(users.router,     prefix="/users",     tags=["users"])
app.include_router(chat.router,      prefix="/chat",      tags=["chat"])
app.include_router(documents.router, prefix="/documents", tags=["documents"])
app.include_router(memory.router,    prefix="/memory",    tags=["memory"])


@app.get("/health")
def health():
    return {"status": "ok", "service": "mnemo-backend"}
