"""
main.py — FastAPI application entry point for Hive.
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.chat_database import close_db, init_db
from backend.config import FRONTEND_DIR, get_models_dir, logger
from backend.downloader import sync_local_files
from backend.routes import chat, discovery, downloads, gpu_setup, model, system


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle for Hive."""
    sync_local_files(get_models_dir())
    await init_db()
    logger.info("Hive database initialized.")
    yield
    from backend.model_manager import model_manager

    model_manager.unload_model()
    await close_db()
    logger.info("Hive model unloaded. Database closed.")


app = FastAPI(
    title="Hive",
    description="Discover, manage, download, and chat with local GGUF models.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_static_cache_headers(request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.endswith((".html", ".js", ".css")):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response

# Register API routers (model/chat/system/downloads before discovery's wildcard {repo_id:path})
app.include_router(system.router)
app.include_router(model.router)
app.include_router(gpu_setup.router)
app.include_router(chat.router)
app.include_router(downloads.router)
app.include_router(discovery.router)

# Mount frontend static files last so API routes are matched first
if os.path.exists(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
