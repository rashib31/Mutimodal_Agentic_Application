import os
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Multimodal Agent")

from app.api.chat import router as chat_router  # noqa: E402

app.include_router(chat_router)

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def index():
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))
