"""Local web server for speech emotion recognition.

  python server.py            ->  http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from inference import AudioError, EmotionRecognizer

HERE = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
state: dict[str, EmotionRecognizer] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    print("Loading WavLM Base+ and the STFCD-RPMU-SER ensemble...", flush=True)
    state["model"] = EmotionRecognizer(HERE / "models")
    print("Model ready.", flush=True)
    yield
    state.clear()


app = FastAPI(title="Speech Emotion Recognition", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"ready": "model" in state}


@app.get("/api/info")
def info() -> dict:
    if "model" not in state:
        raise HTTPException(503, "Model is still loading.")
    return state["model"].model_card()


@app.post("/api/predict")
def predict(audio: UploadFile = File(...)) -> dict:
    """Synchronous on purpose: FastAPI runs it in a worker thread, keeping the event loop free."""
    if "model" not in state:
        raise HTTPException(503, "Model is still loading.")
    data = audio.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 25 MB.")
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    suffix = Path(audio.filename or "audio").suffix[:10] or ".bin"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(data)
        try:
            return state["model"].predict_file(path)
        except AudioError as error:
            raise HTTPException(422, str(error)) from error


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
