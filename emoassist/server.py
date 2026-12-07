"""EmoAssist: an emotion-aware voice assistant.

  python emoassist/server.py           ->  http://127.0.0.1:8100

One audio turn:
  1. Whisper speech-to-text and STFCD-RPMU-SER emotion recognition run in parallel.
  2. The transcript (plus, in Emotion-Aware mode, the detected emotion and a response style)
     and the conversation history go to the LLM.
  3. The reply is spoken by TTS: neutral prosody for Standard AI, emotion-dependent rate and
     pitch for Emotion-Aware AI (neutral when the emotion prediction is low-confidence).
In Compare mode the same clip goes through both modes, each with its own conversation thread.
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from assistant.emotion import (  # noqa: E402
    LOW_CONFIDENCE, NEUTRAL_DELIVERY, STYLES, AudioError, load_recognizer, style_for, to_wav,
)
from assistant.llm import (  # noqa: E402
    PROVIDERS, SYSTEM_BASE, SYSTEM_EMOTION, Conversation, LLMError, emotion_context, speakable,
)
from assistant.stt import Transcriber  # noqa: E402
from assistant.tts import Speaker  # noqa: E402

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MODES = ("standard", "emotion")
SAMPLES = [  # RAVDESS clips (actor 03, strong intensity): same sentence, different emotions
    ("neutral", "03-01-01-01-01-01-03.wav"), ("calm", "03-01-02-02-01-01-03.wav"),
    ("happy", "03-01-03-02-01-01-03.wav"), ("sad", "03-01-04-02-01-01-03.wav"),
    ("angry", "03-01-05-02-01-01-03.wav"), ("fearful", "03-01-06-02-01-01-03.wav"),
    ("disgust", "03-01-07-02-01-01-03.wav"), ("surprised", "03-01-08-02-01-01-03.wav"),
]

state: dict = {"ready": False, "error": None}
sessions: dict[str, dict[str, Conversation]] = {}
TTS_DIR = Path(tempfile.gettempdir()) / "emoassist_tts"


def _load_models() -> None:
    try:
        state["speaker"] = Speaker(TTS_DIR)
        state["recognizer"] = load_recognizer()
        state["transcriber"] = Transcriber()
        state["ready"] = True
    except Exception as error:  # surfaced in /api/config so the page can show it
        state["error"] = f"{type(error).__name__}: {error}"
        raise


@asynccontextmanager
async def lifespan(_: FastAPI):
    print("Loading Whisper, WavLM Base+ and the SER ensemble...", flush=True)
    await asyncio.to_thread(_load_models)
    print("EmoAssist ready.", flush=True)
    yield


app = FastAPI(title="EmoAssist", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.mount("/samples", StaticFiles(directory=HERE / "samples"), name="samples")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/config")
async def config() -> dict:
    providers = []
    for provider in PROVIDERS.values():
        providers.append({"id": provider.id, "label": provider.label,
                          "available": await asyncio.to_thread(provider.available)})
    default = next((p["id"] for p in providers if p["available"]), providers[0]["id"])
    return {
        "ready": state["ready"], "error": state["error"],
        "providers": providers, "default_provider": default,
        "server_tts": bool(state.get("speaker") and state["speaker"].available),
        "low_confidence": LOW_CONFIDENCE,
        "styles": {label: style.as_dict() for label, style in STYLES.items()},
        "samples": [{"emotion": e, "url": f"/samples/{f}"} for e, f in SAMPLES if (HERE / "samples" / f).exists()],
    }


@app.post("/api/reset")
def reset(session_id: str = Form(...)) -> dict:
    sessions.pop(session_id, None)
    return {"ok": True}


@app.get("/api/audio/{name}")
def audio(name: str) -> FileResponse:
    if not re.fullmatch(r"[0-9a-f]{32}\.wav", name) or not (TTS_DIR / name).exists():
        raise HTTPException(404, "Audio not found.")
    return FileResponse(TTS_DIR / name, media_type="audio/wav")


def _respond(mode: str, provider_id: str, conversation: Conversation, transcript: str, emotion: dict) -> dict:
    """LLM reply + speech for one mode. Runs in a worker thread."""
    if mode == "emotion":
        style, low = style_for(emotion["label"], emotion["confidence"])
        user_content = f"{emotion_context(emotion['label'], emotion['confidence'], style, low)}\n{transcript}"
        system = SYSTEM_EMOTION
    else:
        style, low = NEUTRAL_DELIVERY, False
        user_content, system = transcript, SYSTEM_BASE

    t0 = time.perf_counter()
    reply = speakable(PROVIDERS[provider_id].chat(system, conversation.request(user_content)))
    t_llm = time.perf_counter() - t0
    wav = state["speaker"].synthesize(reply, style.rate, style.pitch)
    conversation.commit(user_content, reply)
    return {
        "text": reply,
        "audio_url": f"/api/audio/{wav.name}" if wav else None,
        "delivery": {**style.as_dict(), "low_confidence": low},
        "prompt": {"system": system, "user": user_content, "history_turns": len(conversation.messages) // 2 - 1},
        "timing_seconds": {"llm": round(t_llm, 2), "tts": round(time.perf_counter() - t0 - t_llm, 2)},
    }


@app.post("/api/turn")
async def turn(
    audio: UploadFile = File(...),
    mode: str = Form("compare"),
    session_id: str = Form(...),
    provider: str = Form("ollama"),
) -> dict:
    if not state["ready"]:
        raise HTTPException(503, "Models are still loading.")
    if mode not in (*MODES, "compare"):
        raise HTTPException(400, "Mode must be standard, emotion or compare.")
    if provider not in PROVIDERS:
        raise HTTPException(400, f"Unknown LLM provider '{provider}'.")
    data = await audio.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 25 MB.")
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")

    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        upload = Path(tmp) / f"upload{Path(audio.filename or 'a').suffix[:10] or '.bin'}"
        upload.write_bytes(data)
        wav = Path(tmp) / "input.wav"

        async def timed(fn, *args):
            t0 = time.perf_counter()
            result = await asyncio.to_thread(fn, *args)
            return result, round(time.perf_counter() - t0, 2)

        try:
            await asyncio.to_thread(to_wav, upload, wav)
            (transcript, t_stt), (ser, t_ser) = await asyncio.gather(
                timed(state["transcriber"].transcribe, wav),
                timed(state["recognizer"].predict_file, wav),
            )
        except AudioError as error:
            raise HTTPException(422, str(error)) from error

    if not transcript:
        raise HTTPException(422, "No words were recognised in this clip. Try speaking a little louder.")

    _, low = style_for(ser["label"], ser["confidence"])
    emotion = {
        "label": ser["label"], "confidence": ser["confidence"], "runner_up": ser["runner_up"],
        "probabilities": ser["probabilities"], "members_agree": ser["members_agree"],
        "low_confidence": low, "duration_seconds": ser["signal"]["duration_seconds"],
    }

    threads = sessions.setdefault(session_id, {m: Conversation() for m in MODES})
    run_modes = MODES if mode == "compare" else (mode,)
    try:
        replies = await asyncio.gather(*(
            asyncio.to_thread(_respond, m, provider, threads[m], transcript, emotion) for m in run_modes
        ))
    except LLMError as error:
        raise HTTPException(502, str(error)) from error

    return {
        "transcript": transcript,
        "emotion": emotion,
        "responses": dict(zip(run_modes, replies)),
        "provider": provider,
        "timing_seconds": {"speech_to_text": t_stt, "emotion_recognition": t_ser,
                           "total": round(time.perf_counter() - started, 2)},
    }


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
