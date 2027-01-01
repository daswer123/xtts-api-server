"""FastAPI application exposing legacy SillyTavern/OpenWebUI routes and /api/v2/*."""

from __future__ import annotations

import os
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from loguru import logger
from pydantic import BaseModel, ConfigDict
import uvicorn

from xtts_api_server import __version__
from xtts_api_server.tts_funcs import (
    InvalidSettingsError,
    InvalidVoiceSampleError,
    TTSWrapper,
    normalize_voice_id,
    resolve_safe_path,
    supported_languages,
)
from xtts_api_server.v2 import create_v2_router

# Default Folders — can be changed via CLI / env / API
DEVICE = os.getenv("DEVICE", "cuda")
OUTPUT_FOLDER = os.getenv("OUTPUT", "output")
SPEAKER_FOLDER = os.getenv("SPEAKER", "speakers")
MODEL_FOLDER = os.getenv("MODEL", "models")
BASE_HOST = os.getenv("BASE_HOST", "127.0.0.1")
BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8020")
MODEL_SOURCE = os.getenv("MODEL_SOURCE", "local")
MODEL_VERSION = os.getenv("MODEL_VERSION", "v2.0.2")
LOWVRAM_MODE = os.getenv("LOWVRAM_MODE") == "true"
DEEPSPEED = os.getenv("DEEPSPEED") == "true"
USE_CACHE = os.getenv("USE_CACHE") == "true"
BACKEND = os.getenv("XTTS_BACKEND", "coqui")
DTYPE = os.getenv("XTTS_DTYPE", "auto")
SKIP_MODEL_LOAD = os.getenv("XTTS_SKIP_MODEL_LOAD", "").lower() in ("1", "true", "yes")

# Legacy streaming mode flags (local RealtimeTTS playback was removed in v1.0.0;
# HTTP streaming is always available via GET /tts_stream and POST /api/v2/tts/stream).
STREAM_MODE = os.getenv("STREAM_MODE") == "true"
STREAM_MODE_IMPROVE = os.getenv("STREAM_MODE_IMPROVE") == "true"

app = FastAPI(title="XTTS API Server", version=__version__)

XTTS = TTSWrapper(
    OUTPUT_FOLDER,
    SPEAKER_FOLDER,
    MODEL_FOLDER,
    LOWVRAM_MODE,
    MODEL_SOURCE,
    MODEL_VERSION,
    DEVICE,
    DEEPSPEED,
    USE_CACHE,
    backend=BACKEND,
    dtype=DTYPE,
)

XTTS.model_version = XTTS.check_model_version_old_format(MODEL_VERSION)
MODEL_VERSION = XTTS.model_version

if STREAM_MODE or STREAM_MODE_IMPROVE:
    logger.warning(
        "Local RealtimeTTS --streaming-mode was removed in v1.0.0. "
        "Use HTTP streaming via GET /tts_stream or POST /api/v2/tts/stream instead."
    )

if SKIP_MODEL_LOAD:
    logger.info("XTTS_SKIP_MODEL_LOAD is set; skipping model initialization.")
else:
    logger.info(f"Model: '{MODEL_VERSION}' starts to load via xtts-core")
    XTTS.load_model()

if USE_CACHE:
    logger.info("Result caching is enabled.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Legacy request models
# ---------------------------------------------------------------------------


class OutputFolderRequest(BaseModel):
    output_folder: str


class SpeakerFolderRequest(BaseModel):
    speaker_folder: str


class ModelNameRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_name: str


class TTSSettingsRequest(BaseModel):
    stream_chunk_size: int
    temperature: float
    speed: float
    length_penalty: float
    repetition_penalty: float
    top_p: float
    top_k: int
    enable_text_splitting: bool


class SynthesisRequest(BaseModel):
    text: str
    speaker_wav: str
    language: str


class SynthesisFileRequest(BaseModel):
    text: str
    speaker_wav: str
    language: str
    file_name_or_path: str


def _safe_unlink(path: str) -> None:
    try:
        if path and os.path.isfile(path):
            os.unlink(path)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Legacy routes (100% SillyTavern / OpenWebUI compatible)
# ---------------------------------------------------------------------------


@app.get("/speakers_list")
def get_speakers_list():
    return XTTS.get_speakers()


@app.get("/speakers_list_extended")
def get_speakers_extended():
    speakers = []
    for speaker in XTTS._get_speakers():
        voice_id = speaker["speaker_name"]
        try:
            can_delete = XTTS.voice_registry.flat_voice_path(voice_id).is_file()
        except ValueError:
            can_delete = False
        speakers.append(
            {
                **speaker,
                "voice_id": voice_id,
                "can_delete": can_delete,
                "source": "uploaded_sample" if can_delete else "managed_directory",
            }
        )
    return {"speakers": speakers, "count": len(speakers)}


@app.get("/speakers")
def get_speakers():
    return XTTS.get_speakers_special()


@app.get("/languages")
def get_languages():
    return {"languages": XTTS.list_languages()}


@app.get("/get_folders")
def get_folders():
    return {
        "speaker_folder": XTTS.speaker_folder,
        "output_folder": XTTS.output_folder,
        "model_folder": XTTS.model_folder,
    }


@app.get("/get_models_list")
def get_models_list():
    return XTTS.get_models_list()


@app.get("/get_tts_settings")
def get_tts_settings():
    return {**XTTS.tts_settings, "stream_chunk_size": XTTS.stream_chunk_size}


@app.get("/sample/{file_name:path}")
def get_sample(file_name: str):
    try:
        file_path = resolve_safe_path(XTTS.speaker_folder, file_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if file_path.is_file():
        return FileResponse(str(file_path), media_type="audio/wav")
    logger.error("File not found")
    raise HTTPException(status_code=404, detail="File not found")


@app.post("/set_output")
def set_output(output_req: OutputFolderRequest):
    try:
        XTTS.set_out_folder(output_req.output_folder)
        return {"message": f"Output folder set to {output_req.output_folder}"}
    except ValueError as exc:
        logger.error(exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/set_speaker_folder")
def set_speaker_folder(speaker_req: SpeakerFolderRequest):
    try:
        XTTS.set_speaker_folder(speaker_req.speaker_folder)
        return {"message": f"Speaker folder set to {speaker_req.speaker_folder}"}
    except ValueError as exc:
        logger.error(exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/upload_sample")
async def upload_sample(
    wavFile: UploadFile = File(...),
    force: bool = Form(default=False),
):
    del force
    if not wavFile.filename or not wavFile.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Only .wav files are supported")
    try:
        voice_id = normalize_voice_id(wavFile.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    content = await wavFile.read()
    try:
        existing_path = XTTS.voice_registry.flat_voice_path(voice_id)
        replaced = existing_path.exists()
        file_path = XTTS.voice_registry.save_voice_bytes(voice_id, content, overwrite=True)
    except (InvalidVoiceSampleError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    XTTS.invalidate_voice_cache(voice_id)
    return {"filename": file_path.name, "voice_id": voice_id, "replaced": replaced}


@app.delete("/voices/{voice_id}")
def delete_voice(voice_id: str):
    try:
        normalized = normalize_voice_id(voice_id)
        removed = XTTS.voice_registry.delete_voice(normalized)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if removed is None:
        raise HTTPException(status_code=404, detail=f"Uploaded voice '{normalized}' was not found")
    XTTS.invalidate_voice_cache(normalized)
    return {
        "status": "deleted",
        "voice_id": normalized,
        "removed": [removed.name],
        "cache_invalidated": True,
    }


@app.post("/switch_model")
def switch_model(modelReq: ModelNameRequest):
    try:
        XTTS.switch_model(modelReq.model_name)
        return {"message": f"Model switched to {modelReq.model_name}"}
    except InvalidSettingsError as exc:
        logger.error(exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/set_tts_settings")
def set_tts_settings_endpoint(tts_settings_req: TTSSettingsRequest):
    try:
        payload = tts_settings_req.model_dump()
        XTTS.set_tts_settings(**payload)
        return {"message": "Settings successfully applied"}
    except InvalidSettingsError as exc:
        logger.error(exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/tts_stream")
async def tts_stream(
    request: Request,
    text: str = Query(),
    speaker_wav: str = Query(),
    language: str = Query(),
):
    if STREAM_MODE or STREAM_MODE_IMPROVE:
        raise HTTPException(
            status_code=400,
            detail="HTTP /tts_stream is not available when local --streaming-mode is enabled. Start the server without --streaming-mode to use HTTP streaming.",
        )
    if XTTS.model_source != "local":
        raise HTTPException(
            status_code=400,
            detail="HTTP Streaming is only supported for local models.",
        )
    if XTTS.model is None:
        raise HTTPException(status_code=503, detail="XTTS model is not loaded.")
    if language.lower() not in supported_languages:
        raise HTTPException(
            status_code=400,
            detail="Language code sent is either unsupported or misspelled.",
        )

    try:
        chunks = XTTS.process_tts_to_file(
            text=text,
            speaker_name_or_path=speaker_wav,
            language=language.lower(),
            file_name_or_path=f"{uuid4()}.wav",
            stream=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def generator():
        yield XTTS.get_wav_header()
        async for chunk in chunks:  # type: ignore[union-attr]
            if await request.is_disconnected():
                break
            yield chunk

    return StreamingResponse(generator(), media_type="audio/x-wav")


@app.post("/tts_to_audio/")
async def tts_to_audio(request: SynthesisRequest, background_tasks: BackgroundTasks):
    try:
        if request.language.lower() not in supported_languages:
            raise HTTPException(
                status_code=400,
                detail="Language code sent is either unsupported or misspelled.",
            )

        output_file_path = XTTS.process_tts_to_file(
            text=request.text,
            speaker_name_or_path=request.speaker_wav,
            language=request.language.lower(),
            file_name_or_path=f"{uuid4()}.wav",
        )

        if not XTTS.enable_cache_results:
            background_tasks.add_task(_safe_unlink, str(output_file_path))

        return FileResponse(
            path=str(output_file_path),
            media_type="audio/wav",
            filename="output.wav",
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(exc)
        raise HTTPException(status_code=500, detail=f"Error: {exc}") from exc


@app.post("/tts_to_file")
async def tts_to_file(request: SynthesisFileRequest):
    try:
        if request.language.lower() not in supported_languages:
            raise HTTPException(
                status_code=400,
                detail="Language code sent is either unsupported or misspelled.",
            )

        output_file = XTTS.process_tts_to_file(
            text=request.text,
            speaker_name_or_path=request.speaker_wav,
            language=request.language.lower(),
            file_name_or_path=request.file_name_or_path,
        )
        return {
            "message": "The audio was successfully made and stored.",
            "output_path": output_file,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(exc)
        raise HTTPException(status_code=500, detail=f"An error occurred: {exc}") from exc


# Mount clean /api/v2/* router
app.include_router(create_v2_router(XTTS))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)
