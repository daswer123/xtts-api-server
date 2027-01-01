from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Query, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from pydantic import BaseModel, ConfigDict
import uvicorn

import os
from pathlib import Path
from loguru import logger
from uuid import uuid4

from xtts_api_server.tts_funcs import TTSWrapper, supported_languages, InvalidSettingsError
from xtts_api_server.modeldownloader import check_stream2sentence_version, install_deepspeed_based_on_python_version
from xtts_api_server.voice_management import (
    delete_flat_voice,
    flat_voice_path,
    normalize_voice_id,
    resolve_safe_path,
    validate_wav_bytes,
)

# Default Folders , you can change them via API
DEVICE = os.getenv('DEVICE', "cuda")
OUTPUT_FOLDER = os.getenv('OUTPUT', 'output')
SPEAKER_FOLDER = os.getenv('SPEAKER', 'speakers')
MODEL_FOLDER = os.getenv('MODEL', 'models')
BASE_HOST = os.getenv('BASE_HOST', '127.0.0.1')
BASE_URL = os.getenv('BASE_URL', 'http://127.0.0.1:8020')
MODEL_SOURCE = os.getenv("MODEL_SOURCE", "local")
MODEL_VERSION = os.getenv("MODEL_VERSION", "v2.0.2")
LOWVRAM_MODE = os.getenv("LOWVRAM_MODE") == 'true'
DEEPSPEED = os.getenv("DEEPSPEED") == 'true'
USE_CACHE = os.getenv("USE_CACHE") == 'true'
SKIP_MODEL_LOAD = os.getenv("XTTS_SKIP_MODEL_LOAD", "").lower() in ("1", "true", "yes")

# STREAMING VARS
STREAM_MODE = os.getenv("STREAM_MODE") == 'true'
STREAM_MODE_IMPROVE = os.getenv("STREAM_MODE_IMPROVE") == 'true'
STREAM_PLAY_SYNC = os.getenv("STREAM_PLAY_SYNC") == 'true'

if DEEPSPEED and not SKIP_MODEL_LOAD:
    install_deepspeed_based_on_python_version()

# Create an instance of the TTSWrapper class and server
app = FastAPI()
XTTS = TTSWrapper(OUTPUT_FOLDER, SPEAKER_FOLDER, MODEL_FOLDER, LOWVRAM_MODE, MODEL_SOURCE, MODEL_VERSION, DEVICE, DEEPSPEED, USE_CACHE)

# Check for old format model version
XTTS.model_version = XTTS.check_model_version_old_format(MODEL_VERSION)
MODEL_VERSION = XTTS.model_version

# Create version string
if MODEL_SOURCE == "api" or MODEL_VERSION == "main":
    version_string = "latest"
else:
    version_string = MODEL_VERSION

engine = None
stream = None
TextToAudioStream = None

# Load model
if SKIP_MODEL_LOAD:
    logger.info("XTTS_SKIP_MODEL_LOAD is set; skipping model initialization.")
elif STREAM_MODE or STREAM_MODE_IMPROVE:
    # Lazy import RealtimeTTS so base HTTP server does not require PyAudio/portaudio
    from xtts_api_server.RealtimeTTS import TextToAudioStream as _TextToAudioStream, CoquiEngine

    TextToAudioStream = _TextToAudioStream
    check_stream2sentence_version()

    logger.warning("'Streaming Mode' has certain limitations, you can read about them here https://github.com/daswer123/xtts-api-server#about-streaming-mode")

    if STREAM_MODE_IMPROVE:
        logger.info("You launched an improved version of streaming, this version features an improved tokenizer and more context when processing sentences, which can be good for complex languages like Chinese")

    model_path = XTTS.model_folder

    engine = CoquiEngine(specific_model=MODEL_VERSION, use_deepspeed=DEEPSPEED, local_models_path=str(model_path), device=DEVICE)
    stream = TextToAudioStream(engine)
else:
    logger.info(f"Model: '{version_string}' starts to load, wait until it loads")
    XTTS.load_model()

if USE_CACHE:
    logger.info("You have enabled caching, this option enables caching of results, your results will be saved and if there is a repeat request, you will get a file instead of generation")

# Add CORS middleware 
origins = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Help funcs
def play_stream(stream,language):
  if STREAM_MODE_IMPROVE:
    # Here we define common arguments in a dictionary for DRY principle
    play_args = {
        'minimum_sentence_length': 2,
        'minimum_first_fragment_length': 2,
        'tokenizer': "stanza",
        'language': language,
        'context_size': 2
    }
    if STREAM_PLAY_SYNC:
        # Play synchronously
        stream.play(**play_args)
    else:
        # Play asynchronously
        stream.play_async(**play_args)
  else:
    # If not improve mode just call the appropriate method based on sync_play flag.
    if STREAM_PLAY_SYNC:
      stream.play()
    else:
      stream.play_async()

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


@app.get("/speakers_list")
def get_speakers_list():
    speakers = XTTS.get_speakers()
    return speakers

@app.get("/speakers_list_extended")
def get_speakers_extended():
    speakers = []
    for speaker in XTTS._get_speakers():
        voice_id = speaker['speaker_name']
        try:
            can_delete = flat_voice_path(XTTS.speaker_folder, voice_id).is_file()
        except ValueError:
            can_delete = False
        speakers.append({
            **speaker,
            "voice_id": voice_id,
            "can_delete": can_delete,
            "source": "uploaded_sample" if can_delete else "managed_directory",
        })
    return {"speakers": speakers, "count": len(speakers)}

@app.get("/speakers")
def get_speakers():
    speakers = XTTS.get_speakers_special()
    return speakers

@app.get("/languages")
def get_languages():
    languages = XTTS.list_languages()
    return {"languages": languages}

@app.get("/get_folders")
def get_folders():
    speaker_folder = XTTS.speaker_folder
    output_folder = XTTS.output_folder
    model_folder = XTTS.model_folder
    return {"speaker_folder": speaker_folder, "output_folder": output_folder,"model_folder":model_folder}

@app.get("/get_models_list")
def get_models_list():
    return XTTS.get_models_list()

@app.get("/get_tts_settings")
def get_tts_settings():
    settings = {**XTTS.tts_settings,"stream_chunk_size":XTTS.stream_chunk_size}
    return settings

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
    except ValueError as e:
        logger.error(e)
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/set_speaker_folder")
def set_speaker_folder(speaker_req: SpeakerFolderRequest):
    try:
        XTTS.set_speaker_folder(speaker_req.speaker_folder)
        return {"message": f"Speaker folder set to {speaker_req.speaker_folder}"}
    except ValueError as e:
        logger.error(e)
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/upload_sample")
async def upload_sample(
    wavFile: UploadFile = File(...),
    force: bool = Form(default=False),
):
    del force  # XTTS replaces same-name flat samples by default.
    if not wavFile.filename or not wavFile.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Only .wav files are supported")
    try:
        voice_id = normalize_voice_id(wavFile.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    content = await wavFile.read()
    try:
        validate_wav_bytes(content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    upload_dir = Path(XTTS.speaker_folder)
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = flat_voice_path(upload_dir, voice_id)

    replaced = file_path.exists()
    temp_path = upload_dir / f".upload-{uuid4().hex}.wav"
    try:
        temp_path.write_bytes(content)
        os.replace(temp_path, file_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    XTTS.latents_cache.pop(voice_id, None)
    return {"filename": file_path.name, "voice_id": voice_id, "replaced": replaced}

@app.delete("/voices/{voice_id}")
def delete_voice(voice_id: str):
    try:
        normalized = normalize_voice_id(voice_id)
        removed = delete_flat_voice(XTTS.speaker_folder, normalized)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if removed is None:
        raise HTTPException(status_code=404, detail=f"Uploaded voice '{normalized}' was not found")
    XTTS.latents_cache.pop(normalized, None)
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
    except InvalidSettingsError as e:  
        logger.error(e)
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/set_tts_settings")
def set_tts_settings_endpoint(tts_settings_req: TTSSettingsRequest):
    try:
        payload = tts_settings_req.model_dump() if hasattr(tts_settings_req, "model_dump") else tts_settings_req.dict()
        XTTS.set_tts_settings(**payload)
        return {"message": "Settings successfully applied"}
    except InvalidSettingsError as e: 
        logger.error(e)
        raise HTTPException(status_code=400, detail=str(e))

@app.get('/tts_stream')
async def tts_stream(request: Request, text: str = Query(), speaker_wav: str = Query(), language: str = Query()):
    # Validate local model source and streaming mode compatibility.
    if STREAM_MODE or STREAM_MODE_IMPROVE:
        raise HTTPException(
            status_code=400,
            detail="HTTP /tts_stream is not available when local --streaming-mode is enabled. Start the server without --streaming-mode to use HTTP streaming.",
        )
    if XTTS.model_source != "local":
        raise HTTPException(status_code=400,
                            detail="HTTP Streaming is only supported for local models.")
    if XTTS.model is None:
        raise HTTPException(status_code=503,
                            detail="XTTS model is not loaded.")
    # Validate language code against supported languages.
    if language.lower() not in supported_languages:
        raise HTTPException(status_code=400,
                            detail="Language code sent is either unsupported or misspelled.")

    try:
        chunks = XTTS.process_tts_to_file(
            text=text,
            speaker_name_or_path=speaker_wav,
            language=language.lower(),
            file_name_or_path=f"{uuid4()}.wav",
            stream=True,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    async def generator():
        # Write file header to the output stream.
        yield XTTS.get_wav_header()
        async for chunk in chunks:
            # Check if the client is still connected.
            disconnected = await request.is_disconnected()
            if disconnected:
                break
            yield chunk

    return StreamingResponse(generator(), media_type='audio/x-wav')

@app.post("/tts_to_audio/")
async def tts_to_audio(request: SynthesisRequest, background_tasks: BackgroundTasks):
    if STREAM_MODE or STREAM_MODE_IMPROVE:
        try:
            global stream
            # Validate language code against supported languages.
            if request.language.lower() not in supported_languages:
                raise HTTPException(status_code=400,
                                    detail="Language code sent is either unsupported or misspelled.")

            speaker_wav = XTTS.get_speaker_wav(request.speaker_wav)
            language = request.language[0:2]

            if stream.is_playing() and not STREAM_PLAY_SYNC:
                stream.stop()
                stream = TextToAudioStream(engine)

            engine.set_voice(speaker_wav)
            engine.language = request.language.lower()
           
            # Start streaming, works only on your local computer.
            stream.feed(request.text)
            play_stream(stream,language)

            # It's a hack, just send 1 second of silence so that there is no sillyTavern error.
            this_dir = Path(__file__).parent.resolve()
            output = this_dir / "RealtimeTTS" / "silence.wav"

            return FileResponse(
                path=output,
                media_type='audio/wav',
                filename="silence.wav",
            )
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error: {str(e)}")
    else:
        try:
            if XTTS.model_source == "local":
              logger.info(f"Processing TTS to audio with request: {request}")

            # Validate language code against supported languages.
            if request.language.lower() not in supported_languages:
                raise HTTPException(status_code=400,
                                    detail="Language code sent is either unsupported or misspelled.")

            # Generate an audio file using process_tts_to_file.
            output_file_path = XTTS.process_tts_to_file(
                text=request.text,
                speaker_name_or_path=request.speaker_wav,
                language=request.language.lower(),
                file_name_or_path=f'{str(uuid4())}.wav'
            )

            if not XTTS.enable_cache_results:
                background_tasks.add_task(_safe_unlink, output_file_path)

            # Return the file in the response
            return FileResponse(
                path=output_file_path,
                media_type='audio/wav',
                filename="output.wav",
                )

        except HTTPException:
            raise
        except Exception as e:
            logger.error(e)
            raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.post("/tts_to_file")
async def tts_to_file(request: SynthesisFileRequest):
    try:
        if XTTS.model_source == "local":
          logger.info(f"Processing TTS to file with request: {request}")

        # Validate language code against supported languages.
        if request.language.lower() not in supported_languages:
             raise HTTPException(status_code=400,
                                 detail="Language code sent is either unsupported or misspelled.")

        # Now use process_tts_to_file for saving the file.
        output_file = XTTS.process_tts_to_file(
            text=request.text,
            speaker_name_or_path=request.speaker_wav,
            language=request.language.lower(),
            file_name_or_path=request.file_name_or_path  # The user-provided path to save the file is used here.
        )
        return {"message": "The audio was successfully made and stored.", "output_path": output_file}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(e)
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app,host="0.0.0.0",port=8002)
