"""Clean /api/v2/* REST & SSE contract compatible with xtts-studio-ui."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, AsyncIterator, Literal
from uuid import uuid4
import wave
import zipfile

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from xtts_api_server import __version__
from xtts_api_server.tts_funcs import InvalidSettingsError, TTSWrapper
from xtts_core.text import SUPPORTED_LANGUAGES, normalize_language
from xtts_core.voices import (
    InvalidVoiceSampleError,
    get_wav_duration_seconds,
    normalize_voice_id,
    resolve_safe_path,
)

AppMode = Literal["webui", "finetune"]
PresetName = Literal["natural", "expressive", "stable", "custom"]
BatchItemStatus = Literal["queued", "processing", "done", "error", "cancelled"]
BatchJobStatus = Literal["idle", "running", "completed", "cancelled", "error"]

_CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]")
_TRACK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_TERMINAL_BATCH_STATES = frozenset({"completed", "cancelled", "error"})


# ---------------------------------------------------------------------------
# Pydantic v2 schemas matching xtts-studio-ui/src/types/api.ts
# ---------------------------------------------------------------------------


class Capabilities(BaseModel):
    tts: bool = True
    streaming: bool = True
    batch: bool = True
    subtitles: bool = False
    rvc: bool = False
    openvoice: bool = False
    resemble: bool = False
    translate: bool = False
    finetune: bool = False


class GpuInfo(BaseModel):
    available: bool
    name: str
    vram_used_gb: float
    vram_total_gb: float
    cuda_version: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    mode: AppMode = "webui"
    active_model: str
    gpu: GpuInfo
    capabilities: Capabilities


class VoiceItem(BaseModel):
    id: str
    name: str
    kind: Literal["builtin", "custom"]
    language: str
    duration_sec: float
    sample_url: str
    tags: list[str] = Field(default_factory=list)
    created_at: str


class PostProcessConfig(BaseModel):
    denoise: bool = False
    resemble: bool = False
    rvc: bool = False
    rvc_model: str | None = None
    rvc_pitch: float | None = None


class SynthesisParams(BaseModel):
    text: str
    voice_id: str
    language: str = "auto"
    speed: float = 1.0
    temperature: float = 0.75
    top_k: int = 50
    top_p: float = 0.85
    repetition_penalty: float = 5.0
    length_penalty: float = 1.0
    enable_text_splitting: bool = True
    postprocess: PostProcessConfig = Field(default_factory=PostProcessConfig)
    preset: PresetName = "natural"


class AudioTrack(BaseModel):
    id: str
    title: str
    text: str
    voice_id: str
    voice_name: str
    language: str
    duration_sec: float
    audio_url: str
    created_at: str
    elapsed_ms: int
    preset: PresetName = "natural"
    postprocess: PostProcessConfig = Field(default_factory=PostProcessConfig)
    peaks: list[float] = Field(default_factory=list)


class ModelItem(BaseModel):
    id: str
    name: str
    version: str
    kind: Literal["base", "finetuned"]
    size_gb: float
    languages: list[str]
    active: bool
    created_at: str
    description: str


class ModelLoadRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_id: str | None = None
    model_name: str | None = None


class BatchFileItem(BaseModel):
    id: str
    filename: str
    format: Literal["txt", "srt", "ass"] = "txt"
    segments: int = 1
    progress: int = 0
    status: BatchItemStatus = "queued"
    output_url: str | None = None
    error: str | None = None
    duration_sec: float | None = None
    text: str | None = None


class BatchStartRequest(BaseModel):
    items: list[BatchFileItem]
    voice_id: str
    language: str = "auto"
    sync_subtitles: bool = False


class BatchJob(BaseModel):
    job_id: str
    status: BatchJobStatus
    sync_subtitles: bool
    voice_id: str
    language: str
    items: list[BatchFileItem]
    zip_url: str | None = None


# ---------------------------------------------------------------------------
# Helpers: language resolution, waveform peaks, directory size, stores
# ---------------------------------------------------------------------------


def _resolve_language(language: str, text: str) -> str:
    raw = str(language or "auto").strip().lower()
    if raw == "auto" or not raw:
        return "ru" if _CYRILLIC_RE.search(text or "") else "en"
    return normalize_language(raw)


def _compute_wav_peaks(wav_path: Path, num_bars: int = 48) -> list[float]:
    """Extract normalized amplitude peaks in [0.05, 1.0] for waveform rendering."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            sampwidth = wf.getsampwidth()
        if not frames or sampwidth != 2:
            return [0.25] * num_bars
        import numpy as np

        samples = np.abs(np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0)
        if samples.size == 0:
            return [0.25] * num_bars
        chunks = np.array_split(samples, num_bars)
        peaks = [round(max(0.05, min(1.0, float(c.max()) if c.size else 0.05)), 3) for c in chunks]
        return peaks
    except Exception:
        return [0.25] * num_bars


def _dir_size_gb(path: Path) -> float:
    total = 0
    if path.is_dir():
        for root, _, files in os.walk(path):
            for fname in files:
                try:
                    total += (Path(root) / fname).stat().st_size
                except OSError:
                    pass
    return round(total / (1024**3), 2)


def _iso_mtime(path: Path) -> str:
    try:
        ts = path.stat().st_mtime
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    except OSError:
        return datetime.now(timezone.utc).isoformat()


class HistoryStore:
    """Thread-safe persistent history of v2 synthesized tracks."""

    def __init__(self, xtts: TTSWrapper) -> None:
        self._xtts = xtts
        self._lock = threading.RLock()

    @property
    def history_dir(self) -> Path:
        path = Path(self._xtts.output_folder) / "v2_history"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def index_path(self) -> Path:
        return self.history_dir / "history.json"

    def _load(self) -> list[dict[str, Any]]:
        if not self.index_path.is_file():
            return []
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _save(self, entries: list[dict[str, Any]]) -> None:
        part = self.index_path.with_suffix(".json.part")
        part.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(part, self.index_path)

    def list_tracks(self) -> list[AudioTrack]:
        with self._lock:
            return [AudioTrack.model_validate(item) for item in self._load()]

    def add_track(self, track: AudioTrack) -> AudioTrack:
        with self._lock:
            entries = self._load()
            entries.insert(0, track.model_dump())
            self._save(entries)
            return track

    def audio_path(self, track_id: str) -> Path:
        if not _TRACK_ID_RE.fullmatch(track_id):
            raise ValueError("Invalid track ID.")
        return resolve_safe_path(self.history_dir, f"{track_id}.wav")

    def delete_track(self, track_id: str) -> bool:
        if not _TRACK_ID_RE.fullmatch(track_id):
            raise ValueError("Invalid track ID.")
        with self._lock:
            entries = self._load()
            remaining = [item for item in entries if item.get("id") != track_id]
            wav_path = self.audio_path(track_id)
            existed = len(remaining) != len(entries) or wav_path.is_file()
            if wav_path.is_file():
                wav_path.unlink(missing_ok=True)
            if len(remaining) != len(entries):
                self._save(remaining)
            return existed


class BatchManager:
    """In-memory background-thread batch synthesis job runner with SSE event fan-out."""

    def __init__(self, xtts: TTSWrapper) -> None:
        self._xtts = xtts
        self._lock = threading.RLock()
        self._jobs: dict[str, BatchJob] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[BatchJob]]]] = {}

    @property
    def batch_root(self) -> Path:
        path = Path(self._xtts.output_folder) / "v2_batch"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _notify(self, job: BatchJob) -> None:
        snapshot = job.model_copy(deep=True)
        with self._lock:
            self._jobs[job.job_id] = snapshot
            subs = list(self._subscribers.get(job.job_id, ()))
        for loop, queue in subs:
            if loop.is_closed():
                continue

            def _enqueue(q: asyncio.Queue[BatchJob] = queue, snap: BatchJob = snapshot) -> None:
                try:
                    q.put_nowait(snap)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(_enqueue)
            except RuntimeError:
                pass

    def get_job(self, job_id: str) -> BatchJob | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job is not None else None

    def item_output_path(self, job_id: str, item_id: str) -> Path:
        if not _TRACK_ID_RE.fullmatch(job_id) or not _TRACK_ID_RE.fullmatch(item_id):
            raise ValueError("Invalid batch identifier.")
        return resolve_safe_path(self.batch_root / job_id, f"{item_id}.wav")

    def zip_path(self, job_id: str) -> Path:
        if not _TRACK_ID_RE.fullmatch(job_id):
            raise ValueError("Invalid batch job ID.")
        return resolve_safe_path(self.batch_root / job_id, f"{job_id}.zip")

    async def start_job(self, req: BatchStartRequest) -> BatchJob:
        job_id = f"batch-{uuid4().hex[:10]}"
        initial_items = [
            item.model_copy(
                update={
                    "status": "queued",
                    "progress": 0,
                    "error": None,
                    "output_url": None,
                }
            )
            for item in req.items
        ]
        job = BatchJob(
            job_id=job_id,
            status="running",
            sync_subtitles=req.sync_subtitles,
            voice_id=req.voice_id,
            language=req.language,
            items=initial_items,
            zip_url=None,
        )
        with self._lock:
            self._jobs[job_id] = job.model_copy(deep=True)
            self._subscribers.setdefault(job_id, [])

        worker = threading.Thread(
            target=self._run_job_sync,
            args=(job,),
            daemon=True,
            name=f"xtts-batch-{job_id}",
        )
        worker.start()
        return job

    def _run_job_sync(self, job: BatchJob) -> None:
        job_dir = self.batch_root / job.job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        generated_files: list[tuple[str, Path]] = []

        self._notify(job)
        any_error = False

        for item in job.items:
            item.status = "processing"
            item.progress = 15
            self._notify(job)

            text = (item.text or "").strip() or f"Batch synthesis for {item.filename}"
            try:
                lang = _resolve_language(job.language, text)
                cfg = self._xtts.build_synthesis_config(lang)
                safe_item_id = re.sub(r"[^A-Za-z0-9_-]", "_", item.id) or uuid4().hex[:8]
                item.id = safe_item_id
                out_path = job_dir / f"{safe_item_id}.wav"

                result = self._xtts.synthesize_wav(text, job.voice_id, cfg, out_path)
                duration = (
                    round(result.duration_seconds, 2)
                    if result is not None and result.duration_seconds > 0
                    else round(get_wav_duration_seconds(out_path), 2)
                )
                item.progress = 100
                item.status = "done"
                item.duration_sec = duration
                item.output_url = f"/api/v2/batch/{job.job_id}/files/{safe_item_id}"
                generated_files.append((f"{Path(item.filename).stem}.wav", out_path))
            except Exception as exc:
                any_error = True
                item.status = "error"
                item.error = str(exc)
            self._notify(job)

        if generated_files:
            archive_path = job_dir / f"{job.job_id}.zip"
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for arcname, file_path in generated_files:
                    if file_path.is_file():
                        zf.write(file_path, arcname=arcname)
            job.zip_url = f"/api/v2/batch/{job.job_id}/zip"

        job.status = "error" if (any_error and not generated_files) else "completed"
        self._notify(job)

    async def subscribe(self, job_id: str, request: Request) -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[BatchJob] = asyncio.Queue(maxsize=64)
        sub = (loop, queue)
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail=f"Batch job '{job_id}' not found")
            job = job.model_copy(deep=True)
            self._subscribers.setdefault(job_id, []).append(sub)

        try:
            yield f"data: {job.model_dump_json()}\n\n"
            if job.status in _TERMINAL_BATCH_STATES:
                return

            while True:
                if await request.is_disconnected():
                    break
                try:
                    update = await asyncio.wait_for(queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    current = self.get_job(job_id)
                    if current is None or current.status in _TERMINAL_BATCH_STATES:
                        if current is not None:
                            yield f"data: {current.model_dump_json()}\n\n"
                        break
                    yield ": keep-alive\n\n"
                    continue

                yield f"data: {update.model_dump_json()}\n\n"
                if update.status in _TERMINAL_BATCH_STATES:
                    break
        finally:
            with self._lock:
                subs = self._subscribers.get(job_id, [])
                if sub in subs:
                    subs.remove(sub)


# ---------------------------------------------------------------------------
# Router factory
# ---------------------------------------------------------------------------


def create_v2_router(xtts: TTSWrapper) -> APIRouter:
    router = APIRouter(prefix="/api/v2", tags=["v2"])
    history_store = HistoryStore(xtts)
    batch_manager = BatchManager(xtts)
    voice_meta_lock = threading.RLock()
    voice_languages: dict[str, str] = {}

    def _build_voice_item(speaker: dict[str, Any]) -> VoiceItem:
        voice_id = speaker["speaker_name"]
        wav_ref = speaker["speaker_wav"]
        first_wav = Path(wav_ref[0] if isinstance(wav_ref, list) else wav_ref)
        is_flat = not isinstance(wav_ref, list)

        try:
            duration = round(get_wav_duration_seconds(first_wav), 2)
        except Exception:
            duration = 0.0

        with voice_meta_lock:
            lang = voice_languages.get(voice_id, "auto")

        return VoiceItem(
            id=voice_id,
            name=voice_id,
            kind="custom" if is_flat else "builtin",
            language=lang,
            duration_sec=duration,
            sample_url=f"/api/v2/voices/{voice_id}/preview",
            tags=["uploaded", "custom"] if is_flat else ["multi-sample"],
            created_at=_iso_mtime(first_wav),
        )

    def _build_model_items() -> list[ModelItem]:
        items: list[ModelItem] = []
        default_langs = list(SUPPORTED_LANGUAGES.keys())
        for info in xtts.model_store.list_models():
            manifest = info.manifest
            langs = (
                [manifest.language]
                if manifest is not None and manifest.language
                else default_langs
            )
            created_at = (
                manifest.created_at
                if manifest is not None
                else _iso_mtime(info.path)
            )
            description = (
                f"Official Coqui XTTS v2 ({info.name}) checkpoint."
                if info.is_official
                else f"Local fine-tuned XTTS model ({info.name})."
            )
            items.append(
                ModelItem(
                    id=info.name,
                    name=info.name,
                    version=manifest.base_version if manifest is not None else info.name,
                    kind="base" if info.is_official else "finetuned",
                    size_gb=_dir_size_gb(info.path),
                    languages=langs,
                    active=(info.name == xtts.model_version),
                    created_at=created_at,
                    description=description,
                )
            )
        return items

    # --- Health ---
    @router.get("/health", response_model=HealthResponse)
    def v2_health() -> HealthResponse:
        gpu_data = xtts.get_gpu_info()
        is_ready = xtts.model is not None or xtts.engine.is_loaded
        return HealthResponse(
            status="ok" if is_ready else "degraded",
            version=__version__,
            mode="webui",
            active_model=xtts.model_version,
            gpu=GpuInfo(**gpu_data),
            capabilities=Capabilities(),
        )

    # --- Models ---
    @router.get("/models", response_model=list[ModelItem])
    def v2_list_models() -> list[ModelItem]:
        return _build_model_items()

    def _load_or_activate_model(model_id: str) -> dict[str, Any]:
        try:
            xtts.switch_model(model_id)
        except InvalidSettingsError as exc:
            if "already loaded" in str(exc).lower():
                return {"status": "ok", "active_model": xtts.model_version}
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"status": "ok", "active_model": xtts.model_version}

    @router.post("/models/load")
    def v2_load_model(req: ModelLoadRequest) -> dict[str, Any]:
        target = (req.model_id or req.model_name or "").strip()
        if not target:
            raise HTTPException(status_code=400, detail="model_id is required")
        return _load_or_activate_model(target)

    @router.post("/models/{model_id}/activate")
    def v2_activate_model(model_id: str) -> dict[str, Any]:
        return _load_or_activate_model(model_id)

    @router.delete("/models/{model_id}")
    def v2_delete_model(model_id: str) -> dict[str, Any]:
        try:
            model_dir = xtts.model_store.get_model_dir(model_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if model_dir.name == xtts.model_version:
            raise HTTPException(status_code=400, detail="Cannot delete the currently active model")
        if not model_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
        shutil.rmtree(model_dir)
        return {"status": "deleted", "model_id": model_dir.name}

    # --- Voices ---
    @router.get("/voices", response_model=list[VoiceItem])
    def v2_list_voices() -> list[VoiceItem]:
        return [_build_voice_item(s) for s in xtts._get_speakers()]

    @router.post("/voices", response_model=VoiceItem)
    async def v2_upload_voice(
        file: UploadFile = File(...),
        name: str | None = Form(default=None),
        language: str = Form(default="auto"),
    ) -> VoiceItem:
        raw_name = (name or file.filename or "").strip()
        if not raw_name:
            raise HTTPException(status_code=400, detail="Voice name or filename is required")
        try:
            voice_id = normalize_voice_id(raw_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        content = await file.read()
        try:
            saved_path = xtts.voice_registry.save_voice_bytes(voice_id, content, overwrite=True)
        except (InvalidVoiceSampleError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        xtts.invalidate_voice_cache(voice_id)
        with voice_meta_lock:
            voice_languages[voice_id] = language or "auto"

        duration = round(get_wav_duration_seconds(saved_path), 2)
        return VoiceItem(
            id=voice_id,
            name=voice_id,
            kind="custom",
            language=language or "auto",
            duration_sec=duration,
            sample_url=f"/api/v2/voices/{voice_id}/preview",
            tags=["uploaded", "custom"],
            created_at=_iso_mtime(saved_path),
        )

    @router.delete("/voices/{voice_id}")
    def v2_delete_voice(voice_id: str) -> dict[str, Any]:
        try:
            normalized = normalize_voice_id(voice_id)
            removed = xtts.voice_registry.delete_voice(normalized)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if removed is None:
            raise HTTPException(status_code=404, detail=f"Voice '{normalized}' not found")
        xtts.invalidate_voice_cache(normalized)
        with voice_meta_lock:
            voice_languages.pop(normalized, None)
        return {"status": "deleted", "voice_id": normalized}

    @router.get("/voices/{voice_id}/preview")
    def v2_voice_preview(voice_id: str) -> FileResponse:
        try:
            wav_ref = xtts.get_speaker_wav(voice_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        target = Path(wav_ref[0] if isinstance(wav_ref, list) else wav_ref)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Voice preview not found")
        return FileResponse(str(target), media_type="audio/wav", filename=target.name)

    # --- TTS Synthesis & Streaming ---
    @router.post("/tts/synthesize", response_model=AudioTrack)
    def v2_synthesize(params: SynthesisParams) -> AudioTrack:
        if xtts.model is None and not xtts.engine.is_loaded:
            raise HTTPException(status_code=503, detail="XTTS model is not loaded.")
        text = params.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Text must not be empty.")

        try:
            lang = _resolve_language(params.language, text)
            cfg = xtts.build_synthesis_config(
                lang,
                overrides={
                    "speed": params.speed,
                    "temperature": params.temperature,
                    "top_k": params.top_k,
                    "top_p": params.top_p,
                    "repetition_penalty": params.repetition_penalty,
                    "length_penalty": params.length_penalty,
                    "enable_text_splitting": params.enable_text_splitting,
                },
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        track_id = f"take-{uuid4().hex[:12]}"
        out_path = history_store.audio_path(track_id)

        t0 = time.perf_counter()
        try:
            result = xtts.synthesize_wav(text, params.voice_id, cfg, out_path)
        except (ValueError, FileNotFoundError, InvalidVoiceSampleError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Synthesis failed: {exc}") from exc
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        duration_sec = (
            round(result.duration_seconds, 2)
            if result is not None and result.duration_seconds > 0
            else round(get_wav_duration_seconds(out_path), 2)
        )
        title = text[:52] + ("…" if len(text) > 52 else "")
        track = AudioTrack(
            id=track_id,
            title=title,
            text=text,
            voice_id=params.voice_id,
            voice_name=params.voice_id,
            language=lang,
            duration_sec=duration_sec,
            audio_url=f"/api/v2/history/{track_id}/audio",
            created_at=datetime.now(timezone.utc).isoformat(),
            elapsed_ms=elapsed_ms,
            preset=params.preset,
            postprocess=params.postprocess,
            peaks=_compute_wav_peaks(out_path),
        )
        return history_store.add_track(track)

    @router.post("/tts/stream")
    async def v2_stream(request: Request, params: SynthesisParams) -> StreamingResponse:
        if xtts.model is None and not xtts.engine.is_loaded:
            raise HTTPException(status_code=503, detail="XTTS model is not loaded.")
        text = params.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Text must not be empty.")

        try:
            lang = _resolve_language(params.language, text)
            cfg = xtts.build_synthesis_config(
                lang,
                overrides={
                    "speed": params.speed,
                    "temperature": params.temperature,
                    "top_k": params.top_k,
                    "top_p": params.top_p,
                    "repetition_penalty": params.repetition_penalty,
                    "length_penalty": params.length_penalty,
                    "enable_text_splitting": params.enable_text_splitting,
                },
            )
            # Validate speaker upfront before returning StreamingResponse
            xtts.get_speaker_wav(params.voice_id)
        except (ValueError, FileNotFoundError, InvalidVoiceSampleError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        async def _generator() -> AsyncIterator[bytes]:
            async for chunk in xtts.stream_wav_bytes(
                text,
                params.voice_id,
                cfg,
                include_wav_header=True,
            ):
                if await request.is_disconnected():
                    break
                yield chunk

        return StreamingResponse(_generator(), media_type="audio/wav")

    # --- History (both /history and /tts/history aliases for UI compatibility) ---
    @router.get("/history", response_model=list[AudioTrack])
    @router.get("/tts/history", response_model=list[AudioTrack])
    def v2_list_history() -> list[AudioTrack]:
        return history_store.list_tracks()

    @router.get("/history/{track_id}/audio")
    @router.get("/tts/history/{track_id}/audio")
    def v2_history_audio(track_id: str) -> FileResponse:
        try:
            wav_path = history_store.audio_path(track_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not wav_path.is_file():
            raise HTTPException(status_code=404, detail=f"Track '{track_id}' not found")
        return FileResponse(str(wav_path), media_type="audio/wav", filename=f"{track_id}.wav")

    @router.delete("/history/{track_id}")
    @router.delete("/tts/history/{track_id}")
    def v2_delete_history(track_id: str) -> dict[str, Any]:
        try:
            deleted = history_store.delete_track(track_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Track '{track_id}' not found")
        return {"status": "deleted", "id": track_id}

    # --- Batch + SSE (both /jobs/batch and /batch/* aliases for UI compatibility) ---
    @router.post("/jobs/batch", response_model=BatchJob)
    @router.post("/batch/start", response_model=BatchJob)
    async def v2_start_batch(req: BatchStartRequest) -> BatchJob:
        if xtts.model is None and not xtts.engine.is_loaded:
            raise HTTPException(status_code=503, detail="XTTS model is not loaded.")
        if not req.items:
            raise HTTPException(status_code=400, detail="Batch items list must not be empty.")
        try:
            xtts.get_speaker_wav(req.voice_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return await batch_manager.start_job(req)

    @router.get("/jobs/batch/{job_id}", response_model=BatchJob)
    @router.get("/batch/{job_id}", response_model=BatchJob)
    def v2_get_batch(job_id: str) -> BatchJob:
        job = batch_manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Batch job '{job_id}' not found")
        return job

    @router.get("/jobs/batch/{job_id}/events")
    @router.get("/batch/{job_id}/events")
    async def v2_batch_events(job_id: str, request: Request) -> StreamingResponse:
        if batch_manager.get_job(job_id) is None:
            raise HTTPException(status_code=404, detail=f"Batch job '{job_id}' not found")
        return StreamingResponse(
            batch_manager.subscribe(job_id, request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.get("/jobs/batch/{job_id}/files/{item_id}")
    @router.get("/batch/{job_id}/files/{item_id}")
    def v2_batch_item_file(job_id: str, item_id: str) -> FileResponse:
        try:
            wav_path = batch_manager.item_output_path(job_id, item_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not wav_path.is_file():
            raise HTTPException(status_code=404, detail="Batch item output not found")
        return FileResponse(str(wav_path), media_type="audio/wav", filename=wav_path.name)

    @router.get("/jobs/batch/{job_id}/zip")
    @router.get("/batch/{job_id}/zip")
    def v2_batch_zip(job_id: str) -> FileResponse:
        try:
            archive = batch_manager.zip_path(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not archive.is_file():
            raise HTTPException(status_code=404, detail="Batch archive not found")
        return FileResponse(str(archive), media_type="application/zip", filename=archive.name)

    return router
