"""TTS wrapper bridging legacy xtts-api-server routes and v2 API onto xtts-core."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import socket
import threading
import time
from typing import Any, AsyncIterator
from uuid import uuid4
import wave

from loguru import logger
import numpy as np

from xtts_core import EngineConfig, SynthesisConfig, XttsEngine
from xtts_core.backends.base import SynthesisResult
from xtts_core.engine import float_to_pcm16, make_wav_header, save_wav
from xtts_core.models import (
    OFFICIAL_MODEL_VERSIONS,
    ModelStore,
    normalize_model_version,
)
from xtts_core.text import (
    SUPPORTED_LANGUAGES,
    clean_text as core_clean_text,
    normalize_language,
)
from xtts_core.voices import (
    InvalidVoiceSampleError,
    VoiceRegistry,
    get_wav_duration_seconds,
    normalize_voice_id,
    resolve_safe_path,
    validate_wav_bytes,
)


class InvalidSettingsError(Exception):
    """Raised when invalid TTS settings or model names are supplied."""


# Legacy-compatible language maps
supported_languages: dict[str, str] = dict(SUPPORTED_LANGUAGES)
reversed_supported_languages: dict[str, str] = {
    name: code for code, name in supported_languages.items()
}

default_tts_settings: dict[str, Any] = {
    "temperature": 0.75,
    "length_penalty": 1.0,
    "repetition_penalty": 5.0,
    "top_k": 50,
    "top_p": 0.85,
    "speed": 1.0,
    "enable_text_splitting": True,
}

official_model_list: list[str] = list(OFFICIAL_MODEL_VERSIONS)


def _detect_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class TTSWrapper:
    """Facade wrapping :class:`xtts_core.XttsEngine` with legacy API compatibility."""

    def __init__(
        self,
        output_folder: str = "./output",
        speaker_folder: str = "./speakers",
        model_folder: str = "./xtts_folder",
        lowvram: bool = False,
        model_source: str = "local",
        model_version: str = "v2.0.2",
        device: str = "cuda",
        deepspeed: bool = False,
        enable_cache_results: bool = True,
        *,
        backend: str = "coqui",
        dtype: str = "auto",
        engine: XttsEngine | None = None,
    ) -> None:
        self.cuda = device
        self.lowvram = bool(lowvram)
        self.device = "cpu" if self.lowvram else (device if _detect_cuda_available() or device == "cpu" else "cpu")

        self.model_source = model_source
        self.model_version = normalize_model_version(model_version)
        self.tts_settings: dict[str, Any] = default_tts_settings.copy()
        self.stream_chunk_size: int = 100
        self.deepspeed = bool(deepspeed)

        self.speaker_folder = str(speaker_folder)
        self.output_folder = str(output_folder)
        self.model_folder = str(model_folder)

        self.latents_cache: dict[str, Any] = {}
        self._cache_lock = threading.Lock()
        self._custom_model: Any = None

        self.create_directories()

        self.engine_config = EngineConfig(
            backend=backend,  # type: ignore[arg-type]
            model_dir=Path(self.model_folder),
            speakers_dir=Path(self.speaker_folder),
            model_version=self.model_version,
            device=device if device in {"auto", "cpu", "cuda", "mps"} or device.startswith("cuda:") else "auto",
            dtype=dtype,  # type: ignore[arg-type]
            lowvram=self.lowvram,
            use_deepspeed=self.deepspeed,
        )
        self.engine: XttsEngine = engine or XttsEngine(self.engine_config)

        self.enable_cache_results = bool(enable_cache_results)
        self.cache_file_path = os.path.join(self.output_folder, "cache.json")
        self.is_official_model = self.isModelOfficial(self.model_version)

        if self.enable_cache_results:
            with open(self.cache_file_path, "w", encoding="utf-8") as cache_file:
                json.dump({}, cache_file)

    @property
    def model(self) -> Any:
        if self._custom_model is not None:
            return self._custom_model
        return self.engine.backend if self.engine.is_loaded else None

    @model.setter
    def model(self, value: Any) -> None:
        self._custom_model = value

    @property
    def model_store(self) -> ModelStore:
        return self.engine.model_store

    @property
    def voice_registry(self) -> VoiceRegistry:
        return self.engine.voice_registry

    # --- Helper methods ---
    def isModelOfficial(self, model_version: str) -> bool:
        try:
            is_off = self.model_store.is_official(model_version)
        except ValueError:
            is_off = False
        if is_off:
            self.is_official_model = True
        return is_off

    def check_model_version_old_format(self, model_version: str) -> str:
        return normalize_model_version(model_version)

    def get_models_list(self) -> list[str]:
        return [info.name for info in self.model_store.list_models()]

    def get_wav_header(self, channels: int = 1, sample_rate: int = 24000, width: int = 2) -> bytes:
        return make_wav_header(channels=channels, sample_rate=sample_rate, sample_width=width)

    def invalidate_voice_cache(self, voice_id: str | None = None) -> None:
        if voice_id is not None:
            self.latents_cache.pop(voice_id, None)
        else:
            self.latents_cache.clear()
        self.engine.voice_cache.invalidate()

    # --- Cache helpers ---
    def check_cache(self, text_params: dict[str, Any]) -> str | None:
        if not self.enable_cache_results:
            return None

        with self._cache_lock:
            try:
                with open(self.cache_file_path, "r", encoding="utf-8") as cache_file:
                    cache_data = json.load(cache_file)

                for entry in cache_data.values():
                    if all(entry.get(key) == value for key, value in text_params.items()):
                        return entry.get("file_name")

                return None
            except (FileNotFoundError, json.JSONDecodeError):
                return None

    def update_cache(self, text_params: dict[str, Any], file_name: str) -> None:
        if not self.enable_cache_results:
            return
        with self._cache_lock:
            try:
                if os.path.exists(self.cache_file_path) and os.path.getsize(self.cache_file_path) > 0:
                    with open(self.cache_file_path, "r", encoding="utf-8") as cache_file:
                        cache_data = json.load(cache_file)
                else:
                    cache_data = {}

                cache_key = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid4().hex[:8]}"
                cache_data[cache_key] = {**text_params, "file_name": file_name}

                with open(self.cache_file_path, "w", encoding="utf-8") as cache_file:
                    json.dump(cache_data, cache_file)

                logger.info("Cache updated successfully.")
            except (OSError, json.JSONDecodeError) as exc:
                logger.error(f"Error occurred while updating cache: {exc}")

    # --- Model lifecycle ---
    def load_model(self, load: bool = True) -> None:
        del load
        self.load_local_model()
        if not self.lowvram:
            logger.info("Pre-creating latents for all current speakers")
            self.create_latents_for_all()
        logger.info("Model successfully loaded")

    def load_local_model(self, load: bool = True) -> None:
        del load
        self.engine.load(self.model_version)

    def switch_model(self, model_name: str) -> None:
        normalized = self.check_model_version_old_format(model_name)
        model_list = self.get_models_list()

        if normalized == self.model_version:
            raise InvalidSettingsError("The model with this name is already loaded in memory")

        if normalized not in model_list:
            raise InvalidSettingsError(
                f"A model with `{model_name}` name is not in the models folder, "
                f"the current available models: {model_list}"
            )

        logger.info(f"Switching model from {self.model_version} to {normalized}")
        self.invalidate_voice_cache()
        self.model_version = normalized
        self.engine.config.model_version = normalized
        self.engine.switch_model(normalized)
        logger.info(f"Model {normalized} successfully loaded")

    # --- Speaker & directory helpers ---
    def create_latents_for_all(self) -> None:
        if not self.engine.is_loaded:
            return
        speakers_list = self._get_speakers()
        created_count = 0
        skipped_count = 0
        for speaker in speakers_list:
            try:
                latents = self.engine.get_latents(speaker["speaker_wav"])
                self.latents_cache[speaker["speaker_name"]] = latents
                created_count += 1
            except (InvalidVoiceSampleError, FileNotFoundError, ValueError) as exc:
                skipped_count += 1
                logger.warning(f"Skipping XTTS speaker during startup: {exc}")
        logger.info(
            f"Latents created for {created_count} speakers; skipped {skipped_count} invalid speakers."
        )

    def create_directories(self) -> None:
        for directory in (self.output_folder, self.speaker_folder, self.model_folder):
            absolute_path = os.path.abspath(os.path.normpath(directory))
            if not os.path.exists(absolute_path):
                os.makedirs(absolute_path, exist_ok=True)
                logger.info(f"Folder in the path {absolute_path} has been created")

    def set_speaker_folder(self, folder: str) -> None:
        if os.path.exists(folder) and os.path.isdir(folder):
            self.speaker_folder = folder
            self.engine.config.speakers_dir = Path(folder)
            self.engine.voice_registry = VoiceRegistry(folder)
            self.invalidate_voice_cache()
            self.create_directories()
            logger.info(f"Speaker folder is set to {folder}")
        else:
            raise ValueError("Provided path is not a valid directory")

    def set_out_folder(self, folder: str) -> None:
        if os.path.exists(folder) and os.path.isdir(folder):
            self.output_folder = folder
            self.cache_file_path = os.path.join(self.output_folder, "cache.json")
            self.create_directories()
            logger.info(f"Output folder is set to {folder}")
        else:
            raise ValueError("Provided path is not a valid directory")

    def set_tts_settings(
        self,
        temperature: float,
        speed: float,
        length_penalty: float,
        repetition_penalty: float,
        top_p: float,
        top_k: int,
        enable_text_splitting: bool,
        stream_chunk_size: int,
    ) -> None:
        if not (0.01 <= temperature <= 1):
            raise InvalidSettingsError("Temperature must be between 0.01 and 1.")
        if not (0.2 <= speed <= 2):
            raise InvalidSettingsError("Speed must be between 0.2 and 2.")
        if not isinstance(length_penalty, (float, int)):
            raise InvalidSettingsError("Length penalty must be a floating point number.")
        if not (0.1 <= repetition_penalty <= 10.0):
            raise InvalidSettingsError("Repetition penalty must be between 0.1 and 10.0.")
        if not (0.01 <= top_p <= 1):
            raise InvalidSettingsError("Top_p must be between 0.01 and 1 and must be a float.")
        if not (1 <= top_k <= 100):
            raise InvalidSettingsError("Top_k must be an integer between 1 and 100.")
        if not (20 <= stream_chunk_size <= 400):
            raise InvalidSettingsError("Stream chunk size must be an integer between 20 and 400.")
        if not isinstance(enable_text_splitting, bool):
            raise InvalidSettingsError("Enable text splitting must be either True or False.")

        self.tts_settings = {
            "temperature": float(temperature),
            "speed": float(speed),
            "length_penalty": float(length_penalty),
            "repetition_penalty": float(repetition_penalty),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "enable_text_splitting": enable_text_splitting,
        }
        self.stream_chunk_size = int(stream_chunk_size)

    def build_synthesis_config(
        self,
        language: str,
        overrides: dict[str, Any] | None = None,
    ) -> SynthesisConfig:
        params: dict[str, Any] = {
            "language": normalize_language(language),
            "temperature": self.tts_settings["temperature"],
            "length_penalty": max(0.01, float(self.tts_settings["length_penalty"])),
            "repetition_penalty": max(1.0, float(self.tts_settings["repetition_penalty"])),
            "top_k": int(self.tts_settings["top_k"]),
            "top_p": float(self.tts_settings["top_p"]),
            "speed": float(self.tts_settings["speed"]),
            "enable_text_splitting": bool(self.tts_settings["enable_text_splitting"]),
            "stream_chunk_size": int(self.stream_chunk_size),
        }
        if overrides:
            for key, value in overrides.items():
                if value is not None and key in SynthesisConfig.model_fields:
                    params[key] = value
        return SynthesisConfig(**params)

    # --- Speaker listing ---
    def get_wav_files(self, directory: str | Path) -> list[str]:
        return sorted(f for f in os.listdir(directory) if f.lower().endswith(".wav"))

    def _get_speakers(self) -> list[dict[str, Any]]:
        speakers: list[dict[str, Any]] = []
        if not os.path.isdir(self.speaker_folder):
            return speakers
        for entry in sorted(os.listdir(self.speaker_folder)):
            full_path = os.path.join(self.speaker_folder, entry)
            if os.path.isdir(full_path):
                subdir_files = self.get_wav_files(full_path)
                if not subdir_files:
                    continue
                speakers.append(
                    {
                        "speaker_name": entry,
                        "speaker_wav": [os.path.join(self.speaker_folder, entry, s) for s in subdir_files],
                        "preview": os.path.join(entry, subdir_files[0]),
                    }
                )
            elif entry.lower().endswith(".wav"):
                speaker_name = os.path.splitext(entry)[0]
                speakers.append(
                    {
                        "speaker_name": speaker_name,
                        "speaker_wav": full_path,
                        "preview": entry,
                    }
                )
        return speakers

    def get_speakers(self) -> list[str]:
        return [s["speaker_name"] for s in self._get_speakers()]

    def get_local_ip(self) -> str | None:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(("10.255.255.255", 1))
                return sock.getsockname()[0]
        except Exception as exc:
            logger.debug(f"Failed to obtain local IP: {exc}")
            return None

    def get_speakers_special(self) -> list[dict[str, str]]:
        base_url = os.getenv("BASE_URL", "http://127.0.0.1:8020")
        if base_url and not base_url.startswith(("http://", "https://")):
            base_url = f"http://{base_url}"
        base_host = os.getenv("BASE_HOST", "127.0.0.1")
        base_port = os.getenv("BASE_PORT", "8020")
        tunnel_url = os.getenv("TUNNEL_URL", "").rstrip("/")

        is_local_host = base_host in ("127.0.0.1", "localhost")
        if tunnel_url == "" and not is_local_host:
            local_ip = self.get_local_ip() or "127.0.0.1"
            tunnel_url = f"http://{local_ip}:{base_port}"

        prefix = tunnel_url if tunnel_url else base_url.rstrip("/")
        speakers_special: list[dict[str, str]] = []
        for speaker in self._get_speakers():
            preview_rel = speaker["preview"].replace("\\", "/")
            speakers_special.append(
                {
                    "name": speaker["speaker_name"],
                    "voice_id": speaker["speaker_name"],
                    "preview_url": f"{prefix}/sample/{preview_rel}",
                }
            )
        return speakers_special

    def list_languages(self) -> dict[str, str]:
        return reversed_supported_languages

    def get_speaker_wav(self, speaker_name_or_path: str) -> str | list[str]:
        if speaker_name_or_path.lower().endswith(".wav"):
            if os.path.isabs(speaker_name_or_path):
                return speaker_name_or_path
            resolved = resolve_safe_path(self.speaker_folder, speaker_name_or_path)
            if not resolved.is_file():
                raise ValueError(f"Speaker {speaker_name_or_path} not found.")
            return str(resolved)

        voice_id = normalize_voice_id(speaker_name_or_path)
        full_path = resolve_safe_path(self.speaker_folder, voice_id)
        wav_file = resolve_safe_path(self.speaker_folder, f"{voice_id}.wav")
        if full_path.is_dir():
            wavs = [str(full_path / wav) for wav in self.get_wav_files(full_path)]
            if not wavs:
                raise ValueError(f"no wav files found in {full_path}")
            return wavs
        if wav_file.is_file():
            return str(wav_file)
        raise ValueError(f"Speaker {speaker_name_or_path} not found.")

    # --- Text & Generation ---
    def clean_text(self, text: str) -> str:
        return core_clean_text(text)

    def synthesize_wav(
        self,
        text: str,
        speaker_name_or_path: str,
        config: SynthesisConfig,
        output_path: str | Path,
    ) -> SynthesisResult:
        speaker_wav = self.get_speaker_wav(speaker_name_or_path)
        return self.engine.synthesize(
            text=text,
            speaker=speaker_wav,
            config=config,
            output_path=output_path,
        )

    async def stream_wav_bytes(
        self,
        text: str,
        speaker_name_or_path: str,
        config: SynthesisConfig,
        *,
        include_wav_header: bool = True,
    ) -> AsyncIterator[bytes]:
        speaker_wav = self.get_speaker_wav(speaker_name_or_path)
        async for chunk in self.engine.astream_pcm16(
            text=text,
            speaker=speaker_wav,
            config=config,
            include_wav_header=include_wav_header,
        ):
            yield chunk

    async def stream_generation(
        self,
        text: str,
        speaker_name: str,
        speaker_wav: str | list[str],
        language: str,
        output_file: str,
    ) -> AsyncIterator[bytes]:
        del speaker_name
        start_time = time.time()
        cfg = self.build_synthesis_config(language)
        file_chunks: list[np.ndarray] = []

        async for chunk in self.engine.astream(text, speaker_wav, config=cfg):
            arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
            file_chunks.append(arr)
            yield float_to_pcm16(arr)

        if file_chunks:
            full_wav = np.concatenate(file_chunks, axis=0)
            save_wav(output_file, full_wav, sample_rate=cfg.sample_rate)
        else:
            logger.warning("No audio generated.")

        logger.info(f"Processing time: {time.time() - start_time:.2f} seconds.")

    def local_generation(
        self,
        text: str,
        speaker_name: str,
        speaker_wav: str | list[str],
        language: str,
        output_file: str,
    ) -> None:
        del speaker_name
        start_time = time.time()
        cfg = self.build_synthesis_config(language)
        self.engine.synthesize(text, speaker_wav, config=cfg, output_path=output_file)
        logger.info(f"Processing time: {time.time() - start_time:.2f} seconds.")

    async def _stream_cached_wav(self, wav_path: str, chunk_frames: int = 4096) -> AsyncIterator[bytes]:
        with wave.open(wav_path, "rb") as wav_file:
            while True:
                data = wav_file.readframes(chunk_frames)
                if not data:
                    break
                yield data

    def process_tts_to_file(
        self,
        text: str,
        speaker_name_or_path: str,
        language: str,
        file_name_or_path: str = "out.wav",
        stream: bool = False,
        allow_text_file: bool = False,
    ) -> str | AsyncIterator[bytes]:
        # 'text' is synthesized literally unless a local caller explicitly opts in with
        # allow_text_file=True; HTTP routes must never opt in.
        speaker_wav = self.get_speaker_wav(speaker_name_or_path)
        if os.path.isabs(file_name_or_path):
            output_file = file_name_or_path
        else:
            output_file = os.path.join(self.output_folder, file_name_or_path)

        if allow_text_file and os.path.isfile(text) and text.lower().endswith(".txt"):
            with open(text, "r", encoding="utf-8") as handle:
                text = handle.read()

        if self.enable_cache_results:
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            base_name = os.path.basename(file_name_or_path)
            output_file = os.path.join(
                self.output_folder,
                f"{timestamp}_{uuid4().hex[:8]}_cache_{base_name}",
            )

        clear_text = self.clean_text(text)
        text_params = {
            "text": clear_text,
            "speaker_name_or_path": speaker_name_or_path,
            "language": language,
        }

        cached_result = self.check_cache(text_params)
        if cached_result is not None and os.path.isfile(cached_result):
            logger.info("Using cached result.")
            if stream:
                return self._stream_cached_wav(cached_result)
            return cached_result

        if stream:

            async def stream_fn() -> AsyncIterator[bytes]:
                async for chunk in self.stream_generation(
                    clear_text,
                    speaker_name_or_path,
                    speaker_wav,
                    language,
                    output_file,
                ):
                    yield chunk
                if self.enable_cache_results:
                    self.update_cache(text_params, output_file)
                elif os.path.isfile(output_file):
                    try:
                        os.unlink(output_file)
                    except OSError:
                        pass

            return stream_fn()

        self.local_generation(clear_text, speaker_name_or_path, speaker_wav, language, output_file)
        self.update_cache(text_params, output_file)
        return output_file

    # --- Telemetry helper for /api/v2/health ---
    def get_gpu_info(self) -> dict[str, Any]:
        try:
            import torch

            if torch.cuda.is_available():
                idx = torch.cuda.current_device()
                props = torch.cuda.get_device_properties(idx)
                total_gb = round(props.total_memory / (1024**3), 2)
                used_gb = round(torch.cuda.memory_allocated(idx) / (1024**3), 2)
                return {
                    "available": True,
                    "name": props.name,
                    "vram_used_gb": used_gb,
                    "vram_total_gb": total_gb,
                    "cuda_version": getattr(torch.version, "cuda", None),
                }
        except Exception:
            pass
        return {
            "available": False,
            "name": "CPU",
            "vram_used_gb": 0.0,
            "vram_total_gb": 0.0,
            "cuda_version": None,
        }


__all__ = [
    "InvalidSettingsError",
    "InvalidVoiceSampleError",
    "TTSWrapper",
    "default_tts_settings",
    "get_wav_duration_seconds",
    "normalize_voice_id",
    "official_model_list",
    "resolve_safe_path",
    "reversed_supported_languages",
    "supported_languages",
    "validate_wav_bytes",
]
