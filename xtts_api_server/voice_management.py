"""Safe voice sample validation, path resolution, and management helpers."""

import io
import math
import re
import wave
from pathlib import Path


VOICE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
MIN_XTTS_SAMPLE_SECONDS = 0.33
MAX_UPLOAD_SAMPLE_BYTES = 50 * 1024 * 1024  # 50 MB


class InvalidVoiceSampleError(ValueError):
    """Raised when a speaker voice sample is invalid or unusable by XTTS."""


def filter_valid_voice_samples(
    sample_paths,
    get_duration_seconds,
    min_duration_seconds: float = MIN_XTTS_SAMPLE_SECONDS,
):
    valid_paths = []
    rejected_paths = []

    for sample_path in sample_paths:
        try:
            duration_seconds = float(get_duration_seconds(sample_path))
        except Exception as exc:
            rejected_paths.append((sample_path, f"unreadable WAV ({type(exc).__name__}: {exc})"))
            continue

        if not math.isfinite(duration_seconds) or duration_seconds <= 0:
            rejected_paths.append((sample_path, "empty or invalid WAV duration"))
        elif duration_seconds < min_duration_seconds:
            rejected_paths.append(
                (
                    sample_path,
                    f"duration {duration_seconds:.3f}s is shorter than the XTTS minimum "
                    f"of {min_duration_seconds:.3f}s",
                )
            )
        else:
            valid_paths.append(sample_path)

    return valid_paths, rejected_paths


def normalize_voice_id(value: str) -> str:
    voice_id = str(value or "").strip()
    if voice_id.lower().endswith(".wav"):
        voice_id = voice_id[:-4]
    if (
        not voice_id
        or "/" in voice_id
        or "\\" in voice_id
        or ".." in voice_id
        or not VOICE_ID_PATTERN.fullmatch(voice_id)
    ):
        raise ValueError("Voice ID must use only letters, numbers, dot, dash, or underscore.")
    return voice_id


def resolve_safe_path(base_dir: str | Path, relative_path: str) -> Path:
    """Resolve a relative path strictly inside base_dir, preventing path traversal."""
    raw = str(relative_path or "").strip()
    if not raw or "\x00" in raw:
        raise ValueError("Invalid file path.")

    normalized_rel = Path(raw.replace("\\", "/"))
    if normalized_rel.is_absolute() or ".." in normalized_rel.parts:
        raise ValueError("Path traversal is not allowed.")

    base = Path(base_dir).resolve()
    candidate = (base / normalized_rel).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ValueError("Path escapes base directory.") from exc
    return candidate


def flat_voice_path(speaker_folder: str | Path, voice_id: str) -> Path:
    normalized = normalize_voice_id(voice_id)
    return resolve_safe_path(speaker_folder, f"{normalized}.wav")


def validate_wav_bytes(content: bytes, max_bytes: int = MAX_UPLOAD_SAMPLE_BYTES) -> None:
    """Validate that uploaded bytes are a non-empty, well-formed WAV file within size limits."""
    if not content:
        raise ValueError("Uploaded WAV is empty.")
    if len(content) > max_bytes:
        raise ValueError(f"Uploaded WAV exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.")
    if len(content) < 12 or content[:4] != b"RIFF" or content[8:12] != b"WAVE":
        raise ValueError("Uploaded file is not a valid WAV audio file.")

    try:
        with wave.open(io.BytesIO(content), "rb") as wav_file:
            if wav_file.getnchannels() <= 0 or wav_file.getframerate() <= 0:
                raise ValueError("Uploaded WAV has invalid audio stream parameters.")
    except wave.Error as exc:
        raise ValueError(f"Uploaded WAV could not be parsed: {exc}") from exc


def delete_flat_voice(speaker_folder: str | Path, voice_id: str) -> Path | None:
    path = flat_voice_path(speaker_folder, voice_id)
    if not path.is_file():
        return None
    path.unlink()
    return path
