"""Legacy API compatibility tests backed by xtts-core XttsEngine with a mock backend."""

from __future__ import annotations

import io
from pathlib import Path
import sys
import types
from typing import Iterator, Sequence
from unittest import mock
import wave

import numpy as np
import pytest

from xtts_core.backends.base import SynthesisResult, VoiceLatents
from xtts_core.config import SynthesisConfig


def _make_wav_bytes(duration_sec: float = 0.5, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x10\x00" * n_frames)
    return buf.getvalue()


class FakeBackend:
    """Lightweight in-memory TTSBackend implementing the xtts-core protocol."""

    name = "fake"

    def __init__(self, generated_texts: list[str]) -> None:
        self.is_loaded = True
        self.model_id: str | None = "v2.0.2"
        self.device = "cpu"
        self.generated_texts = generated_texts

    def load(self, model_dir: Path, *, model_id: str) -> None:
        self.is_loaded = True
        self.model_id = model_id

    def unload(self) -> None:
        self.is_loaded = False
        self.model_id = None

    def to_device(self, device: str) -> None:
        self.device = device

    def get_latents(self, wav_paths: Sequence[Path], config: SynthesisConfig) -> VoiceLatents:
        return VoiceLatents(gpt_cond_latent=list(wav_paths), speaker_embedding="emb")

    def synthesize(
        self,
        text: str,
        latents: VoiceLatents,
        config: SynthesisConfig,
    ) -> SynthesisResult:
        self.generated_texts.append(text)
        wav = np.linspace(-0.2, 0.2, int(0.4 * config.sample_rate), dtype=np.float32)
        return SynthesisResult(wav=wav, sample_rate=config.sample_rate, latency_seconds=0.01)

    def stream(
        self,
        text: str,
        latents: VoiceLatents,
        config: SynthesisConfig,
    ) -> Iterator[np.ndarray]:
        self.generated_texts.append(text)
        chunk = np.linspace(-0.15, 0.15, 2400, dtype=np.float32)
        yield chunk
        yield chunk


def _populate_dummy_model(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.pth").write_bytes(b"fake-weights")
    (model_dir / "vocab.json").write_text("{}", encoding="utf-8")
    (model_dir / "speakers_xtts.pth").write_bytes(b"fake-speakers")


@pytest.fixture()
def api_env(tmp_path, monkeypatch):
    speakers_dir = tmp_path / "speakers"
    output_dir = tmp_path / "output"
    models_dir = tmp_path / "models"
    speakers_dir.mkdir()
    output_dir.mkdir()
    models_dir.mkdir()
    _populate_dummy_model(models_dir / "v2.0.2")
    _populate_dummy_model(models_dir / "custom_v1")

    # Create a flat speaker and a multi-sample speaker directory
    (speakers_dir / "alice.wav").write_bytes(_make_wav_bytes(0.6))
    multi_dir = speakers_dir / "narrator"
    multi_dir.mkdir()
    (multi_dir / "part1.wav").write_bytes(_make_wav_bytes(0.6))

    monkeypatch.setenv("XTTS_SKIP_MODEL_LOAD", "1")
    monkeypatch.setenv("SPEAKER", str(speakers_dir))
    monkeypatch.setenv("OUTPUT", str(output_dir))
    monkeypatch.setenv("MODEL", str(models_dir))
    monkeypatch.setenv("BASE_HOST", "127.0.0.1")
    monkeypatch.setenv("BASE_URL", "http://127.0.0.1:8020")
    monkeypatch.setenv("TUNNEL_URL", "")
    monkeypatch.setenv("STREAM_MODE", "false")
    monkeypatch.setenv("STREAM_MODE_IMPROVE", "false")

    sys.modules.pop("xtts_api_server.server", None)
    import xtts_api_server.server as server

    generated_texts: list[str] = []
    server.XTTS.engine.backend = FakeBackend(generated_texts)

    from fastapi.testclient import TestClient

    client = TestClient(server.app)
    return types.SimpleNamespace(
        client=client,
        server=server,
        speakers_dir=speakers_dir,
        output_dir=output_dir,
        models_dir=models_dir,
        generated_texts=generated_texts,
        tmp_path=tmp_path,
    )


def test_core_read_endpoints(api_env):
    c = api_env.client

    r = c.get("/speakers_list")
    assert r.status_code == 200
    assert set(r.json()) == {"alice", "narrator"}

    r = c.get("/speakers")
    assert r.status_code == 200
    speakers = r.json()
    assert len(speakers) == 2
    for item in speakers:
        assert {"name", "voice_id", "preview_url"} <= set(item.keys())
        assert "None" not in item["preview_url"]
        assert item["preview_url"].startswith("http://127.0.0.1:8020/sample/")

    r = c.get("/speakers_list_extended")
    assert r.status_code == 200
    ext = {s["voice_id"]: s for s in r.json()["speakers"]}
    assert ext["alice"]["can_delete"] is True
    assert ext["alice"]["source"] == "uploaded_sample"
    assert ext["narrator"]["can_delete"] is False
    assert ext["narrator"]["source"] == "managed_directory"

    r = c.get("/languages")
    assert r.status_code == 200
    assert "English" in r.json()["languages"]
    assert r.json()["languages"]["English"] == "en"

    r = c.get("/get_folders")
    assert r.status_code == 200
    assert set(r.json().keys()) == {"speaker_folder", "output_folder", "model_folder"}

    r = c.get("/get_models_list")
    assert r.status_code == 200
    assert set(r.json()) == {"v2.0.2", "custom_v1"}

    r = c.get("/get_tts_settings")
    assert r.status_code == 200
    assert "stream_chunk_size" in r.json()


def test_settings_folders_and_model_switch(api_env):
    c = api_env.client

    valid_settings = {
        "stream_chunk_size": 120,
        "temperature": 0.7,
        "speed": 1.1,
        "length_penalty": 1.0,
        "repetition_penalty": 4.5,
        "top_p": 0.85,
        "top_k": 40,
        "enable_text_splitting": True,
    }
    assert c.post("/set_tts_settings", json=valid_settings).status_code == 200
    assert c.get("/get_tts_settings").json()["stream_chunk_size"] == 120

    bad_settings = {**valid_settings, "temperature": 9.9}
    assert c.post("/set_tts_settings", json=bad_settings).status_code == 400

    assert c.post("/set_output", json={"output_folder": str(api_env.output_dir)}).status_code == 200
    assert c.post("/set_output", json={"output_folder": "/nonexistent/xtts-dir-xyz"}).status_code == 400

    assert c.post("/set_speaker_folder", json={"speaker_folder": str(api_env.speakers_dir)}).status_code == 200
    assert c.post("/set_speaker_folder", json={"speaker_folder": "/nonexistent/xtts-spk-xyz"}).status_code == 400

    assert c.post("/switch_model", json={"model_name": "custom_v1"}).status_code == 200
    assert c.post("/switch_model", json={"model_name": "custom_v1"}).status_code == 400
    assert c.post("/switch_model", json={"model_name": "missing_model"}).status_code == 400


def test_sample_endpoint_and_path_traversal_protection(api_env):
    c = api_env.client

    r = c.get("/sample/alice.wav")
    assert r.status_code == 200
    assert r.content[:4] == b"RIFF"

    r = c.get("/sample/narrator/part1.wav")
    assert r.status_code == 200

    assert c.get("/sample/..%2F..%2Fetc%2Fpasswd").status_code in (400, 404)
    assert c.get("/sample//etc/passwd").status_code in (400, 404)
    assert c.get("/sample/missing.wav").status_code == 404


def test_upload_and_delete_voice_sample(api_env):
    c = api_env.client
    wav_data = _make_wav_bytes(0.8)

    # First upload
    r = c.post(
        "/upload_sample",
        files={"wavFile": ("bob.wav", wav_data, "audio/wav")},
    )
    assert r.status_code == 200
    assert r.json() == {"filename": "bob.wav", "voice_id": "bob", "replaced": False}
    assert (api_env.speakers_dir / "bob.wav").is_file()

    # Replace existing + invalidate latents cache
    api_env.server.XTTS.latents_cache["bob"] = ("latent", "emb")
    r = c.post(
        "/upload_sample",
        files={"wavFile": ("bob.wav", wav_data, "audio/wav")},
    )
    assert r.status_code == 200
    assert r.json()["replaced"] is True
    assert "bob" not in api_env.server.XTTS.latents_cache

    # Reject bad uploads
    assert c.post("/upload_sample", files={"wavFile": ("bob.mp3", wav_data, "audio/mpeg")}).status_code == 400
    assert c.post("/upload_sample", files={"wavFile": ("../evil.wav", wav_data, "audio/wav")}).status_code == 400
    assert c.post("/upload_sample", files={"wavFile": ("bad.wav", b"not a wav", "audio/wav")}).status_code == 400
    assert c.post("/upload_sample", files={"wavFile": ("empty.wav", b"", "audio/wav")}).status_code == 400

    # Delete flat uploaded voice
    r = c.delete("/voices/bob")
    assert r.status_code == 200
    assert r.json()["status"] == "deleted"
    assert not (api_env.speakers_dir / "bob.wav").exists()

    # Multi-sample directory cannot be deleted via DELETE /voices/{voice_id}
    assert c.delete("/voices/narrator").status_code == 404
    assert (api_env.speakers_dir / "narrator").is_dir()

    # Traversal in DELETE rejected
    assert c.delete("/voices/..%2Fetc").status_code in (400, 404)


def test_tts_to_audio_file_and_literal_txt_security(api_env):
    c = api_env.client

    secret_txt = api_env.tmp_path / "secret.txt"
    secret_txt.write_text("TOP SECRET CONTENT", encoding="utf-8")

    # HTTP routes must voice .txt paths literally, never read the file
    r = c.post(
        "/tts_to_audio/",
        json={"text": str(secret_txt), "speaker_wav": "alice", "language": "en"},
    )
    assert r.status_code == 200
    assert r.content[:4] == b"RIFF"
    assert api_env.generated_texts[-1] == str(secret_txt)

    r = c.post(
        "/tts_to_file",
        json={
            "text": str(secret_txt),
            "speaker_wav": "alice",
            "language": "en",
            "file_name_or_path": "saved.wav",
        },
    )
    assert r.status_code == 200
    assert Path(r.json()["output_path"]).is_file()
    assert api_env.generated_texts[-1] == str(secret_txt)

    # Unsupported language returns 400
    r = c.post(
        "/tts_to_audio/",
        json={"text": "hello", "speaker_wav": "alice", "language": "xx"},
    )
    assert r.status_code == 400

    # Local Python opt-in still works
    api_env.server.XTTS.process_tts_to_file(
        str(secret_txt), "alice", "en", file_name_or_path="optin.wav", allow_text_file=True
    )
    assert api_env.generated_texts[-1] == "TOP SECRET CONTENT"


def test_tts_stream_cache_hit_and_stream_mode_guard(api_env):
    c = api_env.client
    xtts = api_env.server.XTTS

    xtts.enable_cache_results = True
    params = {"text": "Hello stream", "speaker_wav": "alice", "language": "en"}

    r1 = c.get("/tts_stream", params=params)
    assert r1.status_code == 200
    assert r1.content[:4] == b"RIFF"
    assert len(r1.content) > 44

    # Second call hits cache and streams valid audio bytes
    r2 = c.get("/tts_stream", params=params)
    assert r2.status_code == 200
    assert r2.content[:4] == b"RIFF"
    assert len(r2.content) > 44

    # When local --streaming-mode is enabled, /tts_stream returns a clear 400
    with mock.patch.object(api_env.server, "STREAM_MODE", True):
        r3 = c.get("/tts_stream", params=params)
        assert r3.status_code == 400
        assert "--streaming-mode" in r3.json()["detail"]
