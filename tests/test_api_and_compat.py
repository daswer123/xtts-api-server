import io
import os
import sys
import types
import wave
from pathlib import Path
from unittest import mock

import pytest


def _make_wav_bytes(duration_sec: float = 0.5, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


def _install_heavy_module_stubs():
    """Install minimal stubs for torch/torchaudio/TTS when running in a lightweight CPU test env."""
    if "torch" not in sys.modules:
        torch_mod = types.ModuleType("torch")
        torch_mod.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            empty_cache=lambda: None,
        )
        torch_mod.serialization = types.SimpleNamespace(add_safe_globals=lambda items: None)

        def _fake_load(path, weights_only=True, **kwargs):
            return {"path": path, "weights_only": weights_only}

        torch_mod.load = _fake_load
        sys.modules["torch"] = torch_mod

    if "torchaudio" not in sys.modules:
        ta_mod = types.ModuleType("torchaudio")
        ta_mod.save = lambda *a, **k: None
        ta_mod.load = lambda *a, **k: (None, 24000)
        sys.modules["torchaudio"] = ta_mod

    if "TTS" not in sys.modules:
        tts_pkg = types.ModuleType("TTS")
        tts_api = types.ModuleType("TTS.api")
        tts_api.TTS = object
        tts_tts = types.ModuleType("TTS.tts")
        tts_configs = types.ModuleType("TTS.tts.configs")
        tts_xtts_cfg = types.ModuleType("TTS.tts.configs.xtts_config")
        tts_xtts_cfg.XttsConfig = object
        tts_models = types.ModuleType("TTS.tts.models")
        tts_xtts_mod = types.ModuleType("TTS.tts.models.xtts")
        tts_xtts_mod.Xtts = object

        sys.modules["TTS"] = tts_pkg
        sys.modules["TTS.api"] = tts_api
        sys.modules["TTS.tts"] = tts_tts
        sys.modules["TTS.tts.configs"] = tts_configs
        sys.modules["TTS.tts.configs.xtts_config"] = tts_xtts_cfg
        sys.modules["TTS.tts.models"] = tts_models
        sys.modules["TTS.tts.models.xtts"] = tts_xtts_mod


_install_heavy_module_stubs()


@pytest.fixture()
def api_env(tmp_path, monkeypatch):
    speakers_dir = tmp_path / "speakers"
    output_dir = tmp_path / "output"
    models_dir = tmp_path / "models"
    speakers_dir.mkdir()
    output_dir.mkdir()
    models_dir.mkdir()
    (models_dir / "v2.0.2").mkdir()
    (models_dir / "custom_v1").mkdir()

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

    # Reload server cleanly per test
    sys.modules.pop("xtts_api_server.server", None)
    import xtts_api_server.server as server

    generated_texts = []

    def fake_local_generation(text, speaker_name, speaker_wav, language, output_file):
        generated_texts.append(text)
        Path(output_file).write_bytes(_make_wav_bytes(0.4))

    async def fake_stream_generation(text, speaker_name, speaker_wav, language, output_file):
        generated_texts.append(text)
        wav_bytes = _make_wav_bytes(0.4)
        Path(output_file).write_bytes(wav_bytes)
        yield b"\x01\x02" * 64
        yield b"\x03\x04" * 64

    server.XTTS.model = object()
    server.XTTS.local_generation = fake_local_generation
    server.XTTS.stream_generation = fake_stream_generation
    server.XTTS.load_local_model = lambda load=True: setattr(server.XTTS, "model", object())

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

    # Traversal attempts must be rejected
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

    # Unsupported language returns 400 (not 500)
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

    # Enable cache and verify /tts_stream works on both cache miss and cache hit (#58)
    xtts.enable_cache_results = True
    params = {"text": "Hello stream", "speaker_wav": "alice", "language": "en"}

    r1 = c.get("/tts_stream", params=params)
    assert r1.status_code == 200
    assert r1.content[:4] == b"RIFF"
    assert len(r1.content) > 44

    # Second call hits cache and must still stream valid audio bytes
    r2 = c.get("/tts_stream", params=params)
    assert r2.status_code == 200
    assert r2.content[:4] == b"RIFF"
    assert len(r2.content) > 44

    # When local --streaming-mode is enabled, /tts_stream returns a clear 400 (#47/#97)
    with mock.patch.object(api_env.server, "STREAM_MODE", True):
        r3 = c.get("/tts_stream", params=params)
        assert r3.status_code == 400
        assert "--streaming-mode" in r3.json()["detail"]


def test_torch_load_weights_only_false_helper():
    import torch
    from xtts_api_server.torch_compat import torch_load_weights_only_false

    original = torch.load
    with torch_load_weights_only_false():
        # Default becomes weights_only=False
        assert torch.load("checkpoint.pth")["weights_only"] is False
        # Explicit weights_only=True is preserved
        assert torch.load("checkpoint.pth", weights_only=True)["weights_only"] is True
    assert torch.load is original

    # Restores torch.load even on exception
    with pytest.raises(RuntimeError):
        with torch_load_weights_only_false():
            raise RuntimeError("boom")
    assert torch.load is original


def test_filter_valid_voice_samples():
    from xtts_api_server.voice_management import MIN_XTTS_SAMPLE_SECONDS, filter_valid_voice_samples

    durations = {"ok.wav": 1.2, "short.wav": MIN_XTTS_SAMPLE_SECONDS - 0.05}

    def get_dur(p):
        if p == "broken.wav":
            raise RuntimeError("bad wav")
        return durations[p]

    valid, rejected = filter_valid_voice_samples(["ok.wav", "short.wav", "broken.wav"], get_dur)
    assert valid == ["ok.wav"]
    assert [p for p, _ in rejected] == ["short.wav", "broken.wav"]
