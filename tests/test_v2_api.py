"""Tests for /api/v2/* endpoints matching xtts-studio-ui/src/api/client.ts & types/api.ts."""

from __future__ import annotations

import json
import time

from tests.test_api_and_compat import _make_wav_bytes, api_env  # noqa: F401


def test_v2_health_and_models(api_env):  # noqa: F811
    c = api_env.client

    r = c.get("/api/v2/health")
    assert r.status_code == 200
    health = r.json()
    assert health["status"] == "ok"
    assert health["version"] == "1.0.0"
    assert health["mode"] == "webui"
    assert health["active_model"] == "v2.0.2"
    assert {"available", "name", "vram_used_gb", "vram_total_gb"} <= set(health["gpu"].keys())
    assert health["capabilities"]["tts"] is True
    assert health["capabilities"]["streaming"] is True
    assert health["capabilities"]["batch"] is True

    r = c.get("/api/v2/models")
    assert r.status_code == 200
    models = {m["id"]: m for m in r.json()}
    assert set(models.keys()) == {"v2.0.2", "custom_v1"}
    assert models["v2.0.2"]["active"] is True
    assert models["v2.0.2"]["kind"] == "base"
    assert models["custom_v1"]["active"] is False
    assert models["custom_v1"]["kind"] == "finetuned"

    # Switch via POST /api/v2/models/load
    r = c.post("/api/v2/models/load", json={"model_id": "custom_v1"})
    assert r.status_code == 200
    assert r.json()["active_model"] == "custom_v1"

    # Switch back via POST /api/v2/models/{id}/activate (used by xtts-studio-ui)
    r = c.post("/api/v2/models/v2.0.2/activate")
    assert r.status_code == 200
    assert r.json()["active_model"] == "v2.0.2"

    # Cannot delete active model, can delete inactive model
    assert c.delete("/api/v2/models/v2.0.2").status_code == 400
    assert c.delete("/api/v2/models/custom_v1").status_code == 200
    assert [m["id"] for m in c.get("/api/v2/models").json()] == ["v2.0.2"]


def test_v2_voices_crud_and_preview(api_env):  # noqa: F811
    c = api_env.client

    r = c.get("/api/v2/voices")
    assert r.status_code == 200
    voices = {v["id"]: v for v in r.json()}
    assert set(voices.keys()) == {"alice", "narrator"}
    assert voices["alice"]["sample_url"] == "/api/v2/voices/alice/preview"
    assert voices["alice"]["duration_sec"] > 0.3

    # Upload via POST /api/v2/voices
    wav = _make_wav_bytes(0.9)
    r = c.post(
        "/api/v2/voices",
        files={"file": ("charlie.wav", wav, "audio/wav")},
        data={"name": "charlie", "language": "ru"},
    )
    assert r.status_code == 200
    created = r.json()
    assert created["id"] == "charlie"
    assert created["language"] == "ru"
    assert created["kind"] == "custom"
    assert created["sample_url"] == "/api/v2/voices/charlie/preview"

    # Preview returns WAV bytes
    prev = c.get("/api/v2/voices/charlie/preview")
    assert prev.status_code == 200
    assert prev.content[:4] == b"RIFF"

    # Delete voice
    d = c.delete("/api/v2/voices/charlie")
    assert d.status_code == 200
    assert d.json()["status"] == "deleted"
    assert c.get("/api/v2/voices/charlie/preview").status_code == 404


def test_v2_synthesize_stream_and_history(api_env):  # noqa: F811
    c = api_env.client

    payload = {
        "text": "Привет из новой студии XTTS!",
        "voice_id": "alice",
        "language": "auto",
        "speed": 1.0,
        "temperature": 0.75,
        "top_k": 50,
        "top_p": 0.85,
        "repetition_penalty": 5.0,
        "length_penalty": 1.0,
        "enable_text_splitting": True,
        "postprocess": {"denoise": False, "resemble": False, "rvc": False},
    }

    r = c.post("/api/v2/tts/synthesize", json=payload)
    assert r.status_code == 200
    track = r.json()
    assert track["id"].startswith("take-")
    assert track["language"] == "ru"
    assert track["voice_id"] == "alice"
    assert track["audio_url"] == f"/api/v2/history/{track['id']}/audio"
    assert track["duration_sec"] > 0
    assert len(track["peaks"]) == 48

    # Both /api/v2/history and /api/v2/tts/history return the track
    h1 = c.get("/api/v2/history")
    h2 = c.get("/api/v2/tts/history")
    assert h1.status_code == 200 and h2.status_code == 200
    assert len(h1.json()) == 1
    assert h1.json()[0]["id"] == track["id"]
    assert h2.json()[0]["id"] == track["id"]

    # Fetch audio
    audio = c.get(track["audio_url"])
    assert audio.status_code == 200
    assert audio.content[:4] == b"RIFF"

    # Stream synthesis
    sr = c.post("/api/v2/tts/stream", json={**payload, "language": "en", "text": "Streaming audio test"})
    assert sr.status_code == 200
    assert sr.content[:4] == b"RIFF"
    assert len(sr.content) > 44

    # Delete history entry
    dr = c.delete(f"/api/v2/history/{track['id']}")
    assert dr.status_code == 200
    assert c.get("/api/v2/history").json() == []
    assert c.get(track["audio_url"]).status_code == 404


def test_v2_batch_jobs_and_sse(api_env):  # noqa: F811
    c = api_env.client

    req = {
        "voice_id": "alice",
        "language": "en",
        "sync_subtitles": False,
        "items": [
            {"id": "item-1", "filename": "chapter1.txt", "format": "txt", "segments": 2, "text": "First chapter."},
            {"id": "item-2", "filename": "chapter2.txt", "format": "txt", "segments": 1, "text": "Second chapter."},
        ],
    }

    r = c.post("/api/v2/jobs/batch", json=req)
    assert r.status_code == 200
    job = r.json()
    job_id = job["job_id"]
    assert job_id.startswith("batch-")

    # Consume SSE events until completion
    events = []
    with c.stream("GET", f"/api/v2/jobs/batch/{job_id}/events") as sse:
        assert sse.status_code == 200
        for line in sse.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: "):]))

    assert len(events) >= 1
    final_state = events[-1]
    assert final_state["status"] == "completed"
    assert all(it["status"] == "done" and it["progress"] == 100 for it in final_state["items"])
    assert final_state["zip_url"] == f"/api/v2/batch/{job_id}/zip"

    # Download individual item WAV and ZIP archive
    item_wav = c.get(final_state["items"][0]["output_url"])
    assert item_wav.status_code == 200
    assert item_wav.content[:4] == b"RIFF"

    zip_resp = c.get(final_state["zip_url"])
    assert zip_resp.status_code == 200
    assert zip_resp.content[:2] == b"PK"

    # Also verify /api/v2/batch/start alias used by xtts-studio-ui
    r2 = c.post("/api/v2/batch/start", json=req)
    assert r2.status_code == 200
    job_id_2 = r2.json()["job_id"]
    for _ in range(20):
        status = c.get(f"/api/v2/batch/{job_id_2}").json()
        if status["status"] == "completed":
            break
        time.sleep(0.05)
    assert status["status"] == "completed"
