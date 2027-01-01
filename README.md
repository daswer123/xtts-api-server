<div align="center">

# XTTS API Server

**Self-hosted FastAPI server powered by [`xtts-core`](https://github.com/daswer123/xtts-core) — zero-shot voice cloning in 17 languages with a clean `/api/v2/*` contract for XTTS Studio and 100% legacy compatibility for SillyTavern & OpenWebUI.**

[![PyPI](https://img.shields.io/pypi/v/xtts-api-server?style=flat-square&color=blue)](https://pypi.org/project/xtts-api-server/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue?style=flat-square)](https://www.python.org/)
[![xtts-core](https://img.shields.io/badge/xtts--core-%3E%3D0.1.0-7c3aed?style=flat-square)](https://pypi.org/project/xtts-core/)
[![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)

**English** | [Русский](README.ru.md)

</div>

---

Drop a 7-second `.wav` sample into `speakers/` (or upload it over HTTP), point SillyTavern, OpenWebUI, or XTTS Studio at `http://localhost:8020`, and get natural cloned speech with low-latency HTTP streaming, history, batch jobs with SSE progress, caching, and Low-VRAM offloading.

| | | |
|---|---|---|
| **[Quick Start](#quick-start)**<br>Up and running in 2 minutes on Python 3.10–3.12 | **[REST API v2 (`/api/v2/*`)](#api-v2-xtts-studio)**<br>Typed JSON, history, streaming & SSE batch jobs | **[Legacy API & SillyTavern](#legacy-api-sillytavern--openwebui)**<br>100% drop-in compatibility for existing clients |
| **[Docker & Multi-GPU](#docker)**<br>Pick your GPU via `.env`, persistent volumes | **[CLI Options](#cli-options)**<br>Backend (`coqui`/`auralis`), dtype, lowvram, cache | **[Voice Sample Guide](#tips-for-great-voice-samples)**<br>Get clean, natural cloning on the first try |

---

## What's New in v1.0.0

- **Powered by `xtts-core>=0.1.0`** — all ML lifecycle logic (PyTorch 2.6+ `weights_only` compatibility, atomic Hugging Face downloads & manifests via `ModelStore`, path-safe `VoiceRegistry`, LRU `VoiceCache`, and thread-safe `XttsEngine`) now lives in the shared `xtts-core` package.
- **Clean `/api/v2/*` REST & SSE API** — built to match `xtts-studio-ui` out of the box: `/api/v2/health`, `/api/v2/models`, `/api/v2/voices`, `/api/v2/tts/synthesize`, `/api/v2/tts/stream`, `/api/v2/history`, and `/api/v2/jobs/batch` (+ SSE progress streams & ZIP exports).
- **100% Legacy Compatibility** — every SillyTavern / OpenWebUI endpoint (`/tts_to_audio/`, `/tts_stream`, `/tts_to_file`, `/speakers`, `/speakers_list`, `/speakers_list_extended`, `/upload_sample`, `/sample/*`, `/switch_model`, etc.) keeps its exact request/response contract.
- **Lighter, cleaner footprint** — removed duplicated ML helpers and the bundled `RealtimeTTS` host-playback copy; low-latency HTTP streaming works out of the box without `PyAudio` or C compilers.

---

## Quick Start

> **Python 3.10, 3.11, or 3.12** is recommended. Install the CUDA build of PyTorch first for **3–5x faster** generation on NVIDIA GPUs.

### 1. Install with `pip` (Windows / Linux / macOS)

```bash
python3 -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows

# Install GPU PyTorch first (CUDA 12.1 example; pick your CUDA version at pytorch.org)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install XTTS API Server (pulls xtts-core>=0.1.0 automatically)
pip install xtts-api-server
```

<details>
<summary>Installing from source</summary>

```bash
git clone https://github.com/daswer123/xtts-api-server
cd xtts-api-server
python3 -m venv venv
source venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -e .
```
</details>

### 2. Add a voice sample & start the server

Drop one or more `.wav` files into `./speakers/` (starter samples are in [`example/`](example/)), or upload them via `POST /api/v2/voices` / `POST /upload_sample` after startup.

```bash
python -m xtts_api_server
```

The server starts on **`http://localhost:8020`** with interactive OpenAPI docs at **`http://localhost:8020/docs`**.

> On the very first run, XTTSv2 (`v2.0.2`, ~1.9 GB) downloads atomically into `xtts_models/` via `xtts-core`. Set `COQUI_TOS_AGREED=1` for non-interactive setups.

### Google Colab

No local GPU? Run XTTS API Server in [Google Colab](https://colab.research.google.com/drive/1YeXc3g5HG2jaAb1USrowXapZn9V-QFjq?usp=sharing) and connect SillyTavern via tunnel.

---

## CLI Options

```bash
python -m xtts_api_server [options]
```

| Flag | Default | What it does |
|---|---|---|
| `-hs`, `--host` | `localhost` | Bind address (`0.0.0.0` with `--listen`) |
| `-p`, `--port` | `8020` | HTTP port |
| `-d`, `--device` | `cuda` | `auto`, `cpu`, `cuda`, `cuda:1`, or `mps` |
| `--backend` | `coqui` | `xtts-core` inference backend (`coqui` or `auralis`) |
| `--dtype` | `auto` | Precision dtype (`auto`, `fp16`, `bf16`, `fp32`) |
| `-sf`, `--speaker-folder` | `speakers/` | Directory with `.wav` files or multi-sample speaker folders |
| `-o`, `--output` | `output/` | Directory for generated audio, v2 history, batch exports, and cache |
| `-mf`, `--model-folder` | `xtts_models/` | Directory for official and custom fine-tuned XTTS models |
| `-v`, `--version` | `v2.0.2` | Official tag (`v2.0.2`, `v2.0.3`, `main`) or custom folder name in `model-folder` |
| `-t`, `--tunnel` | `""` | Public/LAN base URL used in legacy `/speakers` preview links |
| `--listen` | off | Bind `0.0.0.0` for LAN / Docker / remote clients |
| `--lowvram` | off | Offload model to CPU RAM between requests to save VRAM |
| `--use-cache` | off | Cache generated clips (works for both `/tts_to_audio/` and `/tts_stream`) |
| `--deepspeed` | off | Enable DeepSpeed acceleration on supported CUDA setups |

**Custom / fine-tuned models:** create a subfolder inside `xtts_models/` containing `config.json`, `vocab.json`, and `model.pth`, then pass `-v my_model`, call `POST /api/v2/models/load`, or call legacy `POST /switch_model`.

---

## API v2 (XTTS Studio)

Clean typed JSON + SSE endpoints compatible with `xtts-studio-ui`:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/v2/health` | Server status, version, active model, GPU telemetry, and capabilities |
| `GET` | `/api/v2/models` | List official & fine-tuned models with size, languages, and active flag |
| `POST` | `/api/v2/models/load` · `/api/v2/models/{id}/activate` | Hot-swap active XTTS model |
| `DELETE` | `/api/v2/models/{id}` | Remove an inactive local model directory |
| `GET` | `/api/v2/voices` | List voices with duration, kind, tags, and preview URL |
| `POST` | `/api/v2/voices` | Upload a `.wav` sample (`multipart/form-data`: `file`, `name`, `language`) |
| `GET` | `/api/v2/voices/{id}/preview` | Stream/download voice preview WAV |
| `DELETE` | `/api/v2/voices/{id}` | Delete uploaded flat `.wav` voice and invalidate latent cache |
| `POST` | `/api/v2/tts/synthesize` | Synthesize speech, save to history, and return `AudioTrack` with waveform `peaks` |
| `POST` | `/api/v2/tts/stream` | Stream WAV audio chunks over HTTP (`POST` JSON `SynthesisParams`) |
| `GET` | `/api/v2/history` (alias `/api/v2/tts/history`) | List synthesized tracks |
| `GET` | `/api/v2/history/{id}/audio` | Download WAV audio for a history track |
| `DELETE` | `/api/v2/history/{id}` | Delete a history track and its WAV file |
| `POST` | `/api/v2/jobs/batch` (alias `/api/v2/batch/start`) | Start an async batch synthesis job |
| `GET` | `/api/v2/jobs/batch/{id}/events` (alias `/api/v2/batch/{id}/events`) | Subscribe to live SSE (`text/event-stream`) batch job updates |

---

## Legacy API (SillyTavern & OpenWebUI)

100% backwards-compatible routes preserved from `v0.10.x`:

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/tts_to_audio/` | Synthesize text and return WAV bytes (`text`, `speaker_wav`, `language`) |
| `GET` | `/tts_stream` | Stream WAV audio chunks over HTTP (`?text=...&speaker_wav=...&language=...`) |
| `POST` | `/tts_to_file` | Synthesize and save WAV on disk (`file_name_or_path`) |
| `GET` | `/speakers_list` | List available speaker names |
| `GET` | `/speakers` | SillyTavern-formatted speaker list with `preview_url` |
| `GET` | `/speakers_list_extended` | Detailed speaker list with `can_delete` and `source` |
| `POST` | `/upload_sample` | Upload a `.wav` voice sample (`multipart/form-data`, field `wavFile`) |
| `DELETE` | `/voices/{voice_id}` | Delete an uploaded flat `.wav` speaker and clear its latent cache |
| `GET` | `/sample/{file_name}` | Download/preview a speaker WAV file |
| `GET` | `/languages` | Supported language names and codes |
| `GET` / `POST` | `/get_tts_settings` · `/set_tts_settings` | Read or update temperature, speed, top_p, top_k, chunk size |
| `GET` / `POST` | `/get_models_list` · `/switch_model` | List and hot-swap XTTS models |
| `GET` / `POST` | `/get_folders` · `/set_output` · `/set_speaker_folder` | Inspect or switch working directories |

### Quick `curl` examples

```bash
# Upload a voice sample via v2 API
curl -X POST http://localhost:8020/api/v2/voices \
  -F "file=@my_voice.wav" -F "name=my_voice" -F "language=en"

# Synthesize via v2 API
curl -X POST http://localhost:8020/api/v2/tts/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello from XTTS API Server v1.0!", "voice_id": "my_voice", "language": "auto"}'

# Legacy SillyTavern synthesis
curl -X POST http://localhost:8020/tts_to_audio/ \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello from XTTS API Server!", "speaker_wav": "my_voice", "language": "en"}' \
  --output output.wav
```

---

## SillyTavern Integration

1. Start the server (add `--listen` if SillyTavern runs on another machine or in Docker):
   ```bash
   python -m xtts_api_server --listen -t http://<YOUR-LAN-IP>:8020
   ```
2. In SillyTavern open **Extensions → TTS**, choose **XTTSv2** as provider, and set **Provider Endpoint** to `http://127.0.0.1:8020` (or `http://<YOUR-LAN-IP>:8020` from another device).
3. Click **Reload** to pull your voices from `speakers/`.

---

## Docker

```bash
cd docker
# Edit .env if you want a custom port, tunnel URL, or GPU_DEVICE_ID
docker compose up -d --build
```

Data is persisted in `docker/xtts-server/` (`speakers/`, `output/`, `models/`). To run on a second GPU, set `GPU_DEVICE_ID=1` in `docker/.env`.

---

## Tips for Great Voice Samples

Clean reference audio matters more than length:

- **Length:** 7–12 seconds of natural, flowing speech (avoid long silences or breathy starts/ends).
- **Format:** Mono, **22050 Hz**, 16-bit WAV (clean up background music/noise first).
- **Multi-sample speakers:** create a subfolder `speakers/my_character/` with 2–5 clean clips for stronger voice consistency.

---

## Related Projects & Credits

- Shared ML core: **[`xtts-core`](https://github.com/daswer123/xtts-core)**
- Full WebUI & fine-tuning: **[`xtts-webui`](https://github.com/daswer123/xtts-webui)** · **[`xtts-finetune-webui`](https://github.com/daswer123/xtts-finetune-webui)**
- Security issues? See [SECURITY.md](SECURITY.md).

Licensed under the [MIT License](LICENSE).
