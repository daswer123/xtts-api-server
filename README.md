<div align="center">

# XTTS API Server

**Self-hosted FastAPI server for Coqui XTTSv2 — zero-shot voice cloning in 17 languages for SillyTavern, OpenWebUI, and your own apps.**

[![PyPI](https://img.shields.io/pypi/v/xtts-api-server?style=flat-square&color=blue)](https://pypi.org/project/xtts-api-server/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue?style=flat-square)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%20%E2%80%94%202.6%2B-ee4c2c?style=flat-square)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)

**English** | [Русский](README.ru.md)

</div>

---

Drop a 7-second `.wav` sample into `speakers/` (or upload it over HTTP), point SillyTavern or any REST client at `http://localhost:8020`, and get natural cloned speech with low-latency HTTP streaming, caching, and optional Low-VRAM mode.

| | | |
|---|---|---|
| **[Quick Start](#quick-start)**<br>Up and running in 2 minutes on Python 3.10–3.12 | **[Voice API & Upload](#voice-management--api)**<br>Clone, upload, delete, and stream over HTTP | **[SillyTavern & Clients](#sillytavern-integration)**<br>Drop-in TTS provider with live previews |
| **[Docker & Multi-GPU](#docker)**<br>Pick your GPU via `.env`, persistent volumes | **[Local Streaming Mode](#local-streaming-mode)**<br>Instant playback on the host PC | **[Voice Sample Guide](#tips-for-great-voice-samples)**<br>Get clean, natural cloning on the first try |

---

## Why XTTS API Server

- **Zero-shot voice cloning in 17 languages** — English, Russian, Japanese, Chinese, Korean, Spanish, French, German, Italian, Portuguese, Polish, Turkish, Dutch, Czech, Arabic, Hungarian, and Hindi.
- **Built for SillyTavern & OpenWebUI** — exposes `/speakers`, `/tts_to_audio/`, `/tts_stream`, and `/upload_sample` out of the box with full Swagger docs at `/docs`.
- **Modern Python & PyTorch ready** — runs cleanly on Python 3.10–3.12 with `coqui-tts`, handles PyTorch 2.6+ `weights_only` checkpoints automatically, and no longer forces `PyAudio` / C compilers for standard HTTP mode.
- **Fast & VRAM-friendly** — pre-computes speaker latents on startup, supports `--use-cache` (including cached `/tts_stream`), `--lowvram` offloading to RAM between requests, custom fine-tuned XTTS models, and optional `--deepspeed`.
- **Safe by default** — HTTP requests always voice text literally (no arbitrary `.txt` file reads), and sample upload/download routes strictly block path traversal.

---

## Quick Start

> **Python 3.10, 3.11, or 3.12** is recommended. Installing `xtts-api-server` pulls CPU PyTorch by default — install the CUDA build of PyTorch for **3–5x faster** generation on NVIDIA GPUs.

### 1. Install with `pip` (Windows / Linux / macOS)

```bash
python3 -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows

# Install GPU PyTorch first (CUDA 12.1 example; pick your CUDA version at pytorch.org)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install XTTS API Server
pip install xtts-api-server
```

<details>
<summary>Want local host audio playback (<code>--streaming-mode</code>) or installing from source?</summary>

**With local streaming extras** (requires `portaudio` on Linux: `sudo apt install -y portaudio19-dev`):
```bash
pip install "xtts-api-server[stream]"
```

**From source:**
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

Drop one or more `.wav` files into `./speakers/` (there are starter samples in [`example/`](example/)), or upload them via `POST /upload_sample` after startup.

```bash
python -m xtts_api_server
```

The server starts on **`http://localhost:8020`** with interactive API docs at **`http://localhost:8020/docs`**.

> On the very first run, XTTSv2 (`v2.0.2`, ~1.9 GB) downloads automatically into `xtts_models/`. Set `COQUI_TOS_AGREED=1` for non-interactive setups.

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
| `-d`, `--device` | `cuda` | `cpu`, `cuda`, or specific GPU like `cuda:1` |
| `-sf`, `--speaker-folder` | `speakers/` | Directory with `.wav` files or multi-sample speaker folders |
| `-o`, `--output` | `output/` | Directory for generated audio and cache |
| `-mf`, `--model-folder` | `xtts_models/` | Directory for official and custom fine-tuned XTTS models |
| `-v`, `--version` | `v2.0.2` | Official tag (`v2.0.2`, `v2.0.3`, `main`) or custom folder name in `model-folder` |
| `-ms`, `--model-source` | `local` | `local` (recommended, supports `/tts_stream`), `apiManual`, or `api` |
| `-t`, `--tunnel` | `""` | Public/LAN base URL used in `/speakers` preview links |
| `--listen` | off | Bind `0.0.0.0` for LAN / Docker / remote clients |
| `--lowvram` | off | Move model to RAM between requests to save VRAM |
| `--use-cache` | off | Cache generated clips (works for both `/tts_to_audio/` and `/tts_stream`) |
| `--deepspeed` | off | Enable DeepSpeed acceleration (2–3x faster on supported CUDA setups) |
| `--streaming-mode` | off | Local host playback via RealtimeTTS (requires `[stream]` extra) |
| `--streaming-mode-improve` | off | Local playback with Stanza tokenizer (better for Chinese/Japanese/Hindi) |
| `--stream-play-sync` | off | Queue local playback sequentially without interrupting previous clip |

**Custom / fine-tuned models:** create a subfolder inside `xtts_models/` containing `config.json`, `vocab.json`, and `model.pth`, then pass `-v my_model` or call `POST /switch_model`.

---

## Voice Management & API

All endpoints are live at `http://localhost:8020/docs`.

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
# Upload a new voice sample
curl -X POST http://localhost:8020/upload_sample \
  -F "wavFile=@my_voice.wav"

# Synthesize speech to output.wav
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

> **Tip for HTTP Streaming in SillyTavern:** leave `--streaming-mode` **off** on the server and enable streaming in SillyTavern — it uses `GET /tts_stream` directly. (Note: Firefox has a known audio-streaming quirk with raw WAV streams; Chromium-based browsers work reliably.)

---

## Docker

```bash
cd docker
# Edit .env if you want a custom port, tunnel URL, or GPU_DEVICE_ID
docker compose up -d --build
```

Data is persisted in `docker/xtts-server/` (`speakers/`, `output/`, `models/`). To run on a second GPU, set `GPU_DEVICE_ID=1` in `docker/.env`.

---

## Local Streaming Mode

`--streaming-mode` and `--streaming-mode-improve` play audio **directly on the server machine's speakers** via RealtimeTTS (`pip install "xtts-api-server[stream]"`):

- Works only on the local machine running the server.
- Uses `/tts_to_audio/` (returns 1 second of silence to SillyTavern while audio plays locally).
- Does **not** work with HTTP `/tts_stream` — for browser/remote streaming, run the server *without* `--streaming-mode`.

---

## Tips for Great Voice Samples

Clean reference audio matters more than length:

- **Length:** 7–12 seconds of natural, flowing speech (avoid long silences or breathy starts/ends).
- **Format:** Mono, **22050 Hz**, 16-bit WAV (clean up background music/noise first).
- **Multi-sample speakers:** create a subfolder `speakers/my_character/` with 2–5 clean clips for stronger voice consistency.

---

## Related Projects & Credits

- Looking for a full WebUI with fine-tuning? Check out **[xtts-webui](https://github.com/daswer123/xtts-webui)** or **[AllTalk TTS](https://github.com/erew123/alltalk_tts)**.
- Thanks to **Kolja Beigel** ([RealtimeTTS](https://github.com/KoljaB/RealtimeTTS)), **erew123**, **lendot**, and community contributors.
- Security issues? See [SECURITY.md](SECURITY.md).

Licensed under the [MIT License](LICENSE).
