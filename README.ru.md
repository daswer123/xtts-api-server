<div align="center">

# XTTS API Server

**Локальный FastAPI-сервер для Coqui XTTSv2 — клонирование голоса по короткому образцу на 17 языках для SillyTavern, OpenWebUI и своих сервисов.**

[![PyPI](https://img.shields.io/pypi/v/xtts-api-server?style=flat-square&color=blue)](https://pypi.org/project/xtts-api-server/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue?style=flat-square)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%20%E2%80%94%202.6%2B-ee4c2c?style=flat-square)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)

[English](README.md) | **Русский**

</div>

---

Положи 7-секундный `.wav` в папку `speakers/` (или загрузи его прямо по HTTP), укажи в SillyTavern адрес `http://localhost:8020` — и получай живую озвучку клонированным голосом с потоковой отдачей, кэшированием и режимом экономии видеопамяти.

| | | |
|---|---|---|
| **[Быстрый старт](#быстрый-старт)**<br>Запуск за 2 минуты на Python 3.10–3.12 | **[API и загрузка голосов](#управление-голосами-и-api)**<br>Озвучка, стриминг, загрузка и удаление голосов | **[Подключение к SillyTavern](#подключение-к-sillytavern)**<br>Готовый провайдер с предпрослушиванием |
| **[Docker и выбор GPU](#docker)**<br>Настройка видеокарты через `.env` и тома | **[Локальный стриминг](#локальный-режим-стриминга)**<br>Мгновенное воспроизведение на компьютере | **[Советы по сэмплам](#как-подготовить-хороший-образец-голоса)**<br>Как получить чистый голос с первой попытки |

---

## Что умеет сервер

- **Клонирование голоса на 17 языках** — русский, английский, японский, китайский, корейский, испанский, французский, немецкий, итальянский, португальский, польский, турецкий, нидерландский, чешский, арабский, венгерский и хинди.
- **Создан для SillyTavern и OpenWebUI** — из коробки работают `/speakers`, `/tts_to_audio/`, `/tts_stream` и `/upload_sample`, а интерактивная документация открывается на `/docs`.
- **Актуальные Python и PyTorch** — работает на Python 3.10–3.12 с `coqui-tts`, автоматически совместим с `weights_only` в PyTorch 2.6+ и больше не требует `PyAudio` и компилятор C для обычного HTTP-сервера.
- **Быстро и бережно к VRAM** — заранее вычисляет латенты голосов на старте, умеет кэшировать ответы (`--use-cache`, включая `/tts_stream`), выгружать модель в ОЗУ в простое (`--lowvram`), подхватывать дообученные модели и ускоряться через `--deepspeed`.
- **Безопаснее по умолчанию** — HTTP API всегда озвучивает текст буквально (не читает произвольные `.txt`-файлы с диска), а загрузка и выдача образцов защищены от выхода за пределы каталога.

---

## Быстрый старт

> Рекомендуется **Python 3.10, 3.11 или 3.12**. По умолчанию `pip install xtts-api-server` ставит CPU-версию PyTorch — для ускорения в **3–5 раз** на видеокарте NVIDIA сначала поставь PyTorch с CUDA.

### 1. Установка через `pip` (Windows / Linux / macOS)

```bash
python3 -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows

# Сначала PyTorch с CUDA (пример для CUDA 12.1; свою версию выбери на pytorch.org)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Затем сам сервер
pip install xtts-api-server
```

<details>
<summary>Нужно локальное воспроизведение (<code>--streaming-mode</code>) или установка из исходников?</summary>

**С дополнением для локального стриминга** (на Linux потребуется `sudo apt install -y portaudio19-dev`):
```bash
pip install "xtts-api-server[stream]"
```

**Из исходников:**
```bash
git clone https://github.com/daswer123/xtts-api-server
cd xtts-api-server
python3 -m venv venv
source venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -e .
```
</details>

### 2. Добавь голос и запусти сервер

Положи `.wav`-файлы в папку `./speakers/` (примеры лежат в [`example/`](example/)) либо загрузи их через `POST /upload_sample` уже после запуска.

```bash
python -m xtts_api_server
```

Сервер поднимется на **`http://localhost:8020`**, а Swagger-документация — на **`http://localhost:8020/docs`**.

> При первом запуске модель XTTSv2 (`v2.0.2`, ~1.9 ГБ) скачается автоматически в `xtts_models/`. Для запуска без интерактивного подтверждения лицензии задай переменную `COQUI_TOS_AGREED=1`.

### Google Colab

Если нет локальной видеокарты, можно запустить сервер в [Google Colab](https://colab.research.google.com/drive/1YeXc3g5HG2jaAb1USrowXapZn9V-QFjq?usp=sharing) и подключить SillyTavern через туннель.

---

## Параметры запуска

```bash
python -m xtts_api_server [флаги]
```

| Флаг | По умолчанию | Назначение |
|---|---|---|
| `-hs`, `--host` | `localhost` | Адрес привязки (`0.0.0.0` при `--listen`) |
| `-p`, `--port` | `8020` | Порт HTTP-сервера |
| `-d`, `--device` | `cuda` | `cpu`, `cuda` или конкретная видеокарта, например `cuda:1` |
| `-sf`, `--speaker-folder` | `speakers/` | Папка с `.wav`-образцами и подпапками мульти-голосов |
| `-o`, `--output` | `output/` | Папка для выходных файлов и кэша |
| `-mf`, `--model-folder` | `xtts_models/` | Папка с официальными и дообученными моделями XTTS |
| `-v`, `--version` | `v2.0.2` | Официальная версия (`v2.0.2`, `v2.0.3`, `main`) или имя своей папки модели |
| `-ms`, `--model-source` | `local` | `local` (рекомендуется, поддерживает `/tts_stream`), `apiManual` или `api` |
| `-t`, `--tunnel` | `""` | Внешний или LAN-адрес для ссылок предпрослушивания в `/speakers` |
| `--listen` | выкл. | Слушать `0.0.0.0` для доступа по локальной сети или из Docker |
| `--lowvram` | выкл. | Выгружать модель в оперативную память между запросами |
| `--use-cache` | выкл. | Кэшировать озвучку (работает и для `/tts_to_audio/`, и для `/tts_stream`) |
| `--deepspeed` | выкл. | Ускорение через DeepSpeed (в 2–3 раза быстрее на поддерживаемой CUDA) |
| `--streaming-mode` | выкл. | Локальное воспроизведение через RealtimeTTS (нужен `[stream]`) |
| `--streaming-mode-improve` | выкл. | Локальное воспроизведение с токенизатором Stanza (лучше для китайского/японского/хинди) |
| `--stream-play-sync` | выкл. | Воспроизводить реплики строго по очереди без перебивания |

**Свои дообученные модели:** положи папку с `config.json`, `vocab.json` и `model.pth` внутрь `xtts_models/`, затем передай `-v имя_модели` или вызови `POST /switch_model`.

---

## Управление голосами и API

Полная схема доступна на `http://localhost:8020/docs`.

| Метод | Маршрут | Что делает |
|---|---|---|
| `POST` | `/tts_to_audio/` | Озвучивает текст и возвращает WAV (`text`, `speaker_wav`, `language`) |
| `GET` | `/tts_stream` | Потоковая отдача WAV по HTTP (`?text=...&speaker_wav=...&language=...`) |
| `POST` | `/tts_to_file` | Озвучивает текст и сохраняет WAV на диск (`file_name_or_path`) |
| `GET` | `/speakers_list` | Список имён доступных голосов |
| `GET` | `/speakers` | Список голосов в формате SillyTavern со ссылками `preview_url` |
| `GET` | `/speakers_list_extended` | Расширенный список голосов с флагами `can_delete` и `source` |
| `POST` | `/upload_sample` | Загрузка нового `.wav`-образца (`multipart/form-data`, поле `wavFile`) |
| `DELETE` | `/voices/{voice_id}` | Удаление загруженного `.wav`-голоса и сброс его кэша латентов |
| `GET` | `/sample/{file_name}` | Скачивание или предпрослушивание образца голоса |
| `GET` | `/languages` | Поддерживаемые языки и их коды |
| `GET` / `POST` | `/get_tts_settings` · `/set_tts_settings` | Чтение и изменение параметров генерации |
| `GET` / `POST` | `/get_models_list` · `/switch_model` | Список моделей и переключение без перезапуска |
| `GET` / `POST` | `/get_folders` · `/set_output` · `/set_speaker_folder` | Текущие и сменяемые рабочие папки |

### Примеры запросов

```bash
# Загрузить новый голос
curl -X POST http://localhost:8020/upload_sample \
  -F "wavFile=@my_voice.wav"

# Озвучить фразу в output.wav
curl -X POST http://localhost:8020/tts_to_audio/ \
  -H "Content-Type: application/json" \
  -d '{"text": "Привет от XTTS API Server!", "speaker_wav": "my_voice", "language": "ru"}' \
  --output output.wav
```

---

## Подключение к SillyTavern

1. Запусти сервер (если SillyTavern на другом устройстве или в Docker — добавь `--listen` и `-t`):
   ```bash
   python -m xtts_api_server --listen -t http://<IP-СЕРВЕРА>:8020
   ```
2. В SillyTavern открой **Extensions → TTS**, выбери провайдер **XTTSv2** и укажи **Provider Endpoint** `http://127.0.0.1:8020` (или `http://<IP-СЕРВЕРА>:8020` для доступа по сети).
3. Нажми **Reload**, чтобы подтянуть голоса из `speakers/`.

> **Совет про HTTP-стриминг в SillyTavern:** не включай `--streaming-mode` на сервере, просто включи стриминг в самом SillyTavern — он работает напрямую через `GET /tts_stream`. (В Firefox есть известная особенность с сырым WAV-потоком; в браузерах на базе Chromium всё звучит стабильно.)

---

## Docker

```bash
cd docker
# При необходимости поправь порт, TUNNEL_URL или GPU_DEVICE_ID в .env
docker compose up -d --build
```

Все данные сохраняются в `docker/xtts-server/` (`speakers/`, `output/`, `models/`). Чтобы запустить контейнер на второй видеокарте, пропиши `GPU_DEVICE_ID=1` в `docker/.env`.

---

## Локальный режим стриминга

Флаги `--streaming-mode` и `--streaming-mode-improve` проигрывают звук **напрямую на колонках того компьютера, где запущен сервер**, через RealtimeTTS (`pip install "xtts-api-server[stream]"`):

- Работает только локально на хосте сервера.
- Использует `/tts_to_audio/` (отдаёт SillyTavern 1 секунду тишины, пока речь идёт в локальные колонки).
- Несовместим с HTTP `/tts_stream` — для потоковой отдачи в браузер или на телефон запускай сервер *без* `--streaming-mode`.

---

## Как подготовить хороший образец голоса

Качество клонирования сильнее зависит от чистоты записи, чем от длины:

- **Длительность:** 7–12 секунд ровной, живой речи без длинных пауз и резких вдохов в начале и конце.
- **Формат:** моно, **22050 Гц**, 16-bit WAV, без фоновой музыки и шума.
- **Несколько образцов:** создай подпапку `speakers/имя_персонажа/` и положи туда 2–5 чистых записей одного голоса — тембр станет заметно стабильнее.

---

## Полезные ссылки и благодарности

- Нужен полноценный веб-интерфейс с дообучением моделей? Посмотри **[xtts-webui](https://github.com/daswer123/xtts-webui)** или **[AllTalk TTS](https://github.com/erew123/alltalk_tts)**.
- Спасибо **Kolja Beigel** ([RealtimeTTS](https://github.com/KoljaB/RealtimeTTS)), **erew123**, **lendot** и всем участникам сообщества.
- Нашли уязвимость? См. [SECURITY.md](SECURITY.md).

Распространяется под лицензией [MIT](LICENSE).
