<div align="center">

# XTTS API Server

**Локальный FastAPI-сервер на базе [`xtts-core`](https://github.com/daswer123/xtts-core) — клонирование голоса на 17 языках с чистым контрактом `/api/v2/*` для XTTS Studio и 100% обратной совместимостью с SillyTavern и OpenWebUI.**

[![PyPI](https://img.shields.io/pypi/v/xtts-api-server?style=flat-square&color=blue)](https://pypi.org/project/xtts-api-server/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue?style=flat-square)](https://www.python.org/)
[![xtts-core](https://img.shields.io/badge/xtts--core-%3E%3D0.1.0-7c3aed?style=flat-square)](https://pypi.org/project/xtts-core/)
[![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)

[English](README.md) | **Русский**

</div>

---

Положи 7-секундный `.wav` в папку `speakers/` (или загрузи его по HTTP), подключи SillyTavern, OpenWebUI или XTTS Studio к `http://localhost:8020` — и получай живую озвучку с HTTP-стримингом, историей дублей, пакетной озвучкой с SSE-прогрессом, кэшем и режимом экономии видеопамяти.

| | | |
|---|---|---|
| **[Быстрый старт](#быстрый-старт)**<br>Запуск за 2 минуты на Python 3.10–3.12 | **[REST API v2 (`/api/v2/*`)](#api-v2-xtts-studio)**<br>Типизированный JSON, история, стриминг и SSE-батчи | **[Legacy API и SillyTavern](#legacy-api-sillytavern-и-openwebui)**<br>100% совместимость со всеми существующими клиентами |
| **[Docker и выбор GPU](#docker)**<br>Настройка видеокарты через `.env` и тома | **[Параметры запуска](#параметры-запуска)**<br>Бэкенд (`coqui`/`auralis`), dtype, lowvram, кэш | **[Советы по сэмплам](#как-подготовить-хороший-образец-голоса)**<br>Как получить чистый голос с первой попытки |

---

## Что нового в v1.0.0

- **Общее ML-ядро `xtts-core>=0.1.0`** — вся ML-обвязка (совместимость с PyTorch 2.6+ `weights_only`, атомарная загрузка моделей с манифестами через `ModelStore`, безопасный `VoiceRegistry`, LRU `VoiceCache` и потокобезопасный `XttsEngine`) вынесена в общий пакет `xtts-core`.
- **Чистый контракт `/api/v2/*`** — полностью совместим с `xtts-studio-ui`: `/api/v2/health`, `/api/v2/models`, `/api/v2/voices`, `/api/v2/tts/synthesize`, `/api/v2/tts/stream`, `/api/v2/history` и `/api/v2/jobs/batch` (с SSE-стримом прогресса и ZIP-выгрузкой).
- **100% обратная совместимость legacy-роутов** — все эндпоинты для SillyTavern и OpenWebUI (`/tts_to_audio/`, `/tts_stream`, `/tts_to_file`, `/speakers`, `/speakers_list`, `/speakers_list_extended`, `/upload_sample`, `/sample/*`, `/switch_model` и др.) сохранены без изменений контракта.
- **Легче и чище** — удалены дубли ML-хелперов и встроенная копия `RealtimeTTS`; HTTP-стриминг работает из коробки без `PyAudio` и компиляторов C.

---

## Быстрый старт

> Рекомендуется **Python 3.10, 3.11 или 3.12**. Для ускорения в **3–5 раз** на видеокарте NVIDIA сначала поставь PyTorch с CUDA.

### 1. Установка через `pip` (Windows / Linux / macOS)

```bash
python3 -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows

# Сначала PyTorch с CUDA (пример для CUDA 12.1; свою версию выбери на pytorch.org)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Затем сам сервер (xtts-core>=0.1.0 подтянется автоматически)
pip install xtts-api-server
```

<details>
<summary>Установка из исходников</summary>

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

Положи `.wav`-файлы в папку `./speakers/` (примеры лежат в [`example/`](example/)) либо загрузи их через `POST /api/v2/voices` или `POST /upload_sample` уже после запуска.

```bash
python -m xtts_api_server
```

Сервер поднимется на **`http://localhost:8020`**, а Swagger-документация — на **`http://localhost:8020/docs`**.

> При первом запуске модель XTTSv2 (`v2.0.2`, ~1.9 ГБ) атомарно скачается в `xtts_models/` через `xtts-core`. Для запуска без интерактивного подтверждения лицензии задай `COQUI_TOS_AGREED=1`.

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
| `-d`, `--device` | `cuda` | `auto`, `cpu`, `cuda`, `cuda:1` или `mps` |
| `--backend` | `coqui` | Бэкенд инференса `xtts-core` (`coqui` или `auralis`) |
| `--dtype` | `auto` | Точность весов (`auto`, `fp16`, `bf16`, `fp32`) |
| `-sf`, `--speaker-folder` | `speakers/` | Папка с `.wav`-образцами и подпапками мульти-голосов |
| `-o`, `--output` | `output/` | Папка для выходных файлов, истории v2, батчей и кэша |
| `-mf`, `--model-folder` | `xtts_models/` | Папка с официальными и дообученными моделями XTTS |
| `-v`, `--version` | `v2.0.2` | Официальная версия (`v2.0.2`, `v2.0.3`, `main`) или имя своей папки модели |
| `-t`, `--tunnel` | `""` | Внешний или LAN-адрес для ссылок предпрослушивания в legacy `/speakers` |
| `--listen` | выкл. | Слушать `0.0.0.0` для доступа по локальной сети или из Docker |
| `--lowvram` | выкл. | Выгружать модель в оперативную память между запросами |
| `--use-cache` | выкл. | Кэшировать озвучку (работает и для `/tts_to_audio/`, и для `/tts_stream`) |
| `--deepspeed` | выкл. | Ускорение через DeepSpeed на поддерживаемой CUDA |

**Свои дообученные модели:** положи папку с `config.json`, `vocab.json` и `model.pth` внутрь `xtts_models/`, затем передай `-v имя_модели`, вызови `POST /api/v2/models/load` или legacy `POST /switch_model`.

---

## API v2 (XTTS Studio)

Чистый типизированный JSON + SSE API, совместимый с `xtts-studio-ui`:

| Метод | Маршрут | Назначение |
|---|---|---|
| `GET` | `/api/v2/health` | Статус, версия, активная модель, GPU-телеметрия и возможности сервера |
| `GET` | `/api/v2/models` | Список официальных и дообученных моделей с размером и статусом |
| `POST` | `/api/v2/models/load` · `/api/v2/models/{id}/activate` | Горячее переключение активной модели XTTS |
| `DELETE` | `/api/v2/models/{id}` | Удаление неактивной локальной модели |
| `GET` | `/api/v2/voices` | Список голосов с длительностью, тегами и ссылкой на превью |
| `POST` | `/api/v2/voices` | Загрузка `.wav`-голоса (`multipart/form-data`: `file`, `name`, `language`) |
| `GET` | `/api/v2/voices/{id}/preview` | Прослушивание/скачивание WAV-превью голоса |
| `DELETE` | `/api/v2/voices/{id}` | Удаление загруженного `.wav`-голоса и сброс кэша латентов |
| `POST` | `/api/v2/tts/synthesize` | Синтез речи с сохранением в историю и возвратом `AudioTrack` (+ `peaks`) |
| `POST` | `/api/v2/tts/stream` | Потоковая отдача WAV по HTTP (`POST` JSON `SynthesisParams`) |
| `GET` | `/api/v2/history` (алиас `/api/v2/tts/history`) | Список сгенерированных дублей |
| `GET` | `/api/v2/history/{id}/audio` | Скачивание WAV-файла дубля |
| `DELETE` | `/api/v2/history/{id}` | Удаление дубля из истории и с диска |
| `POST` | `/api/v2/jobs/batch` (алиас `/api/v2/batch/start`) | Запуск асинхронной пакетной озвучки |
| `GET` | `/api/v2/jobs/batch/{id}/events` (алиас `/api/v2/batch/{id}/events`) | SSE-поток (`text/event-stream`) прогресса батча |

---

## Legacy API (SillyTavern и OpenWebUI)

Полная обратная совместимость с `v0.10.x`:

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
# Загрузить новый голос через v2 API
curl -X POST http://localhost:8020/api/v2/voices \
  -F "file=@my_voice.wav" -F "name=my_voice" -F "language=ru"

# Озвучить фразу через v2 API
curl -X POST http://localhost:8020/api/v2/tts/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "Привет от XTTS API Server v1.0!", "voice_id": "my_voice", "language": "auto"}'

# Legacy-озвучка для SillyTavern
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

---

## Docker

```bash
cd docker
# При необходимости поправь порт, TUNNEL_URL или GPU_DEVICE_ID в .env
docker compose up -d --build
```

Все данные сохраняются в `docker/xtts-server/` (`speakers/`, `output/`, `models/`). Чтобы запустить контейнер на второй видеокарте, пропиши `GPU_DEVICE_ID=1` в `docker/.env`.

---

## Как подготовить хороший образец голоса

Качество клонирования сильнее зависит от чистоты записи, чем от длины:

- **Длительность:** 7–12 секунд ровной, живой речи без длинных пауз и резких вдохов в начале и конце.
- **Формат:** моно, **22050 Гц**, 16-bit WAV, без фоновой музыки и шума.
- **Несколько образцов:** создай подпапку `speakers/имя_персонажа/` и положи туда 2–5 чистых записей одного голоса — тембр станет заметно стабильнее.

---

## Полезные ссылки и благодарности

- Общее ML-ядро: **[`xtts-core`](https://github.com/daswer123/xtts-core)**
- Веб-интерфейс и дообучение: **[`xtts-webui`](https://github.com/daswer123/xtts-webui)** · **[`xtts-finetune-webui`](https://github.com/daswer123/xtts-finetune-webui)**
- Нашли уязвимость? См. [SECURITY.md](SECURITY.md).

Распространяется под лицензией [MIT](LICENSE).
