# Safi

Safi is a friendly, Indonesian-speaking Telegram chatbot powered by an
OpenAI-compatible LLM (via [OpenRouter](https://openrouter.ai)). It behaves as a
warm, supportive virtual companion and also exposes a few utility "skills" such as
creating polls, generating images, and recording informal debt notes into Google
Sheets.

## Features

- **Chat** in Bahasa Indonesia through any OpenAI-compatible endpoint (OpenRouter by default), with a persona system prompt (`utils/config.py`).
- **Persistent memory (SQLite)**: every turn is stored, a rolling summary keeps long chats in context, and durable facts are extracted by the LLM and recalled with FTS5 search. Facts are scoped per group; private-chat facts are not shown in groups. Optional embeddings via `EMBEDDING_MODEL`.
- **Tool calling.** Tool schemas live in `services/chatbot/tools.py`: `fetch_url`, `web_search`, `deep_research`, `recall_memory`, `search_history`, `set_reminder`, `schedule_task`, `manage_scheduled_tasks`, `manage_persona`, `create_poll`, `generate_image`, `inspect_image`, `inspect_video`, `analyze_youtube`, `calculate`, `convert_units`, `world_clock`, `run_python_sandbox`, `export_file`, `delete_my_message`, `log_feedback`.
- **Name-triggered engagement.** In groups it replies when addressed by name (`safi`, `saf`, `fi`); in private chats it replies to everything.
- **Media.** Photo understanding, video frame inspection, and audio transcription (needs a Whisper-compatible `AUDIO_*` endpoint).
- **Image generation and polls** by keyword (`gambarkan`, `gambarin`, `editin`, `poll`) or by tool call.
- **Debt notes (catatan utang).** Parses a chat request into debt entries and appends them to a per-room Google Sheet created from a template (`services/embed_component/bill_note.py`).
- **Model switching** with `/model`: an inline keyboard picks the chat model at runtime; the choice is persisted and loaded on start.

## Commands

Registered in `main.py`; behavior is in `services/embed_component/memory_cmds.py`.

`/start`, `/model`, `/persona`, `/remember`, `/forget`, `/memory`, `/reminders`, `/cancel_reminder`, `/tldr`, `/timezone`, `/channel`, `/nickname`, `/briefing`, `/birthday`, `/lore`, `/feedback`, `/stats`, `/tasks`.

Persona and forget-for-others are limited to group admins or `ADMIN_IDS`.

## Layout

```
main.py                      Telegram app bootstrap, command handlers, polling
routers/                     Update dispatch and trigger detection
memory/store.py              SQLite store: messages, summary, facts (FTS5), persona, prefs, reminders
services/chatbot/            Reply flow, context/brain, tools, OpenRouter client (gemini.py), search, media, video
services/embed_component/    Slash commands, polls, image generation, bounding boxes, debt notes
services/agents/             Image and link-reader helpers
utils/                       Config, logging, metrics
searxng/settings.yml         SearXNG sidecar config
tests/                       pytest suite
```

`services/chatbot/gemini.py` keeps its old name for import compatibility. It is a generic OpenAI-compatible client.

## Requirements

- Python 3.10+ (the Docker image uses 3.12)
- An OpenRouter API key (or any OpenAI-compatible endpoint)
- (For debt notes) A Google Cloud service account with Sheets + Drive access

## Configuration

Runtime configuration is read from environment variables (via `.env`) and
`utils/config.py`. See `.env.example` for a template.

Environment variables:

| Variable                 | Purpose                                                        |
| ------------------------ | -------------------------------------------------------------- |
| `TELEGRAM_BOT_TOKEN`     | Telegram bot token used for polling                            |
| `LLM_BASE_URL`           | Chat model base URL (default `https://openrouter.ai/api/v1`)   |
| `LLM_API_KEY`            | OpenRouter API key for the chat model                          |
| `LLM_MODEL`              | Chat model id (e.g. `google/gemini-2.0-flash-exp:free`)        |
| `VISION_BASE_URL`        | Vision model base URL (falls back to `LLM_BASE_URL`)           |
| `VISION_API_KEY`         | Vision model API key (falls back to `LLM_API_KEY`)             |
| `VISION_MODEL`           | Vision model id (falls back to `LLM_MODEL`)                    |
| `IMAGE_BASE_URL`         | Image-gen base URL (falls back to `LLM_BASE_URL`)              |
| `IMAGE_API_KEY`          | Image-gen API key (falls back to `LLM_API_KEY`)                |
| `IMAGE_MODEL`            | Image-gen model id (e.g. `google/gemini-2.5-flash-image`)      |
| `NOTE_TEMPLATE_SHEET_ID` | Google Sheet ID used as the debt-note template                 |
| `MEMORY_DB_PATH`         | SQLite file (default `memory/safi_memory.db`)                  |
| `ADMIN_IDS`              | Comma-separated Telegram user IDs with admin rights            |
| `ENABLE_BROWSER`, `LIGHTPANDA_CDP` | JS-page rendering via a Lightpanda sidecar (optional) |
| `SEARXNG_URL`, `SEARXNG_SECRET` | Private SearXNG sidecar for `web_search`; the secret is required by the `standalone` profile |
| `AUDIO_BASE_URL`, `AUDIO_API_KEY`, `AUDIO_MODEL` | Whisper-compatible transcription endpoint (compose defaults to `unmei-whisper`) |
| `VIDEO_*` | Video inspection limits and model (`VIDEO_MODEL`, `VIDEO_NATIVE`, `VIDEO_MAX_FRAMES`, ...) |
| `EMBEDDING_MODEL` | Enables embedding-based recall when set |
| `ENABLE_PYTHON_SANDBOX` | `0` disables the `run_python_sandbox` tool (default on) |
| `LLM_FAST_MODEL`, `LLM_FALLBACK_MODEL`, `LLM_STREAM`, `PASSIVE_FACT_EXTRACTION` | Optional tuning, see `.env.example` |
| `FEEDBACK_PATH`, `LOG_LEVEL` | Feedback log file; log verbosity |

Additional files expected at runtime (git-ignored):

- `.env` — environment variables above
- `gapi-credentials.json` — Google service account credentials (debt notes)
- `database.json` — local mapping of Telegram room IDs → Google Sheet IDs
- `*.db` — the SQLite memory database

> Persistence: memory lives in one SQLite file. Under Docker it sits on the `safi-data`
> volume at `/data`; without a volume it is lost on every redeploy.

Tunable settings in `utils/config.py`: `BOT_NAME`, `NICKNAME_LIST`, `RECENT_BUFFER`,
`SUMMARY_THRESHOLD`, `SUMMARY_BATCH`, `RETENTION_*`, and `DEFAULT_PERSONA`. The model is
chosen via the `LLM_MODEL` / `VISION_MODEL` / `IMAGE_MODEL` env vars.

## Installation

```bash
# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install the package (and dev extras for testing)
pip install --upgrade pip
pip install -e ".[dev]"
```

## Running

```bash
# Copy the env template and fill it in
cp .env.example .env

# Ensure gapi-credentials.json (optional) and database.json exist for debt notes
python3 main.py
```

Send a message to your bot on Telegram. Address it by name, e.g.:

```
safi apa kabar?
safi gambarkan kucing astronot
safi buatkan poll makan siang
safi catat utang ...
```

## Docker

```bash
cp .env.example .env            # then fill it in
[ -f database.json ] || echo '{"rooms": []}' > database.json
docker network create homelab-ai-net   # once, if it does not exist
docker compose up -d --build
```

By default the `safi` service joins the external `homelab-ai-net` network and expects the sidecars `unmei-lightpanda`, `unmei-searxng` and `unmei-whisper` from the sibling Unmei-chan stack. Without them, start local Lightpanda and SearXNG sidecars with the `standalone` profile (set `SEARXNG_SECRET` in `.env`, and point `LIGHTPANDA_CDP` / `SEARXNG_URL` at `safi-lightpanda` / `safi-searxng`):

```bash
docker compose --profile standalone up -d --build
```

The `safi-data` volume at `/data` holds the memory database. `web_search` tries SearXNG, then Bing through Lightpanda, then the `ddgs` library, and attaches the text of the top result pages. To use debt notes, uncomment the `gapi-credentials.json` mount in `docker-compose.yml`.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## Deployment

`.github/workflows/deploy.yml` runs on pushes to `development` and when a pull request is closed. It SSHes into a VPS, rebuilds the image, and restarts the `project-safi` container with the `safi-data` volume. It needs the repository secrets `VPS_KEY` and `VPS_IP`.

## License

[MIT](LICENSE). Copyright (c) 2026 Muhammad Nur Ichsan.
