# Safi

Safi is a friendly, Indonesian-speaking Telegram chatbot powered by an
OpenAI-compatible LLM (via [OpenRouter](https://openrouter.ai)). It behaves as a
warm, supportive virtual companion and also exposes a few utility "skills" such as
creating polls, generating images, and recording informal debt notes into Google
Sheets.

## Features

- **Conversational chatbot** — Replies in Bahasa Indonesia via an OpenRouter chat
  model, guided by a persona system prompt (`utils/config.py`). Keeps a rolling
  per-chat message history.
- **Persistent memory (SQLite)** — Every turn is stored. A rolling summary keeps long chats
  in context, and durable facts about users ("suka kopi") are extracted by the LLM and
  recalled by FTS5 keyword search. Per-chat persona (`/persona`), opt-out (`/memory optout`),
  and explicit facts (`/remember`). Facts are scoped per group; private-chat facts never leak into groups.
- **Tools** — The model can call `fetch_url` (articles, YouTube transcripts; SSRF-guarded),
  `recall_memory`, `web_search`, `set_reminder`, and `log_feedback`.
- **Name-triggered engagement** — In groups it replies when addressed by name (`safi`, `saf`, `fi`);
  in private chats it replies to everything.
- **Image understanding** — Reads photos (and photos in replies) and answers about them
  using an OpenRouter vision model.
- **Image generation** — Triggered by words like `gambarkan`, `gambarin`, `editin`
  (OpenRouter image-capable model).
- **Poll creation** — Generates a Telegram poll when a request contains `poll`.
- **Model switching (`/model`)** — Sends an inline-keyboard menu of cheap/popular
  OpenRouter models; tapping one switches the chat model at runtime (process-global,
  resets to the env/default model on restart).
- **Debt notes (catatan utang)** — Parses a chat request into structured debt entries
  and appends them to a per-room Google Sheet (auto-creating the sheet from a template).
- **Bounding box detection** — Draws labeled bounding boxes over an image (present but not
  currently wired into the main router).

## Commands

| command | effect |
|---|---|
| `/persona set <text>` / `show` / `reset` | per-chat persona (group admins or `ADMIN_IDS`) |
| `/remember <text>` | teach a fact about yourself (`predikat: objek` or free text) |
| `/memory show` / `optout` / `optin` / `delete <id>` | view or control what is remembered about you |
| `/forget` | delete stored facts about yourself, or about the user whose message you reply to (admin) |
| `/reminders`, `/cancel_reminder <id>` | list or cancel pending reminders |
| `/model` | switch the chat model (process-global) |
| `safi reset` | clear this chat's history and summary (facts are kept) |

## Architecture

```
main.py                     # Telegram app bootstrap + polling
└── routers/
    ├── main_router.py      # Entry dispatch for updates
    └── message_router.py   # Core routing: trigger detection + feature dispatch
memory/
└── store.py                # SQLite: messages, summary, facts (+FTS5), persona, prefs, reminders
services/
├── chatbot/
│   ├── chatbot.py          # Reply flow: context -> tool loop -> chunked reply -> background learning
│   ├── brain.py            # Context assembly, compaction, fact extraction, recall
│   ├── tools.py            # LLM tool schemas, dispatch, tool-use loop
│   ├── gemini.py           # OpenRouter (OpenAI-compatible) client: chat(), chat_message(), generate_content()
│   ├── urlreader.py        # fetch_url backend (httpx + trafilatura, OG meta, Lightpanda fallback)
│   ├── websearch.py        # SearXNG → Bing via Lightpanda → ddgs, top pages fetched
│   ├── regex.py            # "is the bot addressed?" regex
│   └── content_fetcher.py  # Downloads Telegram images (base64 / PIL)
├── embed_component/
│   ├── memory_cmds.py      # /persona /remember /forget /memory /reminders + reminder delivery job
│   ├── model_switch.py     # /model picker
│   ├── poll.py             # Poll generation (JSON prompt)
│   ├── generate_image.py   # OpenRouter image generation
│   ├── generate_bounding_box.py  # OpenRouter vision object detection + drawing
│   └── bill_note.py        # Debt parsing (JSON prompt) + Google Sheets writer
└── agents/
    └── link_reader.py      # (Disabled) Selenium screenshot of links
utils/
├── config.py               # Bot name, nicknames, system prompt, limits
├── logger.py               # Terminal logging of messages
└── intent.py               # (Legacy Discord intents; unused)
```

> Note: the LLM client module is still named `gemini.py` for import compatibility,
> but it is now a generic OpenAI-compatible client that talks to OpenRouter.

### Request flow

1. `main.py` starts a `python-telegram-bot` application in polling mode.
2. Text and photo messages are routed to `main_router.route` → `message_router.route`.
3. The message is stored in SQLite; in groups the router checks the nickname regex.
4. If engaged, it dispatches based on content:
   - contains `poll` → `poll.main`
   - contains an image trigger word → `generate_image.main`
   - contains a debt trigger phrase → `bill_note.main`
   - otherwise → `chatbot.main` (persona + summary + recalled facts + recent turns, tool loop)

## Requirements

- Python 3.10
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
| `SEARXNG_URL`, `SEARXNG_SECRET` | Private SearXNG sidecar for `web_search` (compose sets the URL) |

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
python3.10 -m venv venv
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
docker compose up -d --build
```

Compose runs the bot plus a Lightpanda headless-browser sidecar (JS-page rendering for
`fetch_url`, Bing fallback search) and a private SearXNG sidecar (config in
`searxng/settings.yml`, `SEARXNG_SECRET` in `.env`), and mounts the `safi-data` volume
at `/data` for the memory database.

The `web_search` tool tries SearXNG first, then Bing through Lightpanda, then the
`ddgs` library, and attaches the extracted text of the top 2 result pages.
DuckDuckGo is not queried directly: the host ISP DNS-blocks it and it serves
headless browsers a bot challenge.

Plain `docker run -v safi-data:/data safi:latest` also works; without the sidecars
search falls back to `ddgs` and the browser fallback is skipped.

## Tests

```bash
pytest
```

## Deployment

Deployment is automated via GitHub Actions (`.github/workflows/deploy.yml`).
On push to the `development` branch (or when a PR is closed), the workflow SSHes
into a VPS, pulls the latest `development` commit, rebuilds the Docker image, and
restarts the `project-safi` container with the `safi-data` volume.

Required repository secrets: `VPS_KEY` (SSH private key) and `VPS_IP`.

## Testing

```bash
pytest
```

(`pytest` and `pytest-cov` are included in the `dev` extras. No test suite ships
with the repository yet.)

## Author

Muhammad Nur Ichsan
