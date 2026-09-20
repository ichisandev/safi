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
- **Name-triggered engagement** — Responds when addressed by name (`safi`, `saf`, `fi`)
  and can auto-engage in configured channels via a random "gacha" mechanic.
- **Image understanding** — Reads photos (and photos in replies) and answers about them
  using an OpenRouter vision model.
- **Image generation** — Triggered by words like `gambarkan`, `gambarin`, `editin`
  (OpenRouter image-capable model).
- **Poll creation** — Generates a Telegram poll when a request contains `poll`.
- **Debt notes (catatan utang)** — Parses a chat request into structured debt entries
  and appends them to a per-room Google Sheet (auto-creating the sheet from a template).
- **Bounding box detection** — Draws labeled bounding boxes over an image (present but not
  currently wired into the main router).

## Architecture

```
main.py                     # Telegram app bootstrap + polling
└── routers/
    ├── main_router.py      # Entry dispatch for updates
    └── message_router.py   # Core routing: trigger detection + feature dispatch
services/
├── chatbot/
│   ├── chatbot.py          # Chat / image-aware replies
│   ├── memory.py           # Per-chat rolling history + counters + scheduler
│   ├── gemini.py           # OpenRouter (OpenAI-compatible) client: generate_content()
│   ├── regex.py            # Builds the "is the bot addressed?" regex
│   ├── autochat.py         # Random auto-engagement (gacha)
│   └── content_fetcher.py  # Downloads Telegram images (base64 / PIL)
├── embed_component/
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
3. The message is stored in memory and the router checks whether the bot is addressed
   (nickname regex) or should auto-engage.
4. If engaged, it dispatches based on content:
   - contains `poll` → `poll.main`
   - contains an image trigger word → `generate_image.main`
   - contains a debt trigger phrase → `bill_note.main`
   - otherwise → `chatbot.main`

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

Additional files expected at runtime (git-ignored):

- `.env` — environment variables above
- `gapi-credentials.json` — Google service account credentials (debt notes)
- `database.json` — local mapping of Telegram room IDs → Google Sheet IDs

Tunable settings in `utils/config.py`: `BOT_NAME`, `NICKNAME_LIST`,
`MAX_MESSAGES`, and `SYSTEM_INSTRUCTION` (the persona prompt). The model is chosen
via the `LLM_MODEL` / `VISION_MODEL` / `IMAGE_MODEL` env vars.

> Note: `message_router.py` references some settings (`AUTOCHAT_CHANNEL`,
> `AUTOCHAT_START_RATE`, `AUTOCHAT_PERIOD`, `AUTOCHAT_SURE_RATE`) that are not
> currently defined in `config.py`; the related code paths are guarded by
> `try/except` so they fail silently until those values are added.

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
docker build -t safi:latest .
docker run -d --name project-safi safi:latest
```

The image copies `main.py`, `.env`, `gapi-credentials.json`, `database.json`,
and the `services/`, `routers/`, and `utils/` packages into `/app`.

## Deployment

Deployment is automated via GitHub Actions (`.github/workflows/deploy.yml`).
On push to the `development` branch (or when a PR is closed), the workflow SSHes
into a VPS, pulls the latest `development` commit, rebuilds the Docker image, and
restarts the `project-safi` container.

Required repository secrets: `VPS_KEY` (SSH private key) and `VPS_IP`.

## Testing

```bash
pytest
```

(`pytest` and `pytest-cov` are included in the `dev` extras. No test suite ships
with the repository yet.)

## Author

Muhammad Nur Ichsan
