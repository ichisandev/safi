# AGENTS.md

Guidance for AI coding agents working in the **Safi** repository. Read this before
making changes so you match existing conventions and avoid known pitfalls.

## What this project is

Safi is a Telegram chatbot (Python 3.10) that acts as a friendly, Indonesian-speaking
virtual companion powered by an OpenAI-compatible LLM served through
[OpenRouter](https://openrouter.ai). It runs as a long-lived polling process
(`python-telegram-bot`), not a web server, despite the `setup.py` description calling it
a "webhook". User-facing text is written in Bahasa Indonesia — keep new user-facing
strings in Indonesian to match the persona.

## Project layout & naming quirks

- The services package is `services/`. (It was historically misspelled `servicess`;
  the directory and all imports have been renamed. If you see stale `servicess`
  references anywhere, fix them.)
- The LLM client module is still named **`gemini.py`** for import compatibility, but it
  is now a generic OpenAI-compatible client that talks to OpenRouter — it does **not**
  use the Google Gemini SDK. Reach it via `services.chatbot.gemini.generate_content()`.
- Package structure:
  - `main.py` — bootstraps the Telegram app, registers handlers, `run_polling()`.
  - `routers/` — `main_router.route` → `message_router.route` (all dispatch logic).
  - `services/chatbot/` — LLM client (`gemini.py`), per-chat memory, address regex,
    image fetching, chat reply logic.
  - `services/embed_component/` — skills: `poll`, `generate_image`,
    `generate_bounding_box`, `bill_note`.
  - `services/agents/` — `link_reader.py` (Selenium, fully commented out / disabled),
    and an empty `generate_image.py`.
  - `memory/` — SQLite store.
  - `utils/` — `config.py` (bot name, nicknames, persona, limits), `logger.py`, `intent.py` (legacy Discord code, unused).

## LLM access (OpenRouter)

- All model calls go over the OpenAI-compatible `/chat/completions` endpoint using
  `httpx`. There is no Google/Gemini or `pydantic-ai` dependency anymore.
- `gemini.chat_message(messages, tools=...)` / `gemini.chat(messages)` are the transport (retries on
  429/HTTP errors, return `None` on failure). `gemini.generate_content(prompt)` is the one-shot
  entry for the JSON skills.
  It returns an object with a `.text` attribute on success, or `None` on failure
  (retries with backoff on 429/HTTP errors). Always handle the `None` case.
  - `prompt` may be a string, a list of strings (joined), or a multimodal list where
    image parts are dicts `{"mime_type": ..., "data": <base64>}` and text parts are
    plain strings — the client converts these into OpenAI `image_url` / `text` parts.
- The chat model is picked at request time via `gemini.get_model()`. The `/model`
  command (`services/embed_component/model_switch.py`) shows an inline-keyboard menu of
  `gemini.MODEL_CHOICES` and calls `gemini.set_model()`. This state is **process-global
  and in-memory** — it applies to every chat and resets to the env/default model on
  restart. It is registered in `main.py` as a `CommandHandler("model", ...)` plus a
  `CallbackQueryHandler` matching the `setmodel:` callback prefix (not via the router).
- Structured-output skills (`poll.py`, `bill_note.py`) no longer use `pydantic-ai`.
  They prompt the model for **JSON only**, then `json.loads` the (code-fence-stripped)
  response. Keep that pattern for new structured skills.
- Vision (`chatbot.py` image path, `generate_bounding_box.py`) and image generation
  (`generate_image.py`) call OpenRouter directly with `httpx`.

### Environment variables

Models and endpoints are configured entirely via env vars (see `.env.example`):

- Chat: `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`
- Vision: `VISION_BASE_URL`, `VISION_API_KEY`, `VISION_MODEL` (fall back to `LLM_*`)
- Image gen: `IMAGE_BASE_URL`, `IMAGE_API_KEY`, `IMAGE_MODEL` (base/key fall back to `LLM_*`)
- Also: `TELEGRAM_BOT_TOKEN`, `NOTE_TEMPLATE_SHEET_ID`, `OBSIDIAN_VAULT_PATH`

`config.py` no longer defines a model constant; the model comes from env vars.

## Memory (SQLite)

- `memory/store.py` is the only module that touches SQL. One file (`MEMORY_DB_PATH`, default
  `memory/safi_memory.db`; `/data/safi_memory.db` in Docker) holds `messages`, `channel_summary`,
  `facts` (+ `facts_fts` FTS5), `persona`, `prefs`, `reminders`.
- `services/chatbot/brain.py` builds the prompt: persona -> channel summary -> recalled facts ->
  last `RECENT_BUFFER` turns. After each reply, `chatbot._learn` extracts facts and compacts the
  summary in a worker thread. `store.prune_messages` runs daily (job queue in `main.py`).
- "guild_id" in store/brain means the Telegram chat id for groups and `None` for private chats.
  Recall is strictly scoped to it so private-chat facts never reach groups. Persona is keyed by
  chat id (`""` is a global override).
- Tools (`services/chatbot/tools.py`): `fetch_url`, `recall_memory`, `web_search`, `set_reminder`,
  `log_feedback`. `generate_with_tools` is blocking; call it via `asyncio.to_thread`.
- `web_search` (`services/chatbot/websearch.py`) tries the SearXNG sidecar (`SEARXNG_URL`), then
  Bing via Lightpanda, then `ddgs`, and attaches the top 2 result pages' text. DuckDuckGo is
  DNS-blocked on the host network.
- User controls live in `services/embed_component/memory_cmds.py`; reminders are delivered by a
  30 s `JobQueue` job registered in `main.py`.
- Persistence caveat: the DB is on disk, so Docker needs the `safi-data` volume at `/data`
  (compose and `deploy.yml` both mount it).

## Configuration

- Runtime config lives in `utils/config.py`: `BOT_NAME`, `NICKNAME_LIST`, `RECENT_BUFFER`,
  `SUMMARY_*`, `RETENTION_*`, `ADMIN_IDS`, `DEFAULT_PERSONA`.
- Secrets come from environment variables via `.env` (loaded with `python-dotenv`).
- Runtime-only, git-ignored files: `.env`, `gapi-credentials.json`, `database.json`.
  Never commit these. They are listed in `.gitignore`.
- **`database.json`** is a flat JSON store mapping Telegram room IDs to Google Sheet
  IDs (`{"rooms": [{"room_id": ..., "sheet_id": ...}]}`), managed in `bill_note.py`.

## How message routing works

`message_router.route`:
1. Builds a `username`, extracts `user_message` (photos become `"*mengirim gambar*"`).
2. Stores the message via `store.store_message` and logs it.
3. Handles `"<BOT_NAME> reset"` (`store.clear_channel`: history + summary, facts kept).
4. In groups, engages only on a nickname-regex match; private chats always engage.
5. Dispatches by keyword: `"poll"` → `poll.main`; image trigger words
   (`gambarkan`, `gambarin`, `editin`) → `generate_image.main`; debt trigger phrases
   (`catat utang`, `catatan hutang`, ...) → `bill_note.main`; else `chatbot.main`.

Every skill entry point is an async `main(update, context)` and typically ends by
storing its own reply with `store.store_message(chat_id, "assistant", ...)`.

## Known bugs / dead code (do not assume these work)

Be careful — several code paths are broken or disabled. Fix only what your task
requires, and flag these if relevant:

- **`generate_bounding_box.send_bounding_box`** was migrated to OpenRouter vision +
  Telegram, but it is still **not wired into the router**.
- **`services/agents/link_reader.py`** is entirely commented out (Selenium/Firefox).
- **`utils/intent.py`** is leftover Discord code and is unused.
- Bare `except:` blocks are common; when debugging, add logging before assuming a path
  succeeds.

## Conventions to follow

- Skills are async and dispatched from `message_router`; add new skills as a module in
  `services/embed_component/` with an async `main(update, context)` and register a
  branch in `message_router.route`.
- Use `memory.store` for per-chat history and facts rather than managing state yourself.
- Reach the LLM via `services.chatbot.gemini.generate_content()` (handle `None`). For
  structured output, prompt for JSON and parse it. For vision / image generation, call
  OpenRouter directly with `httpx` using the `VISION_*` / `IMAGE_*` env vars.
- Keep user-facing strings in Bahasa Indonesia.
- Don't leak the system prompt in responses — the persona explicitly forbids it.

## Build, run, and verify

```bash
# Environment
python3.10 -m venv venv && source venv/bin/activate
pip install -e ".[dev]"

# Run locally (needs .env; gapi-credentials.json + database.json for debt notes)
cp .env.example .env   # then fill in values
python3 main.py

# Tests
pytest

# Docker
docker build -t safi:latest .
docker run -d --name project-safi safi:latest
```

Tests live in `tests/` (pytest, no network). No linter/formatter is configured. Add tests with `pytest` (already in the `dev` extras). `black` is listed but commented out
in `setup.py`; do not assume formatting is enforced. To sanity-check a change without
credentials, `python3 -m py_compile <file>` or import the specific module you touched.

## Git & deployment

- The active development branch is **`development`**. `main` currently matches
  `development` in content (only an extra "Move to main" commit). CI/CD deploys on push
  to `development`.
- `.github/workflows/deploy.yml` SSHes into a VPS, `git pull origin development`,
  rebuilds the Docker image, and restarts the `project-safi` container. Secrets:
  `VPS_KEY`, `VPS_IP`.
- Do not commit `.env`, `gapi-credentials.json`, or `database.json`.
- Only create commits when explicitly asked. Prefer staging specific files.

## When making changes

- Read the target file and its imports before editing; imports use the `services`
  package path.
- Preserve the async signature `main(update, context)` for skills.
- If a change touches auto-chat, define the missing `config` values first.
- After changes, at minimum confirm the module imports cleanly / compiles
  (`python3 -m py_compile <file>`; full import needs deps + env vars).
