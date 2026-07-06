# jan-diddy-llm

LLM Persona Engine + dataset tooling for the **jan-diddy** Telegram persona bot.
The bot (`../jan-diddy-2.0`) is a passive listener; this repo turns real chat logs
into a fine-tuned persona model and serves it over HTTP.

See the full plan in `~/.claude/plans/compiled-exploring-finch.md`.

## Layout — split by phase

```
datasets/               # ALL data, one root (gitignored — real private chats)
├── dirty/             # raw Telegram exports (ChatExport_*/result.json)
├── clean/             # parsed messages, one per line, versioned (_vN.jsonl + .log)
└── finetune/          # train.jsonl, val.jsonl, clean_log.txt

shared/                 # config, logger, persona — used by every phase
parsing/                # Sprint 1  — parse exports -> fine-tune dataset  (DONE)
training/               # Sprint 1.5 — QLoRA fine-tune + GGUF export       (next)
engine/                 # Sprint 2  — FastAPI persona service
```

## Sprint 1 — dataset pipeline (done)

Put each Telegram Desktop export (the `ChatExport_*` folder containing
`result.json`) under `datasets/dirty/`. Media subfolders are ignored automatically.

```bash
poetry install
poetry run python -m parsing.run_parse   # dirty/ -> clean/ (streaming, ijson)
poetry run python -m parsing.run_build   # clean/ -> datasets/finetune/train.jsonl
```

### What the pipeline does

- **Flatten** `text` (string or `text_entities` array) into plain text.
- **Drop** service events, bot output, media-only, empty, links, `/commands`,
  and messages shorter than `MIN_MESSAGE_LEN`.
- **Reconstruct topics** from the reply graph (the export has no thread field)
  so context/response pairs never mix unrelated topic threads.
- **Build pairs**: context = preceding in-topic messages (+ the replied-to
  message), response = the current message. Dedups exports by message id.

Tunables live in `shared/config.py` (override via `.env`, see `.env.sample`):
`CONTEXT_WINDOW`, `MIN_MESSAGE_LEN`, `VAL_RATIO`, `REPLY_CHAIN_DEPTH`.
