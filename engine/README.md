# engine/ — Sprint 2 (not built yet)

FastAPI Persona Engine: `POST /v1/generate-reply` takes recent chat messages and
returns one short in-character reply. Backend-agnostic (`MODEL_BACKEND`):
Ollama (serving the fine-tuned GGUF) with a Gemini fallback. Deploys to Railway.
