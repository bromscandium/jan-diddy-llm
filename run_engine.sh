#!/bin/bash
cd /home/bromscandium/Repositories/jan-diddy-llm
export PYTHONPATH=/home/bromscandium/Repositories/jan-diddy-llm
export OLLAMA_KEEP_ALIVE=1h
exec /home/bromscandium/.cache/pypoetry/virtualenvs/jan-diddy-llm-iJy-EoHQ-py3.14/bin/python -m uvicorn engine.main:app --host 0.0.0.0 --port 8000
