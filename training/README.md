# training/ — Sprint 1.5 (not built yet)

Local QLoRA fine-tune of **Gemma 4 E4B** on the RTX 5060, then export to GGUF.

Input:  `datasets/finetune/train.jsonl` (+ `val.jsonl`)
Output: a GGUF model file for the engine (Ollama).

Planned files: `train_qlora.py`, `export_gguf.sh`, `Modelfile`.
Heavy GPU deps (`unsloth`, `torch+CUDA`, `trl`, `peft`, `bitsandbytes`) go in a
separate Poetry group so they never land in the serving image.
