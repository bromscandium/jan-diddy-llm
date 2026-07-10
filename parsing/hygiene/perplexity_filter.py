import json
import os

from dotenv import load_dotenv

load_dotenv()

import torch
from unsloth import FastLanguageModel

BASE_MODEL = os.environ.get("PPL_MODEL", "unsloth/gemma-3-4b-it")
IN_FILE = os.environ.get("PPL_IN", "datasets/finetune/train.jsonl")
OUT_FILE = os.environ.get("PPL_OUT", "datasets/finetune/train.ppl.jsonl")
MAX_SEQ_LENGTH = int(os.environ.get("MAX_SEQ_LENGTH", "2048"))
DROP_PCT = float(os.environ.get("PPL_DROP_PCT", "5"))


def _text(sample: dict, tokenizer) -> str:
    return tokenizer.apply_chat_template(sample["messages"], tokenize=False, add_generation_prompt=False)


def main() -> None:
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL, max_seq_length=MAX_SEQ_LENGTH, load_in_4bit=True, dtype=None
    )
    FastLanguageModel.for_inference(model)

    samples = []
    with open(IN_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))

    scored = []
    for i, s in enumerate(samples):
        text = _text(s, tokenizer)
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LENGTH).input_ids.to(model.device)
        with torch.no_grad():
            loss = model(ids, labels=ids).loss
        scored.append((float(loss), s))
        if i % 500 == 0:
            print(f"scored {i}/{len(samples)}")

    scored.sort(key=lambda x: x[0])
    cutoff = int(len(scored) * (1 - DROP_PCT / 100))
    kept = [s for _, s in scored[:cutoff]]
    dropped = len(scored) - len(kept)

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for s in kept:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"kept {len(kept)}/{len(samples)} (dropped {dropped} highest-perplexity, top {DROP_PCT}%) -> {OUT_FILE}")


if __name__ == "__main__":
    main()
