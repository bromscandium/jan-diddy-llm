import json

import torch
from unsloth import FastLanguageModel

from shared.configs import parsing
from shared.logger import logger

BASE_MODEL = parsing.PPL_MODEL
IN_FILE = parsing.PPL_IN
OUT_FILE = parsing.PPL_OUT
MAX_SEQ_LENGTH = parsing.MAX_SEQ_LENGTH
DROP_PCT = parsing.PPL_DROP_PCT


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
        toks = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LENGTH)
        ids = toks.input_ids.to(model.device)
        with torch.no_grad():
            loss = model(ids, labels=ids).loss
        scored.append((float(loss), s))
        if i % 500 == 0:
            logger.info(f"scored {i}/{len(samples)}")

    scored.sort(key=lambda x: x[0])
    cutoff = int(len(scored) * (1 - DROP_PCT / 100))
    kept = [s for _, s in scored[:cutoff]]
    dropped = len(scored) - len(kept)

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for s in kept:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    logger.info(
        f"kept {len(kept)}/{len(samples)} (dropped {dropped} highest-perplexity, top {DROP_PCT}%) -> {OUT_FILE}"
    )


if __name__ == "__main__":
    main()
