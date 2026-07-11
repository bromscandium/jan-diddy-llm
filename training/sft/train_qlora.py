import os

from dotenv import load_dotenv

load_dotenv()

from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

BASE_MODEL = os.environ.get("BASE_MODEL", "unsloth/gemma-3-4b-it")
MAX_SEQ_LENGTH = int(os.environ.get("MAX_SEQ_LENGTH", "2048"))
TRAIN_FILE = os.environ.get("TRAIN_FILE", "datasets/finetune/train.jsonl")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "training/outputs")
EPOCHS = float(os.environ.get("EPOCHS", "1"))
LORA_R = int(os.environ.get("LORA_R", "16"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "2e-4"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "2"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "4"))
GGUF_QUANT = os.environ.get("GGUF_QUANT", "q4_k_m")
MAX_SAMPLES = int(os.environ.get("MAX_SAMPLES", "0"))
PACKING = os.environ.get("PACKING", "0") == "1"
RESPONSES_ONLY = os.environ.get("RESPONSES_ONLY", "1") == "1"


def _fold_system(messages: list[dict]) -> list[dict]:
    folded: list[dict] = []
    pending_system = ""
    for m in messages:
        if m["role"] == "system":
            pending_system = m["content"]
        elif m["role"] == "user" and pending_system:
            folded.append({"role": "user", "content": f"{pending_system}\n\n{m['content']}"})
            pending_system = ""
        else:
            folded.append(m)
    return folded


def main() -> None:
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        dtype=None,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_R,
        lora_dropout=0,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    dataset = load_dataset("json", data_files=TRAIN_FILE, split="train")
    if MAX_SAMPLES and MAX_SAMPLES < len(dataset):
        dataset = dataset.shuffle(seed=3407).select(range(MAX_SAMPLES))

    def to_text(example: dict) -> dict:
        messages = _fold_system(example["messages"])
        return {"text": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)}

    dataset = dataset.map(to_text, remove_columns=dataset.column_names)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=MAX_SEQ_LENGTH,
            packing=PACKING,
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM,
            warmup_steps=10,
            num_train_epochs=EPOCHS,
            learning_rate=LEARNING_RATE,
            logging_steps=20,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=OUTPUT_DIR,
            report_to="none",
        ),
    )
    if RESPONSES_ONLY:
        from unsloth.chat_templates import train_on_responses_only

        trainer = train_on_responses_only(
            trainer,
            instruction_part="<start_of_turn>user\n",
            response_part="<start_of_turn>model\n",
        )
    resume = os.environ.get("RESUME_FROM_CHECKPOINT", "")
    if resume in ("1", "true", "auto"):
        trainer.train(resume_from_checkpoint=True)
    elif resume:
        trainer.train(resume_from_checkpoint=resume)
    else:
        trainer.train()

    model.save_pretrained(os.path.join(OUTPUT_DIR, "lora"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "lora"))

    merged_dir = os.path.join(OUTPUT_DIR, "gguf")
    if os.environ.get("MERGE_16BIT", "1") == "1":
        model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
        print(f"Merged 16-bit model saved to {merged_dir}")
        print(f"Now run:  training/export_gguf.sh  (converts -> GGUF {GGUF_QUANT})")

    if os.environ.get("EXPORT_GGUF", "0") == "1":
        model.save_pretrained_gguf(merged_dir, tokenizer, quantization_method=GGUF_QUANT)


if __name__ == "__main__":
    main()
