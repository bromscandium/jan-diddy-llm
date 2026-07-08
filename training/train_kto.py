import os

from dotenv import load_dotenv

load_dotenv()

from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import KTOConfig, KTOTrainer

BASE_MODEL = os.environ.get("KTO_BASE_MODEL", "training/outputs_v2/gguf")
MAX_SEQ_LENGTH = int(os.environ.get("MAX_SEQ_LENGTH", "2048"))
TRAIN_FILE = os.environ.get("KTO_FILE", "datasets/kto/train.jsonl")
OUTPUT_DIR = os.environ.get("KTO_OUTPUT_DIR", "training/outputs_kto")
EPOCHS = float(os.environ.get("KTO_EPOCHS", "3"))
LORA_R = int(os.environ.get("LORA_R", "16"))
LEARNING_RATE = float(os.environ.get("KTO_LR", "5e-6"))
BETA = float(os.environ.get("KTO_BETA", "0.1"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "2"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "4"))
DESIRABLE_WEIGHT = float(os.environ.get("KTO_DESIRABLE_WEIGHT", "1.5"))
UNDESIRABLE_WEIGHT = float(os.environ.get("KTO_UNDESIRABLE_WEIGHT", "1.0"))
GGUF_QUANT = os.environ.get("GGUF_QUANT", "q4_k_m")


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

    trainer = KTOTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=KTOConfig(
            max_length=MAX_SEQ_LENGTH,
            max_prompt_length=MAX_SEQ_LENGTH // 2,
            beta=BETA,
            desirable_weight=DESIRABLE_WEIGHT,
            undesirable_weight=UNDESIRABLE_WEIGHT,
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM,
            warmup_steps=5,
            num_train_epochs=EPOCHS,
            learning_rate=LEARNING_RATE,
            logging_steps=5,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=OUTPUT_DIR,
            report_to="none",
        ),
    )
    trainer.train()

    model.save_pretrained(os.path.join(OUTPUT_DIR, "lora"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "lora"))

    merged_dir = os.path.join(OUTPUT_DIR, "gguf")
    if os.environ.get("MERGE_16BIT", "1") == "1":
        model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
        print(f"Merged 16-bit model saved to {merged_dir}")
        print("Now run:  training/export_gguf.sh  (point it at outputs_kto)")


if __name__ == "__main__":
    main()
