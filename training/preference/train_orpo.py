import os

from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import ORPOConfig, ORPOTrainer

from shared.configs import training as cfg
from shared.logger import logger


def train(*, resume: str = "", merge: bool = True) -> None:
    output_dir = cfg.orpo_output

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg.preference_base,
        max_seq_length=cfg.TRAIN_MAX_SEQ,
        load_in_4bit=True,
        dtype=None,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.TRAIN_LORA_R,
        lora_alpha=cfg.TRAIN_LORA_R,
        lora_dropout=0,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    dataset = load_dataset("json", data_files=cfg.ORPO_FILE, split="train")

    trainer = ORPOTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=ORPOConfig(
            max_length=cfg.TRAIN_MAX_SEQ,
            max_prompt_length=cfg.TRAIN_MAX_SEQ // 2,
            beta=cfg.ORPO_BETA,
            per_device_train_batch_size=cfg.ORPO_BATCH_SIZE,
            gradient_accumulation_steps=cfg.ORPO_GRAD_ACCUM,
            warmup_steps=5,
            num_train_epochs=cfg.ORPO_EPOCHS,
            learning_rate=cfg.ORPO_LR,
            logging_steps=5,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=output_dir,
            report_to="none",
        ),
    )
    if resume in ("1", "true", "auto"):
        trainer.train(resume_from_checkpoint=True)
    elif resume:
        trainer.train(resume_from_checkpoint=resume)
    else:
        trainer.train()

    model.save_pretrained(os.path.join(output_dir, "lora"))
    tokenizer.save_pretrained(os.path.join(output_dir, "lora"))

    merged_dir = os.path.join(output_dir, "gguf")
    if merge:
        model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
        logger.info(f"Merged 16-bit model saved to {merged_dir}")
        logger.info(f"Now run: training/scripts/export_gguf.sh (point it at {output_dir})")
