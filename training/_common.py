import os

from unsloth import FastLanguageModel

from shared.configs import training as cfg
from shared.logger import logger

_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_peft_model(base: str):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base,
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
        target_modules=_TARGET_MODULES,
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    return model, tokenizer


def run_trainer(trainer, resume: str) -> None:
    if resume in ("1", "true", "auto"):
        trainer.train(resume_from_checkpoint=True)
    elif resume:
        trainer.train(resume_from_checkpoint=resume)
    else:
        trainer.train()


def finish(model, tokenizer, output_dir: str, merge: bool) -> None:
    model.save_pretrained(os.path.join(output_dir, "lora"))
    tokenizer.save_pretrained(os.path.join(output_dir, "lora"))
    if merge:
        merged_dir = os.path.join(output_dir, "gguf")
        model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
        logger.info(f"Merged 16-bit model saved to {merged_dir}")
        logger.info(f"Now run: training/scripts/export_gguf.sh (point it at {output_dir})")
