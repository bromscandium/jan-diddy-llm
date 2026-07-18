from training._common import finish, load_peft_model, run_trainer

from datasets import load_dataset
from trl import ORPOConfig, ORPOTrainer

from shared.configs import training as cfg


def train(*, resume: str = "", merge: bool = True) -> None:
    output_dir = cfg.orpo_output

    model, tokenizer = load_peft_model(cfg.preference_base)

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
    run_trainer(trainer, resume)
    finish(model, tokenizer, output_dir, merge)
