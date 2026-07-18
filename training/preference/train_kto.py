from training._common import finish, load_peft_model, run_trainer

from datasets import load_dataset
from trl import KTOConfig, KTOTrainer

from shared.configs import training as cfg


def train(*, resume: str = "", merge: bool = True) -> None:
    output_dir = cfg.kto_output

    model, tokenizer = load_peft_model(cfg.preference_base)

    dataset = load_dataset("json", data_files=cfg.KTO_FILE, split="train")

    trainer = KTOTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=KTOConfig(
            max_length=cfg.TRAIN_MAX_SEQ,
            max_prompt_length=cfg.TRAIN_MAX_SEQ // 2,
            beta=cfg.KTO_BETA,
            desirable_weight=cfg.KTO_DESIRABLE_WEIGHT,
            undesirable_weight=cfg.KTO_UNDESIRABLE_WEIGHT,
            per_device_train_batch_size=cfg.KTO_BATCH_SIZE,
            gradient_accumulation_steps=cfg.KTO_GRAD_ACCUM,
            warmup_steps=5,
            num_train_epochs=cfg.KTO_EPOCHS,
            learning_rate=cfg.KTO_LR,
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
