import os

from training._common import finish, load_peft_model, run_trainer

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

from shared.configs import training as cfg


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


def train(*, resume: str = "", merge: bool = True, export_gguf: bool = False, max_samples: int | None = None) -> None:
    output_dir = cfg.sft_output
    samples = cfg.SFT_MAX_SAMPLES if max_samples is None else max_samples

    model, tokenizer = load_peft_model(cfg.SFT_BASE_MODEL)

    dataset = load_dataset("json", data_files=cfg.SFT_FILE, split="train")
    if samples and samples < len(dataset):
        dataset = dataset.shuffle(seed=3407).select(range(samples))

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
            max_seq_length=cfg.TRAIN_MAX_SEQ,
            packing=cfg.SFT_PACKING,
            per_device_train_batch_size=cfg.SFT_BATCH_SIZE,
            gradient_accumulation_steps=cfg.SFT_GRAD_ACCUM,
            warmup_steps=10,
            num_train_epochs=cfg.SFT_EPOCHS,
            learning_rate=cfg.SFT_LR,
            logging_steps=20,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=output_dir,
            report_to="none",
        ),
    )
    if cfg.SFT_RESPONSES_ONLY:
        from unsloth.chat_templates import train_on_responses_only

        trainer = train_on_responses_only(
            trainer,
            instruction_part="<start_of_turn>user\n",
            response_part="<start_of_turn>model\n",
        )
    run_trainer(trainer, resume)
    finish(model, tokenizer, output_dir, merge)

    if export_gguf:
        model.save_pretrained_gguf(
            os.path.join(output_dir, "gguf"), tokenizer, quantization_method=cfg.TRAIN_GGUF_QUANT
        )
