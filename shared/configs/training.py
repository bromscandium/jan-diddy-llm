import os

from shared.configs.base import BaseConfig


class EnvSettings(BaseConfig):
    ENV_CUDA_ALLOC: str = "expandable_segments:True"
    ENV_HF_HUB_DISABLE_XET: str = "1"
    ENV_HF_HUB_ENABLE_HF_TRANSFER: str = "0"

    def apply(self) -> None:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", self.ENV_CUDA_ALLOC)
        os.environ.setdefault("HF_HUB_DISABLE_XET", self.ENV_HF_HUB_DISABLE_XET)
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", self.ENV_HF_HUB_ENABLE_HF_TRANSFER)


class TrainSettings(BaseConfig):
    TRAIN_VERSION: str = "v5"
    TRAIN_OUTPUT_ROOT: str = "training"
    TRAIN_MAX_SEQ: int = 1536
    TRAIN_LORA_R: int = 16
    TRAIN_GGUF_QUANT: str = "q4_k_m"

    SFT_BASE_MODEL: str = "unsloth/gemma-3-4b-it"
    SFT_FILE: str = "datasets/finetune/train.jsonl"
    SFT_EPOCHS: float = 1.0
    SFT_LR: float = 2e-4
    SFT_BATCH_SIZE: int = 2
    SFT_GRAD_ACCUM: int = 4
    SFT_MAX_SAMPLES: int = 50000
    SFT_PACKING: bool = False
    SFT_RESPONSES_ONLY: bool = True

    ORPO_FILE: str = "datasets/orpo/train.jsonl"
    ORPO_EPOCHS: float = 1.0
    ORPO_LR: float = 8e-6
    ORPO_BETA: float = 0.1
    ORPO_BATCH_SIZE: int = 1
    ORPO_GRAD_ACCUM: int = 8

    KTO_FILE: str = "datasets/kto/train.jsonl"
    KTO_EPOCHS: float = 3.0
    KTO_LR: float = 5e-6
    KTO_BETA: float = 0.1
    KTO_BATCH_SIZE: int = 2
    KTO_GRAD_ACCUM: int = 4
    KTO_DESIRABLE_WEIGHT: float = 1.5
    KTO_UNDESIRABLE_WEIGHT: float = 1.0

    SFT_OUTPUT_DIR: str = ""
    PREFERENCE_BASE: str = ""
    ORPO_OUTPUT_DIR: str = ""
    KTO_OUTPUT_DIR: str = ""

    @property
    def sft_output(self) -> str:
        return self.SFT_OUTPUT_DIR or f"{self.TRAIN_OUTPUT_ROOT}/outputs_{self.TRAIN_VERSION}"

    @property
    def preference_base(self) -> str:
        return self.PREFERENCE_BASE or f"{self.sft_output}/gguf"

    @property
    def orpo_output(self) -> str:
        return self.ORPO_OUTPUT_DIR or f"{self.TRAIN_OUTPUT_ROOT}/outputs_orpo_{self.TRAIN_VERSION}"

    @property
    def kto_output(self) -> str:
        return self.KTO_OUTPUT_DIR or f"{self.TRAIN_OUTPUT_ROOT}/outputs_kto_{self.TRAIN_VERSION}"
