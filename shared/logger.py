import sys

from loguru import logger

from shared.configs.base import BaseConfig

logger.remove()
logger.add(
    sys.stderr,
    format=(
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    ),
    level=BaseConfig().LOG_LEVEL.upper(),
    enqueue=True,
)
