"""
logger.py
=========
Logger cho training pipeline.

Ghi log ra console + file (nếu bật trong config).

Sử dụng:
    >>> from src.utils.logger import setup_logger
    >>> logger = setup_logger("train", log_dir="experiments/logs")
    >>> logger.info("Epoch 1/10 — loss: 0.523, acc: 87.2%")
"""

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str = "asl",
    log_dir: Optional[str] = None,
    level: str = "INFO",
) -> logging.Logger:
    """
    Tạo logger với console handler + optional file handler.

    Args:
        name (str): Tên logger. Default "asl".
        log_dir (str | None): Thư mục lưu file log. None = chỉ console.
        level (str): Log level. Default "INFO".

    Returns:
        logging.Logger
    """
    logger = logging.getLogger(name)

    # Tránh thêm handler trùng khi gọi nhiều lần
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    formatter = logging.Formatter(
        fmt="[%(asctime)s] %(levelname)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    # File handler (nếu có log_dir)
    if log_dir is not None:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path / f"{name}.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
