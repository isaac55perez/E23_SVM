"""Centralized logging configuration"""
import logging
import sys
from datetime import datetime
from pathlib import Path
from .paths import get_logs_dir


def setup_logging(level=logging.INFO) -> logging.Logger:
    """
    Setup centralized logging with file and console handlers

    Args:
        level: Logging level (default: INFO)

    Returns:
        Root logger instance
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = get_logs_dir() / f"iris_svm_{timestamp}.log"

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )

    logger = logging.getLogger("iris_svm")
    logger.info(f"Logging initialized. Log file: {log_file}")

    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for a specific module

    Args:
        name: Logger name (typically __name__)

    Returns:
        Logger instance
    """
    return logging.getLogger(name)
