"""Path resolution utilities"""
from pathlib import Path


def get_project_root() -> Path:
    """Get the project root directory"""
    return Path(__file__).parent.parent.parent.parent


def get_output_dir() -> Path:
    """Get the output directory"""
    output_dir = get_project_root() / "output"
    output_dir.mkdir(exist_ok=True)
    return output_dir


def get_visualizations_dir() -> Path:
    """Get the visualizations directory"""
    viz_dir = get_output_dir() / "visualizations"
    viz_dir.mkdir(exist_ok=True)
    return viz_dir


def get_metrics_dir() -> Path:
    """Get the metrics directory"""
    metrics_dir = get_output_dir() / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    return metrics_dir


def get_logs_dir() -> Path:
    """Get the logs directory"""
    logs_dir = get_output_dir() / "logs"
    logs_dir.mkdir(exist_ok=True)
    return logs_dir
