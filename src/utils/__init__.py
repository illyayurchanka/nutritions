"""Utility functions for the food nutrition ML project.

This module provides common utilities for data loading, preprocessing helpers,
and general-purpose functions used across the project.
"""

from pathlib import Path
from typing import Optional, Union
import hashlib
import json


def get_project_root() -> Path:
    """Get the project root directory.

    Returns:
        Path to the project root directory.
    """
    return Path(__file__).parent.parent.parent


def ensure_directory(path: Union[str, Path]) -> Path:
    """Ensure a directory exists, creating it if necessary.

    Args:
        path: Directory path to ensure exists.

    Returns:
        Path object for the directory.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def file_hash(filepath: Path, algorithm: str = "md5") -> str:
    """Calculate the hash of a file.

    Args:
        filepath: Path to the file.
        algorithm: Hash algorithm to use (md5, sha1, sha256).

    Returns:
        Hexadecimal hash string.
    """
    hash_func = hashlib.new(algorithm)
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_func.update(chunk)
    return hash_func.hexdigest()


def format_duration(seconds: float) -> str:
    """Format duration in seconds to a human-readable string.

    Args:
        seconds: Duration in seconds.

    Returns:
        Formatted duration string.
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = seconds // 60
        secs = seconds % 60
        return f"{int(minutes)}m {int(secs)}s"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        return f"{int(hours)}h {int(minutes)}m"


def class_distribution(y, labels: Optional[list] = None) -> dict:
    """Get the class distribution of a target variable.

    Args:
        y: Target variable (array-like).
        labels: Optional list of all possible labels.

    Returns:
        Dictionary with class counts.
    """
    from collections import Counter

    counts = Counter(y)
    if labels:
        for label in labels:
            if label not in counts:
                counts[label] = 0
    return dict(counts)


def save_json(data, filepath: Union[str, Path], indent: int = 2) -> None:
    """Save data to a JSON file.

    Args:
        data: Data to save.
        filepath: Path to the JSON file.
        indent: JSON indentation level.
    """
    filepath = Path(filepath)
    ensure_directory(filepath.parent)

    with open(filepath, "w") as f:
        json.dump(data, f, indent=indent, default=str)


def load_json(filepath: Union[str, Path]) -> dict:
    """Load data from a JSON file.

    Args:
        filepath: Path to the JSON file.

    Returns:
        Loaded data.
    """
    filepath = Path(filepath)
    with open(filepath, "r") as f:
        return json.load(f)


__all__ = [
    "get_project_root",
    "ensure_directory",
    "file_hash",
    "format_duration",
    "class_distribution",
    "save_json",
    "load_json",
]
